"""CLI for ingestion, hybrid search, requirements-first generation and retrieval evaluation."""
import argparse
import json
from pathlib import Path

from pydantic import TypeAdapter

from sdlc.agents.base import LLMResponseError
from sdlc.agents.coordinator import Coordinator
from sdlc.config import Settings
from sdlc.models import Requirement, RequirementAnalysisReport
from sdlc.validation import ProcessingRequest, SearchRequest, metadata_filters, retrieval_options


def source_options(parser):
    parser.add_argument("--doc")
    parser.add_argument("--doc-type", choices=["BRD", "PRD", "Test", "Other"])
    parser.add_argument("--doc-id")
    parser.add_argument("--section")
    parser.add_argument("--page", type=int)
    parser.add_argument("--sheet")
    parser.add_argument("--version", type=int)
    parser.add_argument("--requirement-ref")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--retrieval-mode", choices=["hybrid", "vector", "keyword"])
    parser.add_argument("--min-score", type=float)
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--neighbors", dest="include_neighbors", action="store_true")
    parser.add_argument("--token-budget", type=int)


def processing_options(parser, default_mode):
    parser.add_argument("query", nargs="?", help="Required in query mode; omit in document mode")
    parser.add_argument("--mode", choices=["query", "document"], default=default_mode)
    source_options(parser)


def request_fields(args):
    names = set(ProcessingRequest.model_fields) - {"mode", "query"}
    return {key: getattr(args, key) for key in names if hasattr(args, key) and getattr(args, key) is not None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    ingest = commands.add_parser("ingest")
    ingest.add_argument("files", nargs="+")
    ingest.add_argument("--type", default="BRD", choices=["BRD", "PRD", "Test", "Other"])
    ingest.add_argument("--ocr", action="store_true", default=None)
    extract = commands.add_parser("extract")
    processing_options(extract, "document")
    extract.add_argument("--no-analyze", action="store_true")
    analyze = commands.add_parser("analyze")
    analyze.add_argument("report")
    generate = commands.add_parser("generate")
    processing_options(generate, "query")
    generate.add_argument("--max-stories", type=int, default=6)
    generate.add_argument("--refinement-rounds", type=int, default=2)
    search = commands.add_parser("search")
    search.add_argument("query")
    source_options(search)
    versions = commands.add_parser("versions")
    versions.add_argument("document")
    commands.add_parser("evaluate-agents", help="Evaluate the complete offline project workflow")
    reindex = commands.add_parser("reindex", help="Rebuild index and memory embeddings, retaining source versions")
    reindex.add_argument("--all-projects", action="store_true", help="Also rebuild every project workspace")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--k", type=int, default=3)
    evaluate.add_argument("--mode", choices=["all", "hybrid", "vector", "keyword"], default="all")
    evaluate.add_argument("--output")
    args = parser.parse_args()
    try:
        if args.cmd == "evaluate-agents":
            from sdlc.agent_evaluation import evaluate
            print(json.dumps(evaluate(Settings()), indent=2))
            return
        if args.cmd == "evaluate":
            from sdlc.rag.evaluation import evaluate_fixture
            report = evaluate_fixture(Settings(), args.k, args.mode)
            output = json.dumps(report, ensure_ascii=False, indent=2)
            if args.output:
                Path(args.output).write_text(output, encoding="utf-8")
            print(output)
            return
        if args.cmd == "reindex":
            from sdlc.rag.embeddings import get_embedder
            from sdlc.rag.vectorstore import VectorStore
            from sdlc.memory import LongTermMemory
            settings = Settings()
            embedder = get_embedder(settings)
            store = VectorStore(settings.data_dir / "index", embedder, rebuild=True)
            memory = LongTermMemory(settings.data_dir / "long_term_memory.json", embedder, settings, rebuild=True)
            report = {"chunks": len(store.chunks), "memory_notes": len(memory.notes), "embedding": embedder.signature}
            if args.all_projects:
                projects = {}
                root = settings.data_dir / "projects"
                for config in sorted(root.glob("*/project.json")):
                    workspace = config.parent / "workspace"
                    if not workspace.exists():
                        continue
                    if workspace.resolve() != root.resolve() / config.parent.name / "workspace":
                        raise ValueError(f"Project workspace escaped its storage directory: {config.parent.name}")
                    project_store = VectorStore(workspace / "index", embedder, rebuild=True)
                    project_memory = LongTermMemory(workspace / "long_term_memory.json", embedder, settings, rebuild=True)
                    projects[config.parent.name] = {"chunks": len(project_store.chunks),
                                                   "memory_notes": len(project_memory.notes)}
                report["projects"] = projects
            print(json.dumps(report))
            return
        coordinator = Coordinator()
        if args.cmd == "ingest":
            for file in args.files:
                count = coordinator.ingest_file(file, args.type, ocr=args.ocr)
                print(file, "->", count, "chunks", json.dumps(coordinator.store.docs()[Path(file).name]))
        elif args.cmd == "versions":
            print(json.dumps(coordinator.store.versions(args.document), indent=2))
        elif args.cmd == "analyze":
            data = json.loads(Path(args.report).read_text(encoding="utf-8-sig"))
            requirements = TypeAdapter(list[Requirement]).validate_python(data["requirements"] if isinstance(data, dict) else data)
            print(RequirementAnalysisReport(**coordinator.analyze_requirements(requirements)).model_dump_json(indent=2))
        else:
            fields = request_fields(args)
            if args.cmd == "search":
                fields["mode"] = fields.pop("retrieval_mode", None)
                request = SearchRequest(query=args.query, **fields)
                hits = coordinator.retriever.retrieve(request.query, k=request.k, filters=metadata_filters(request),
                                                       **retrieval_options(request))
                print(json.dumps([{"text": hit.chunk.text, "score": hit.score, "scores": hit.scores,
                                   "is_neighbor": hit.is_neighbor, **hit.ref} for hit in hits], indent=2))
                return
            request = ProcessingRequest(query=args.query, mode=args.mode, **fields)
            filters, options = metadata_filters(request), retrieval_options(request)
            if args.cmd == "extract":
                report = coordinator.extract_requirements(request.query, request.k, filters, request.mode,
                                                          not args.no_analyze, options)
                print(report.model_dump_json(indent=2))
            else:
                run = coordinator.run(request.query, args.max_stories, request.k, filters, args.refinement_rounds,
                                      request.mode, options)
                print(run.model_dump_json(indent=2))
                print(f"\nrun {run.run_id}: {len(run.requirements)} requirements, {len(run.stories)} stories, "
                      f"{len(run.test_cases)} tests, mapped criterion coverage {run.coverage['percent']}% (not semantically verified)")
    except (ValueError, OSError, LLMResponseError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
