"""Requirements-first orchestration: source selection, extraction/review, stories, tests and refinement."""
import hashlib
import json
import logging
from dataclasses import replace
from typing import Callable
import uuid

from ..config import Settings
from ..coverage import compute_coverage, compute_requirement_coverage
from ..llm import get_llm
from ..memory import LongTermMemory, ShortTermMemory
from ..models import ProcessingScope, RequirementReport, RunResult
from ..rag.embeddings import get_embedder
from ..rag.retriever import Retrieved, Retriever
from ..rag.vectorstore import VectorStore
from ..rag.tokens import TokenCounter
from ..validation import AnalyzeRequest, GenerateRequest, RequirementRequest
from .base import LLMResponseError
from .refinement import RefinementAgent
from .requirements import RequirementExtractionAgent, requirement_batches, requirement_context
from .test_case import TestCaseAgent
from .user_story import UserStoryAgent

logger = logging.getLogger(__name__)


class Coordinator:
    def __init__(self, settings: Settings | None = None, rebuild_embeddings=False):
        self.s = settings or Settings()
        self.embedder = get_embedder(self.s)
        self.store = VectorStore(self.s.data_dir / "index", self.embedder, rebuild=rebuild_embeddings)
        self.retriever = Retriever(self.store, self.s.context_char_budget, self.s)
        self.long = LongTermMemory(self.s.data_dir / "long_term_memory.json", self.embedder, self.s, rebuild=rebuild_embeddings)
        self.llm = get_llm(self.s)
        (self.s.data_dir / "runs").mkdir(exist_ok=True)

    def extract_requirements(self, query: str | None = None, k: int = 8, filters: dict | None = None,
                             mode: str = "document", analyze: bool = True, retrieval_options=None) -> RequirementReport:
        filters = filters or {}
        req = RequirementRequest(query=query, k=k, mode=mode, analyze=analyze,
                                 doc=filters.get("doc"), doc_type=filters.get("doc_type"))
        selected = self.store.all_chunks(filters)
        if mode == "document":
            hits = [Retrieved(f"S{i + 1}", chunk, 1.0) for i, chunk in enumerate(selected)]
        else:
            hits = self.retriever.retrieve(req.query, k=k, filters=filters, **(retrieval_options or {}))
        if not hits:
            raise ValueError("No relevant documents found. Upload BRD/PRD docs first or broaden the query/filters.")
        if any(len(hit.chunk.text) > self.s.context_char_budget for hit in hits):
            raise ValueError("A source chunk exceeds the context budget; reduce chunk size before extraction")
        agent = RequirementExtractionAgent(self.llm, ShortTermMemory(), self.long)
        requirements, notes = agent.run(hits)
        findings = []
        if analyze:
            findings, analysis_notes = agent.analyze(requirements, self.s.context_char_budget)
            notes.extend(analysis_notes)
        else:
            notes.append("Requirement analysis was skipped.")
        return RequirementReport(
            requirements=requirements, findings=findings, notes=notes, analysis_performed=analyze,
            citations={h.chunk.id: h.ref for h in hits},
            scope=ProcessingScope(mode=mode, query=req.query, doc=req.doc, doc_type=req.doc_type, filters=filters,
                                  chunks_processed=len(hits), selected_document_chunks=len(selected),
                                  all_selected_chunks_processed={h.chunk.id for h in hits} == {c.id for c in selected}))

    def analyze_requirements(self, requirements):
        requirements = AnalyzeRequest(requirements=requirements).requirements
        agent = RequirementExtractionAgent(self.llm, ShortTermMemory(), self.long)
        findings, notes = agent.analyze(requirements, self.s.context_char_budget)
        return {"requirements": requirements, "findings": findings, "notes": notes}

    def run(self, query: str | None = None, max_stories: int = 8, k: int = 8, filters: dict | None = None,
            max_refine_rounds: int = 2, mode: str = "query", retrieval_options=None) -> RunResult:
        req = GenerateRequest(query=query, max_stories=max_stories, k=k, max_refine_rounds=max_refine_rounds,
                              mode=mode, doc=(filters or {}).get("doc"), doc_type=(filters or {}).get("doc_type"))
        query = req.query or "Complete selected documents"
        report = self.extract_requirements(req.query, k=k, filters=filters, mode=mode, retrieval_options=retrieval_options)
        if not report.requirements:
            raise ValueError("No source-grounded requirements were extracted from the selected documents.")
        short = ShortTermMemory()
        story_agent = UserStoryAgent(self.llm, short, self.long)
        test_agent = TestCaseAgent(self.llm, short, self.long)
        refinement_agent = RefinementAgent(self.llm, short, self.long)
        notes = list(report.notes)
        stories, test_cases = [], []
        requirements_by_id = {r.id: r for r in report.requirements}
        story_groups = []
        for batch in requirement_batches(report.requirements, self.s.context_char_budget,
                                         story_agent.tokens, self.s.context_token_budget):
            remaining = max_stories - len(stories)
            if remaining <= 0:
                break
            context, labels = requirement_context(batch)
            generated = story_agent.run(context, labels, remaining, query, requirements=batch,
                                        start_index=len(stories) + 1)
            stories.extend(generated)
            if generated:
                story_groups.append(({s.id for s in generated}, context))
        if not stories:
            raise ValueError("The model produced no grounded user stories from the extracted requirements.")
        for story in stories:
            context, _ = requirement_context([requirements_by_id[rid] for rid in story.requirement_ids])
            generated = test_agent.run([story], context, start_index=len(test_cases) + 1)
            if not generated:
                notes.append(f"No mapped test cases were generated for {story.id}. Review its coverage gaps.")
            test_cases.extend(generated)
        self._refine(refinement_agent, story_groups, stories, test_cases, notes, max_refine_rounds)
        coverage = compute_coverage(stories, test_cases)
        requirement_coverage = compute_requirement_coverage(report.requirements, stories, test_cases)
        if requirement_coverage["requirements_without_stories"]:
            notes.append("Some extracted requirements have no story. Review requirement coverage and the max_stories limit.")
        result = RunResult(run_id=uuid.uuid4().hex, query=query, stories=stories,
                           test_cases=test_cases, coverage=coverage, notes=notes,
                           citations=report.citations, requirements=report.requirements, findings=report.findings,
                           requirement_coverage=requirement_coverage, scope=report.scope)
        (self.s.data_dir / "runs" / f"{result.run_id}.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
        self.long.remember(f"Run for '{query}' produced {len(result.stories)} stories, "
                           f"{len(result.test_cases)} tests, {result.coverage['percent']}% mapped coverage (not semantically verified).", kind="run")
        return result

    @staticmethod
    def _refine(agent, story_groups, stories, cases, notes, rounds):
        for round_number in range(1, rounds + 1):
            uncovered = compute_coverage(stories, cases)["uncovered"]
            if not uncovered:
                return
            # Keep prompts bounded by the original generation groups.
            for story_ids, context in story_groups:
                gaps = [gap for gap in uncovered if gap["story_id"] in story_ids]
                if not gaps:
                    continue
                try:
                    revised_stories, extra_cases, review_notes = agent.run(
                        [story for story in stories if story.id in story_ids],
                        [case for case in cases if case.story_id in story_ids],
                        gaps, context, used_case_ids={case.id for case in cases},
                    )
                except LLMResponseError:
                    notes.append(f"Round {round_number}: invalid refinement response; existing stories and tests preserved.")
                    return
                revisions = {story.id: story for story in revised_stories}
                stories[:] = [revisions.get(story.id, story) for story in stories]
                cases.extend(extra_cases)
                notes.extend(f"Round {round_number}: {note}" for note in review_notes)

    def load_run(self, run_id: str) -> RunResult:
        if not run_id or any(c not in "0123456789abcdef" for c in run_id) or len(run_id) not in (8, 32):
            raise ValueError("Invalid run id")
        return RunResult(**json.loads((self.s.data_dir / "runs" / f"{run_id}.json").read_text(encoding="utf-8")))

    def ingest_file(self, path, doc_type: str = "BRD", name: str | None = None, ocr: bool | None = None,
                    progress: Callable[[str], None] | None = None) -> int:
        from pathlib import Path

        from ..ingestion.chunking import chunk_sections
        from ..ingestion.parsers import parse_document

        path = Path(path)
        name = name or path.name

        def report(stage):
            logger.info("Document ingestion stage %s: %s", stage, name)
            if progress:
                progress(stage)

        parsing_settings = self.s if ocr is None else replace(self.s, ocr_enabled=ocr)
        report("parsing")
        raw_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        sections = parse_document(path, parsing_settings)
        if hashlib.sha256(path.read_bytes()).hexdigest() != raw_hash:
            raise ValueError("Document changed while parsing; retry ingestion so citations and content hashes agree")
        report("chunking")
        counter = TokenCounter(self.s.token_backend, self.s.tokenizer_encoding)
        chunks = chunk_sections(sections, name, doc_type, self.s.chunk_words, self.s.chunk_overlap,
                                counter, self.s.context_token_budget, self.s.context_char_budget)
        parsed = "\n".join(section.title + "\n" + section.text for section in sections)
        parsed_hash = hashlib.sha256(parsed.encode("utf-8")).hexdigest()
        for chunk in chunks:
            chunk.metadata.update(content_hash=raw_hash, parsed_hash=parsed_hash)
        self.store.replace_doc(name, chunks, progress=report)
        report("completed")
        return len(chunks)
