"""Repeatable offline agent evaluation using the actual project workflow."""
import tempfile
from dataclasses import replace
from pathlib import Path
from .workbench import Workbench
from .validation import GenerateRequest


def evaluate(settings):
    with tempfile.TemporaryDirectory(prefix="sdlc-agent-eval-") as directory:
        workbench = Workbench(replace(settings, data_dir=Path(directory), llm_provider="mock", reranker="none"))
        try:
            project = workbench.create("Offline evaluation")["id"]
            document = Path(__file__).resolve().parents[1] / "sample_docs" / "sample_brd.md"
            workbench.coordinator(project).ingest_file(document)
            state = workbench.generate(project, GenerateRequest(mode="document", max_stories=20))
            calls = state["metrics"]["calls"]
            return dict(provider="mock", groundedness_percent=state["semantic_review"]["groundedness_percent"],
                        mapped_criterion_coverage=state["run"]["coverage"]["percent"],
                        requirement_coverage=state["run"]["requirement_coverage"],
                        semantic_status="unverified", latency_seconds=state["metrics"]["latency_seconds"],
                        calls=len(calls), input_tokens_estimated=sum(c["input_tokens_estimated"] for c in calls),
                        output_tokens_estimated=sum(c["output_tokens_estimated"] for c in calls),
                        limitations="Offline heuristic quality is not evidence of real-model semantic correctness")
        finally:
            workbench.executor.shutdown(wait=True)
