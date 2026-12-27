import csv
import hashlib
import io
from abc import ABC, abstractmethod
from pathlib import Path

from ..models import RunResult


def _mock_key(prefix: str, artifact, digest_length: int = 16) -> str:
    digest = hashlib.sha256(artifact.model_dump_json().encode()).hexdigest()
    return prefix + digest[:digest_length].upper()


def _write_mock_record(out_dir: Path, key: str, payload: dict) -> None:
    from ..persistence import write_json

    write_json(out_dir / (key + ".json"), payload)


class Connector(ABC):
    name = "base"

    @abstractmethod
    def push_stories(self, run: RunResult) -> list[dict]: ...

    @abstractmethod
    def push_test_cases(self, run: RunResult) -> list[dict]: ...


class MockConnector(Connector):
    """Generic classroom mock retained for API compatibility."""
    name = "mock"

    def __init__(self, out_dir: Path):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)

    def _push(self, run, kind):
        items = getattr(run, kind)
        output = []
        for artifact in items:
            key = _mock_key("MOCK-", artifact)
            _write_mock_record(
                self.out,
                key,
                {"key": key, "run_id": run.run_id, "kind": kind, "artifact": artifact.model_dump()},
            )
            output.append({"id": artifact.id, "key": key})
        return output

    def push_stories(self, run):
        return self._push(run, "stories")

    def push_test_cases(self, run):
        return self._push(run, "test_cases")


class MockJiraConnector(Connector):
    """Write Jira-shaped story records to the local mock Jira JSON store."""
    name = "mock_jira"

    def __init__(self, out_dir: Path):
        self.out = Path(out_dir) / "jira"
        self.out.mkdir(parents=True, exist_ok=True)

    def push_stories(self, run):
        output = []
        for story in run.stories:
            record = {
                "platform": "jira",
                "run_id": run.run_id,
                "issue_type": "Story",
                "project_key": "MOCK",
                "summary": story.title,
                "description": {
                    "narrative": f"As a {story.as_a}, I want {story.i_want}, so that {story.so_that}.",
                    "acceptance_criteria": story.acceptance_criteria,
                },
                "requirement_ids": story.requirement_ids,
                "criterion_ids": story.criterion_ids,
                "sources": story.sources,
            }
            key = _mock_key("MOCK-JIRA-", story, 12)
            _write_mock_record(self.out, key, {"key": key, "kind": "stories", "artifact": record})
            output.append({"id": story.id, "key": key})
        return output

    def push_test_cases(self, run):
        raise NotImplementedError("Mock Jira publishes stories only; use Mock TestRail for test cases.")


class MockTestRailConnector(Connector):
    """Write TestRail-shaped case records to the local mock TestRail JSON store."""
    name = "mock_testrail"

    def __init__(self, out_dir: Path):
        self.out = Path(out_dir) / "testrail"
        self.out.mkdir(parents=True, exist_ok=True)

    def push_stories(self, run):
        raise NotImplementedError("Mock TestRail publishes test cases only; use Mock Jira for stories.")

    def push_test_cases(self, run):
        output = []
        for case in run.test_cases:
            record = {
                "platform": "testrail",
                "run_id": run.run_id,
                "section_id": "MOCK",
                "title": case.title,
                "preconditions": case.preconditions,
                "steps": case.steps,
                "expected": case.expected,
                "story_id": case.story_id,
                "requirement_ids": case.requirement_ids,
                "criterion_ids": case.criterion_ids,
            }
            key = _mock_key("MOCK-TR-", case, 12)
            _write_mock_record(self.out, key, {"key": key, "kind": "test_cases", "artifact": record})
            output.append({"id": case.id, "key": key})
        return output


def to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return buf.getvalue()
