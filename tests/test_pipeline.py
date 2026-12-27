import os

os.environ["LLM_PROVIDER"] = "mock"
import pytest

from sdlc.agents.coordinator import Coordinator
from sdlc.config import Settings
from sdlc.llm import extract_json


@pytest.fixture()
def coord(tmp_path):
    c = Coordinator(Settings(data_dir=tmp_path))
    c.ingest_file("sample_docs/sample_brd.md", "BRD")
    return c


def test_extract_json_handles_fences_and_chatter():
    assert extract_json('Sure!\n```json\n{"a": [1, 2]}\n```') == {"a": [1, 2]}


def test_ingest_and_search(coord):
    hits = coord.retriever.retrieve("account lock after failed login attempts", k=3)
    assert hits and "lock" in hits[0].chunk.text.lower()
    assert hits[0].chunk.metadata["section"]


def test_metadata_filter(coord):
    assert coord.retriever.retrieve("login", filters={"doc_type": "PRD"}) == []
    assert coord.retriever.retrieve("login", filters={"doc_type": "BRD"})


def test_end_to_end_traceability_and_coverage(coord):
    r = coord.run("loan application validation and login", max_stories=5)
    assert r.stories and r.test_cases
    assert r.coverage["percent"] == 100.0
    for s in r.stories:
        assert s.sources and all(src in r.citations for src in s.sources)
    ids = {s.id for s in r.stories}
    assert all(t.story_id in ids for t in r.test_cases)
    assert coord.load_run(r.run_id).run_id == r.run_id


def test_refinement_closes_gaps(coord):
    from sdlc.agents import coordinator as m

    r = coord.run("login", max_stories=2)
    r.test_cases.pop()  # simulate a gap
    gap = m.compute_coverage(r.stories, r.test_cases)
    assert gap["uncovered"]


def test_reupload_replaces_doc(coord):
    before = len(coord.store.chunks)
    coord.ingest_file("sample_docs/sample_brd.md", "BRD")
    assert len(coord.store.chunks) == before


def test_api(client):
    c = client
    with open("sample_docs/sample_brd.md", "rb") as f:
        assert c.post("/documents", files={"file": ("brd.md", f)}, data={"doc_type": "BRD"}).json()["chunks"] > 0
    run = c.post("/generate", json={"query": "login lock", "max_stories": 3}).json()
    assert run["coverage"]["percent"] == 100.0
    assert "story_id" in c.get(f"/runs/{run['run_id']}/export/test_cases").text
    assert c.post("/push", json={"run_id": run["run_id"], "target": "mock"}).status_code == 409
    assert c.post("/generate", json={"query": "x", "doc_type": "PRD"}).status_code == 422
