"""Core defect regressions: deterministic, offline, no live provider credentials."""
import json
from copy import deepcopy

import numpy as np
import pytest
from pydantic import ValidationError

from sdlc.agents.base import LLMResponseError
from sdlc.agents.refinement import RefinementAgent
from sdlc.agents.test_case import TestCaseAgent
from sdlc.config import Settings
from sdlc.coverage import compute_coverage
from sdlc.ingestion.chunking import chunk_sections, document_id
from sdlc.ingestion.parsers import Section
from sdlc.integrations.factory import get_connector
from sdlc.llm import MockLLM, get_llm
from sdlc.memory import ShortTermMemory
from sdlc.models import TestCase, UserStory
from sdlc.rag.embeddings import get_embedder
from sdlc.rag.vectorstore import VectorStore


def story(id="US-001"):
    return UserStory(id=id, title="Lock login", as_a="customer", i_want="secure login",
                     so_that="credentials are protected", priority="Must", sources=["chunk-1"],
                     acceptance_criteria=["Five failed login attempts lock access for 15 minutes",
                                          "A valid password permits login"])


def case_data(**updates):
    return dict(story_id="US-001", title="Lock after failed login", type="Security",
                preconditions="Account exists", steps=["Attempt login five times with a wrong password"],
                expected="Login is locked for 15 minutes", covers=[0], sources=["chunk-1"]) | updates


def valid_case(**updates):
    return TestCaseAgent.build(case_data(**updates), story(), 1)


def test_mapping_is_not_semantic_verification():
    cov = compute_coverage([story()], [valid_case()])
    assert cov["percent"] == cov["mapped_percent"] == 50
    assert cov["criteria_covered"] == 1
    assert cov["semantic_verification"] == {"status": "not_performed", "percent": None}
    assert cov["coverage_type"] == "validated_mapping"
    assert compute_coverage([], [])['percent'] == 0
    assert compute_coverage([story()], [valid_case(), valid_case()])["criteria_covered"] == 1


@pytest.mark.parametrize("updates", [
    {"steps": []}, {"steps": [" "]}, {"expected": " "}, {"title": ""},
    {"covers": []}, {"covers": [-1]}, {"covers": [99]}, {"covers": [True]},
    {"covers": [0.0]}, {"covers": ["0"]}, {"story_id": "US-orphan"},
    {"sources": []}, {"sources": ["unrelated-chunk"]}, {"type": "invented"},
    {"steps": ["Purchase a book"], "expected": "Book arrives"},
    # Copying the story title must not make unrelated steps/outcomes count.
    {"title": "Lock login", "steps": ["Select a color"], "expected": "Blue background"},
])
def test_bad_cases_never_count_as_coverage(updates):
    raw = case_data(**updates) | {"id": "TC-invalid"}
    cov = compute_coverage([story()], [raw])
    assert cov["criteria_covered"] == 0
    assert cov["rejected_test_cases"] == 1


def test_unrelated_criterion_mapping_is_excluded():
    s = story()
    s.acceptance_criteria.append("Export invoices as PDF")
    case = TestCase(id="TC-001", **case_data(covers=[0, 2]))
    cov = compute_coverage([s], [case])
    assert cov["criteria_covered"] == 1
    assert {u["criterion_index"] for u in cov["uncovered"]} == {1, 2}


def test_build_never_reassigns_orphan_or_out_of_range_case():
    assert TestCaseAgent.build(case_data(story_id="other"), story(), 1) is None
    assert TestCaseAgent.build(case_data(covers=[2]), story(), 1) is None


class ScriptedLLM:
    def __init__(self, response):
        self.response = response
        self.calls = 0

    def complete(self, *args, **kwargs):
        self.calls += 1
        return self.response if isinstance(self.response, str) else json.dumps(self.response)


def refiner(coord, response):
    return RefinementAgent(ScriptedLLM(response), ShortTermMemory(), coord.long)


def test_refinement_preserves_omitted_stories_and_order(coord):
    first, second = story(), story("US-002")
    proposal = first.model_dump() | {"title": "Clarified login lock"}
    agent = refiner(coord, {"stories": [proposal], "added_test_cases": [], "notes": []})
    revised, added, _ = agent.run([first, second], [], [], "context")
    assert [s.id for s in revised] == [first.id, second.id]
    assert revised[0].title == "Clarified login lock"
    assert revised[1] == second
    assert not added


@pytest.mark.parametrize("criteria", [
    ["Entirely changed requirement"],
    list(reversed(story().acceptance_criteria)),
    story().acceptance_criteria + ["New requirement"],
])
def test_refinement_rejects_criteria_changes_and_stale_new_cases(coord, criteria):
    original = story()
    proposal = original.model_dump() | {"acceptance_criteria": criteria}
    agent = refiner(coord, {"stories": [proposal], "added_test_cases": [case_data()], "notes": []})
    revised, extra, notes = agent.run([original], [valid_case()], [], "context")
    assert revised == [original]
    assert extra == []
    assert notes


@pytest.mark.parametrize("criteria", [[], [" "], ["same", "same"], [None]])
def test_refinement_rejects_invalid_criteria_schema(coord, criteria):
    proposal = story().model_dump() | {"acceptance_criteria": criteria}
    agent = refiner(coord, {"stories": [proposal], "added_test_cases": []})
    with pytest.raises(LLMResponseError):
        agent.run([story()], [], [], "context")
    assert agent.llm.calls == 2


def test_refinement_ignores_duplicate_and_unknown_story_ids(coord):
    original = story()
    changed = original.model_dump() | {"title": "Unexpected duplicate"}
    unknown = story("US-999").model_dump()
    agent = refiner(coord, {"stories": [original.model_dump(), changed, unknown],
                            "added_test_cases": [case_data(), case_data(story_id="US-999")]})
    revised, extra, _ = agent.run([original], [], [], "context")
    assert revised == [original]
    assert not extra


def test_refinement_preserves_provenance_and_allocates_unique_case_ids(coord):
    original = story()
    proposal = original.model_dump() | {"sources": ["invented"]}
    agent = refiner(coord, {"stories": [proposal], "added_test_cases": [case_data()]})
    revised, extra, _ = agent.run([original], [], [], "context")
    assert revised == [original] and extra == []
    existing = valid_case().model_copy(update={"id": "TC-002"})
    agent = refiner(coord, {"stories": [], "added_test_cases": [case_data(), case_data()]})
    _, extra, _ = agent.run([original], [existing], [], "context")
    assert len({c.id for c in [existing] + extra}) == 3


class GapLLM(MockLLM):
    def __init__(self, mode="close"):
        self.mode, self.refinement_calls = mode, 0

    def _tests(self, prompt, payload):
        # Force the coordinator's real refinement branch to execute.
        return {"test_cases": []}

    def _refine(self, prompt, payload):
        self.refinement_calls += 1
        if self.mode == "malformed":
            return {"stories": "invalid", "added_test_cases": []}
        if self.mode == "stalled":
            return {"stories": [], "added_test_cases": [], "notes": ["No progress"]}
        result = super()._refine(prompt, payload)
        # Simulate a partial response; the rest of the stories must remain.
        result["stories"] = result["stories"][:1]
        return result


@pytest.mark.parametrize("mode, rounds, expected_calls", [
    ("close", 2, 1), ("stalled", 2, 2), ("malformed", 2, 2), ("close", 0, 0)
])
def test_actual_coordinator_refinement_loop(coord, mode, rounds, expected_calls):
    coord.llm = GapLLM(mode)
    result = coord.run("loan login", max_stories=2, max_refine_rounds=rounds)
    assert len(result.stories) == 2
    assert coord.llm.refinement_calls == expected_calls
    assert result.coverage["percent"] == (100 if mode == "close" and rounds else 0)
    assert coord.load_run(result.run_id) == result
    if mode == "malformed":
        assert any("preserved" in n for n in result.notes)


@pytest.mark.parametrize("response", [
    "not JSON", [], {}, {"stories": "wrong shape"},
    {"stories": [{"title": "Missing fields"}]},
    {"stories": [story().model_dump() | {"id": None}]},
])
def test_story_response_schemas_retry_then_fail(coord, response):
    coord.llm = ScriptedLLM(response)
    with pytest.raises(LLMResponseError):
        coord.run("login")
    assert coord.llm.calls == 2


@pytest.mark.parametrize("updates", [{"steps": []}, {"expected": ""}, {"covers": [True]},
                                      {"covers": ["0"]}, {"type": "made-up"}])
def test_case_response_schemas(coord, updates):
    agent = TestCaseAgent(ScriptedLLM({"test_cases": [case_data(**updates)]}),
                          ShortTermMemory(), coord.long)
    with pytest.raises(LLMResponseError):
        agent.run([story()], "context")
    assert agent.llm.calls == 2


def test_case_agent_discards_only_unmapped_proposals(coord):
    agent = TestCaseAgent(ScriptedLLM({"test_cases": [
        case_data(title="Unmapped case", covers=[]),
        case_data(title="Mapped case", covers=[1]),
    ]}), ShortTermMemory(), coord.long)
    cases = agent.run([story()], "context")
    assert [(case.id, case.title, case.covers) for case in cases] == [("TC-001", "Mapped case", [1])]
    assert agent.llm.calls == 1
    with pytest.raises(ValueError):
        TestCase.model_validate(case_data(id="TC-002", covers=[]))


def test_workflow_keeps_coverage_gaps_when_no_proposals_are_mapped(coord):
    class UnmappedLLM(MockLLM):
        def complete(self, system, prompt, **kwargs):
            if prompt.startswith("TASK: test_cases"):
                return json.dumps({"test_cases": [case_data(covers=[])]})
            return super().complete(system, prompt, **kwargs)

    coord.llm = UnmappedLLM()
    run = coord.run("login", max_stories=1, max_refine_rounds=0)
    assert run.stories and not run.test_cases
    assert run.coverage["percent"] == 0
    assert run.coverage["uncovered"]
    assert any("No mapped test cases" in note for note in run.notes)
    assert coord.load_run(run.run_id) == run


def test_schema_retry_can_recover(coord):
    class RetryLLM(MockLLM):
        calls = 0
        def complete(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return '{"stories": "wrong"}'
            return super().complete(*args, **kwargs)
    coord.llm = RetryLLM()
    assert coord.run("login", max_stories=1).stories


@pytest.mark.parametrize("failure", ["parse", "empty", "embed", "vectors", "write", "fsync", "rename"])
def test_failed_replacement_preserves_memory_and_disk(coord, tmp_path, monkeypatch, failure):
    old_chunks = deepcopy(coord.store.chunks)
    old_vectors = coord.store.matrix.copy()
    snapshot = coord.store.dir / "index.npz"
    old_bytes = snapshot.read_bytes()
    replacement = tmp_path / "replacement.md"
    replacement.write_text("# Changed\nThe system must export invoices as PDF.", encoding="utf-8")

    def fail(*args, **kwargs):
        raise OSError("injected failure")

    if failure == "parse":
        monkeypatch.setattr("sdlc.ingestion.parsers.parse_document", fail)
    elif failure == "empty":
        replacement.write_text("", encoding="utf-8")
    elif failure == "embed":
        monkeypatch.setattr(coord.embedder, "embed", fail)
    elif failure == "vectors":
        monkeypatch.setattr(coord.embedder, "embed", lambda texts: np.full((len(texts), 4096), np.nan))
    elif failure == "write":
        def partial_write(file, **kwargs):
            file.write(b"partial snapshot")
            raise OSError("disk full")
        monkeypatch.setattr("sdlc.rag.vectorstore.np.savez", partial_write)
    elif failure == "fsync":
        monkeypatch.setattr("sdlc.rag.vectorstore.os.fsync", fail)
    else:
        monkeypatch.setattr("sdlc.rag.vectorstore.os.replace", fail)
    with pytest.raises((OSError, ValueError)):
        coord.ingest_file(replacement, name="sample_brd.md")
    assert coord.store.chunks == old_chunks
    np.testing.assert_array_equal(coord.store.matrix, old_vectors)
    assert snapshot.read_bytes() == old_bytes
    restored = VectorStore(coord.store.dir, coord.embedder)
    assert restored.chunks == old_chunks
    np.testing.assert_array_equal(restored.matrix, old_vectors)
    assert not list(coord.store.dir.glob("tmp*.npz"))


def test_replacement_changes_revision_ids_and_keeps_other_document(coord, tmp_path):
    old_doc_id = coord.store.docs()["sample_brd.md"]["doc_id"]
    old_ids = {c.id for c in coord.store.chunks}
    other = tmp_path / "other.md"
    other.write_text("The system must export invoices.", encoding="utf-8")
    coord.ingest_file(other)
    other_ids = {c.id for c in coord.store.chunks if c.metadata["doc"] == "other.md"}
    coord.ingest_file("sample_docs/sample_brd.md")
    assert coord.store.docs()["sample_brd.md"]["doc_id"] == old_doc_id
    assert not old_ids & {c.id for c in coord.store.chunks}
    assert other_ids <= {c.id for c in coord.store.chunks}
    restored = VectorStore(coord.store.dir, coord.embedder)
    assert restored.chunks == coord.store.chunks
    np.testing.assert_array_equal(restored.matrix, coord.store.matrix)


def test_document_names_and_revisions_have_distinct_ids():
    names = ["a-b.md", "a_b.md", "A-b.md", "a b.md", "one/requirements.md", "two/requirements.md"]
    sections = [Section("Heading", "The system must lock login after five failures.")]
    chunks = [chunk_sections(sections, name)[0] for name in names]
    assert len({document_id(name) for name in names}) == len(names)
    assert len({c.id for c in chunks}) == len(names)
    again = chunk_sections(sections, names[0])[0]
    assert again.id != chunks[0].id
    assert again.metadata["doc_id"] == chunks[0].metadata["doc_id"]


def test_legacy_index_migration_and_delete_last_document(coord, tmp_path):
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    old_chunks = deepcopy(coord.store.chunks)
    for c in old_chunks:
        c.metadata.pop("doc_id")
    (legacy / "chunks.json").write_text(json.dumps([c.__dict__ for c in old_chunks]), encoding="utf-8")
    np.save(legacy / "vectors.npy", coord.store.matrix)
    store = VectorStore(legacy, coord.embedder)
    assert all(c.metadata["doc_id"] for c in store.chunks)
    assert store.delete_doc("sample_brd.md") == len(old_chunks)
    # Legacy files cannot resurrect a document after the new empty snapshot is committed.
    restored = VectorStore(legacy, coord.embedder)
    assert restored.docs() == {} and restored.matrix is None


@pytest.mark.parametrize("provider", ["typo", "", "claude"])
def test_unknown_llm_never_falls_back_to_mock(tmp_path, provider):
    with pytest.raises(ValueError, match="Unsupported LLM"):
        get_llm(Settings(data_dir=tmp_path, llm_provider=provider))


def test_unknown_embedder_does_not_fall_back(tmp_path):
    with pytest.raises(ValueError, match="Unsupported embedding"):
        get_embedder(Settings(data_dir=tmp_path, embedding_backend="typo"))


def test_huggingface_model_uses_single_setting_and_pinned_revision(monkeypatch):
    monkeypatch.setenv("HUGGINGFACE_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    settings = Settings()
    assert settings.embedding_backend == "sbert"
    assert settings.sbert_model == "BAAI/bge-small-en-v1.5"
    monkeypatch.setattr("sdlc.rag.embeddings._sbert_embedder", lambda *args: args)
    assert get_embedder(settings) == (
        "BAAI/bge-small-en-v1.5",
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        settings.embedding_batch_size,
    )


@pytest.mark.parametrize("kind", ["unknown", "jira", "testrail"])
def test_connectors_do_not_silently_fall_back(coord, monkeypatch, kind):
    for name in ["JIRA_BASE_URL", "TESTRAIL_BASE_URL"]:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError):
        get_connector(kind, coord.s)
    assert get_connector("mock", coord.s).name == "mock"


@pytest.mark.parametrize("kind, config", [
    ("jira", {"JIRA_BASE_URL": "https://example.invalid"}),
    ("testrail", {"TESTRAIL_BASE_URL": "https://example.invalid"}),
])
def test_partial_connector_configuration_errors_are_explicit(coord, monkeypatch, kind, config):
    for name in ["JIRA_EMAIL", "JIRA_API_TOKEN", "JIRA_PROJECT_KEY", "TESTRAIL_USER", "TESTRAIL_API_KEY"]:
        monkeypatch.delenv(name, raising=False)
    for key, value in config.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match="Missing .* integration configuration"):
        get_connector(kind, coord.s)


def test_separate_local_mock_connectors_keep_payload_types(coord):
    jira = get_connector("mock_jira", coord.s)
    testrail = get_connector("mock_testrail", coord.s)
    assert jira.name == "mock_jira"
    assert testrail.name == "mock_testrail"
    assert (coord.s.data_dir / "exports" / "jira").is_dir()
    assert (coord.s.data_dir / "exports" / "testrail").is_dir()


@pytest.mark.parametrize("endpoint, payload", [
    ("search", {"query": ""}), ("search", {"query": "   "}), ("search", {"query": 123}),
    ("search", {"query": "x" * 4001}),
    *[("search", {"query": "login", "k": value}) for value in [0, -1, 51, True, 1.5, "3"]],
    ("generate", {"query": " "}),
    *[("generate", {"query": "login", "max_stories": value}) for value in [0, -1, 21, True, "2"]],
    *[("generate", {"query": "login", "max_refine_rounds": value}) for value in [-1, 5, True, 1.5]],
    ("generate", {"query": "login", "k": 0}),
    ("generate", {"query": "login", "doc_type": "unsupported"}),
])
def test_api_rejects_invalid_requests(client, endpoint, payload):
    assert client.post(f"/{endpoint}", json=payload).status_code == 422


@pytest.mark.parametrize("kwargs", [{"query": " "}, {"query": "login", "k": 0},
                                    {"query": "login", "max_stories": 0},
                                    {"query": "login", "max_refine_rounds": -1}])
def test_direct_coordinator_inputs_are_validated(coord, kwargs):
    with pytest.raises(ValidationError):
        coord.run(**kwargs)


def test_api_normalizes_query_and_reports_mapped_coverage(client):
    response = client.post("/generate", json={"query": "  login  ", "max_stories": 1, "max_refine_rounds": 0})
    assert response.status_code == 200
    run = response.json()
    assert run["query"] == "login"
    assert run["coverage"]["semantic_verification"]["status"] == "not_performed"


def test_api_bad_llm_output_is_502(client, coord):
    coord.llm = ScriptedLLM({"stories": "invalid"})
    assert client.post("/generate", json={"query": "login"}).status_code == 502


def test_api_integration_errors_and_missing_runs(client, coord, monkeypatch):
    run = coord.run("login", max_stories=1)
    monkeypatch.delenv("JIRA_BASE_URL", raising=False)
    response = client.post("/push", json={"run_id": run.run_id, "target": "jira"})
    assert response.status_code == 409
    assert "approved publishing" in response.json()["detail"]
    assert client.post("/push", json={"run_id": run.run_id, "target": "typo"}).status_code == 422
    for path in ["/runs/00000000", "/runs/00000000/export/stories"]:
        assert client.get(path).status_code == 404
    assert client.post("/push", json={"run_id": "00000000", "target": "mock"}).status_code == 409


def test_jira_push_does_not_initialize_testrail(client, coord, monkeypatch):
    run = coord.run("login", max_stories=1)
    class FakeJira:
        def push_stories(self, result):
            return [{"key": "PROJ-1"}]
    def connector(kind, settings):
        assert kind == "jira"
        return FakeJira()
    monkeypatch.setattr("sdlc.api.get_connector", connector)
    assert client.post("/push", json={"run_id": run.run_id, "target": "jira"}).status_code == 409
