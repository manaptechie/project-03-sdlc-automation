"""Independent hybrid ranks, budgets, optional backends, source isolation and metric correctness."""
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sdlc.agents.base import LLMResponseError
from sdlc.agents.requirements import RequirementExtractionAgent
from sdlc.config import Settings
from sdlc.ingestion.chunking import Chunk
from sdlc.memory import ShortTermMemory
from sdlc.rag.embeddings import SBERTEmbedder
from sdlc.rag.evaluation import EvaluationQuery, evaluate_fixture, evaluate_queries, ranking_metrics
from sdlc.rag.keyword import bm25_scores
from sdlc.rag.retriever import Retrieved, reciprocal_rank_fusion
from sdlc.rag.tokens import TokenCounter

ROOT = Path(__file__).resolve().parents[1]


def test_rrf_fuses_independent_rank_positions():
    a, b, c = [Chunk(name, name) for name in "abc"]
    scores = reciprocal_rank_fusion([[(a, 100), (b, 10)], [(b, 0.1), (c, 0.01)]], 60)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["c"] == pytest.approx(1 / 62)
    assert max(scores, key=scores.get) == "b"


def test_bm25_preserves_exact_requirement_ids():
    scores = bm25_scores("FR-5", ["FR-3: Lock login", "FR-5: Validate loan amount"])
    assert scores[1] > 0 and scores[0] == 0
    assert bm25_scores("unmatched", ["login", "loan"]) == [0, 0]


def test_keyword_candidates_are_not_filtered_to_dense_candidates(coord, monkeypatch):
    chunks = coord.store.all_chunks()
    target, wrong1, wrong2 = chunks[0], chunks[1], chunks[2]
    monkeypatch.setattr(coord.store, "rankings", lambda *args, **kwargs: ([(wrong1, 1), (wrong2, 0.9)], [(target, 2)]))
    hits = coord.retriever.retrieve("login", k=3)
    assert target.id in {hit.chunk.id for hit in hits}
    result = next(hit for hit in hits if hit.chunk.id == target.id)
    assert "keyword" in result.scores and "vector" not in result.scores


def test_hybrid_exact_id_retrieval_and_score_components(coord):
    hits = coord.retriever.retrieve("FR-5", k=3)
    assert "FR-5" in hits[0].chunk.metadata["source_requirement_ids"]
    assert hits[0].scores["keyword"] > 0 and hits[0].scores["rrf"] > 0
    assert all(0 <= hit.score <= 1 for hit in hits)
    assert coord.retriever.retrieve("utterly_unmatched_xyz", mode="keyword") == []


def test_metadata_filters_apply_to_both_candidate_channels(coord):
    section = "2. User Registration and Login"
    for mode in ["hybrid", "keyword", "vector"]:
        hits = coord.retriever.retrieve("login", mode=mode, filters={"section": section, "version": 1})
        assert hits and all(h.ref["section"] == section and h.ref["version"] == 1 for h in hits)
        assert coord.retriever.retrieve("login", mode=mode, filters={"sheet": "absent"}) == []
    assert coord.retriever.retrieve("loan", filters={"source_requirement_ids": "FR-5"})


def test_thresholds_and_oversized_hits_do_not_hide_smaller_context(coord, monkeypatch):
    original = coord.store.chunks[0]
    large = Chunk("large", "login " * 500, original.metadata.copy())
    small = Chunk("small", "FR-1: Login works.", original.metadata.copy())
    monkeypatch.setattr(coord.store, "rankings", lambda *args, **kwargs: ([(large, 1), (small, 0.9)], []))
    coord.retriever.char_budget = 230
    hits = coord.retriever.retrieve("login", mode="vector", k=2, token_budget=230)
    assert [h.chunk.id for h in hits] == ["small"]
    assert len(coord.retriever.format_context(hits)) <= 230
    assert coord.retriever.retrieve("login", mode="vector", min_score=1, k=2, token_budget=230) == []
    with pytest.raises(ValueError, match="configured"):
        coord.retriever.retrieve("login", token_budget=90000)


def test_neighbor_context_stays_in_same_document_version_and_section(coord, tmp_path):
    path = tmp_path / "neighbor.md"
    path.write_text("## Related\n" + "\n".join(f"FR-{i}: The system must export report{i}." for i in range(8)) +
                    "\n## Unrelated\nFR-90: The system must lock accounts.", encoding="utf-8")
    coord.s.chunk_words, coord.s.chunk_overlap = 12, 0
    coord.ingest_file(path)
    hits = coord.retriever.retrieve("report3", k=1, mode="keyword", filters={"doc": path.name}, include_neighbors=True)
    assert len(hits) > 1 and any(hit.is_neighbor for hit in hits)
    assert len({h.chunk.id for h in hits}) == len(hits)
    assert all(h.ref["doc"] == path.name and h.ref["version"] == 1 and h.ref["section"] == "Related" for h in hits)
    context = coord.retriever.format_context(hits)
    assert coord.retriever.tokens.count(context) <= coord.s.context_token_budget


def test_context_dedup_preserves_distinct_document_sources(coord, monkeypatch):
    first = coord.store.chunks[0]
    duplicate = Chunk("copy", first.text, first.metadata.copy())
    other_meta = first.metadata | {"doc_id": "another-doc", "doc": "another.md"}
    other = Chunk("other", first.text, other_meta)
    monkeypatch.setattr(coord.store, "rankings", lambda *args, **kwargs: ([(first, 1), (duplicate, 0.9), (other, 0.8)], []))
    hits = coord.retriever.retrieve("login", mode="vector", k=3)
    assert len(hits) == 2 and {h.ref["doc"] for h in hits} == {first.metadata["doc"], "another.md"}


def test_reranking_is_lazy_and_changes_order(coord, monkeypatch):
    coord.s.reranker = "cross_encoder"
    loaded = []
    class Reranker:
        def score(self, query, chunks):
            return [0.1 if "Login" in c.metadata["section"] else 0.95 for c in chunks]
    def load():
        loaded.append(True)
        return Reranker()
    monkeypatch.setattr(coord.retriever, "_load_reranker", load)
    assert loaded == []
    coord.s.min_rerank_score = 0.8
    hits = coord.retriever.retrieve("loan login", k=3)
    assert loaded == [True] and hits
    assert all(hit.scores["rerank"] >= 0.8 for hit in hits)
    coord.retriever.retrieve("loan login", k=3)
    assert loaded == [True]


def test_reranker_failure_never_returns_a_silent_fallback(coord, monkeypatch):
    coord.s.reranker = "cross_encoder"
    calls = []
    class Reranker:
        def score(self, query, chunks):
            return [0.9] * len(chunks)
    def load():
        calls.append(True)
        if len(calls) == 1:
            raise RuntimeError("temporary model failure")
        return Reranker()
    monkeypatch.setattr(coord.retriever, "_load_reranker", load)
    with pytest.raises(RuntimeError, match="temporary"):
        coord.retriever.retrieve("login")
    assert coord.retriever.retrieve("login") and len(calls) == 2


def test_reranking_requires_explicit_configuration(coord):
    with pytest.raises(ValueError, match="Configure RERANKER"):
        coord.retriever.retrieve("login", rerank=True)


def test_tokens_are_unicode_safe_and_full_prompt_budget_is_enforced(coord):
    counter = TokenCounter()
    text = "\u0928\u092e\u0938\u094d\u0924\u0947"
    assert counter.count(text) == len(text.encode("utf-8")) > len(text)
    coord.s.llm_context_tokens, coord.s.llm_output_tokens = 100, 50
    agent = RequirementExtractionAgent(coord.llm, ShortTermMemory(), coord.long)
    hit = Retrieved("S1", coord.store.chunks[0], 1)
    with pytest.raises(LLMResponseError, match="not truncated"):
        agent.run([hit])


def test_optional_tiktoken_backend_is_configured_explicitly(monkeypatch):
    monkeypatch.setitem(sys.modules, "tiktoken", SimpleNamespace(get_encoding=lambda name: SimpleNamespace(
        encode=lambda text, disallowed_special: text.split())))
    assert TokenCounter("tiktoken").count("one two three") == 3
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    with pytest.raises(ValueError, match="Install tiktoken"):
        TokenCounter("tiktoken")


def test_semantic_embeddings_pool_all_token_windows_and_record_revision(monkeypatch):
    windows = []
    class Tokenizer:
        def num_special_tokens_to_add(self, pair=False):
            return 2
        def encode(self, text, add_special_tokens=False):
            return list(range(len(text.split())))
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(i) for i in ids)
    class Model:
        max_seq_length = 5
        tokenizer = Tokenizer()
        def __init__(self, *args, **kwargs):
            pass
        def __getitem__(self, index):
            return SimpleNamespace(auto_model=SimpleNamespace(config=SimpleNamespace(_commit_hash="a" * 40)))
        def get_sentence_embedding_dimension(self):
            return 2
        def encode(self, texts, **kwargs):
            windows.extend(texts)
            return np.array([[len(text) + 1, 1] for text in texts], dtype="float32")
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Model))
    embedder = SBERTEmbedder("fixture-model")
    vectors = embedder.embed(["zero one two three four five six seven"])
    assert len(windows) == 3 and "7" in windows[-1]
    assert vectors.shape == (1, 2) and np.linalg.norm(vectors[0]) == pytest.approx(1)
    assert embedder.signature["revision"] == "a" * 40


def test_missing_optional_semantic_dependency_raises_instead_of_hashing(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ValueError, match="Install sentence-transformers"):
        SBERTEmbedder("fixture-model")


@pytest.mark.parametrize("updates", [
    {"retrieval_mode": "unknown"}, {"rrf_k": 0}, {"min_relevance": 2}, {"min_vector_score": -1},
    {"context_token_budget": 0}, {"reranker": "unknown"}, {"neighbor_radius": 4},
    {"ocr_enabled": "false"}, {"chunk_words": 0}, {"token_backend": "unknown"},
])
def test_invalid_rag_configuration_is_rejected(tmp_path, updates):
    with pytest.raises(ValueError):
        Settings(data_dir=tmp_path, **updates)


def test_complete_document_processing_never_calls_ranked_retrieval(coord, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Complete processing called top-k retrieval")
    monkeypatch.setattr(coord.retriever, "retrieve", forbidden)
    report = coord.extract_requirements(mode="document", k=1, analyze=False,
                                        retrieval_options={"min_score": 1, "token_budget": 1})
    assert report.scope.all_selected_chunks_processed and len(report.requirements) == 11


def test_metric_definitions_and_duplicate_result_slots():
    result = ranking_metrics(["wrong", "a", "a", "b"], {"a", "b"}, 3)
    assert result == {"recall_at_k": 0.5, "precision_at_k": 1 / 3, "mrr": 0.5}
    assert ranking_metrics([], {"a"}, 3) == {"recall_at_k": 0, "precision_at_k": 0, "mrr": 0}
    assert ranking_metrics(["a", "b"], {"a", "b"}, 2) == {"recall_at_k": 1, "precision_at_k": 1, "mrr": 1}


def test_labeled_evaluation_runs_in_isolation_and_resolves_labels(coord):
    before = (coord.store.dir / "index.npz").read_bytes()
    report = evaluate_fixture(coord.s, k=3)
    assert set(report["results"]) == {"vector", "keyword", "hybrid"}
    assert report["results"]["hybrid"]["queries"] == 14
    for result in report["results"].values():
        assert all(0 <= value <= 1 for value in result["metrics"].values())
    assert (coord.store.dir / "index.npz").read_bytes() == before
    query = EvaluationQuery(id="bad-label", query="login", relevant=[{"doc": "missing", "requirement_ref": "FR-1"}])
    with pytest.raises(ValueError, match="Unresolved"):
        evaluate_queries(coord.retriever, [query])


@pytest.mark.parametrize("payload", [
    {"mode": "unknown"}, {"min_score": -0.1}, {"min_score": "0.4"}, {"min_score": True},
    {"page": 0}, {"version": 0}, {"rerank": "false"}, {"token_budget": 0},
])
def test_search_api_validates_new_controls(client, payload):
    assert client.post("/search", json={"query": "login", **payload}).status_code == 422


def test_search_and_evaluation_api_return_rank_details_and_stable_sources(client):
    response = client.post("/search", json={"query": "FR-5", "mode": "hybrid", "requirement_ref": "FR-5"})
    assert response.status_code == 200 and response.json()
    hit = response.json()[0]
    assert "keyword" in hit["scores"] and hit["version"] == 1 and hit["content_hash"]
    assert client.get(f"/sources/{hit['chunk_id']}").json()["text"] == hit["text"]
    result = client.post("/retrieval/evaluate", json={"k": 3, "mode": "keyword"})
    assert result.status_code == 200 and result.json()["results"]["keyword"]["queries"] == 14
    assert client.post("/retrieval/evaluate", json={"k": 0}).status_code == 422


def test_query_artifact_workflow_accepts_retrieval_and_source_controls(client):
    report = client.post("/requirements/extract", json={"mode": "query", "query": "FR-5",
                          "retrieval_mode": "keyword", "requirement_ref": "FR-5", "include_neighbors": True}).json()
    assert report["requirements"] and report["scope"]["filters"]["source_requirement_ids"] == "FR-5"
    run = client.post("/generate", json={"query": "FR-5", "retrieval_mode": "hybrid", "requirement_ref": "FR-5", "max_stories": 1})
    assert run.status_code == 200
    assert all(source["version"] == 1 and source["content_hash"] for req in run.json()["requirements"] for source in req["sources"])


def test_cli_search_versions_evaluation_and_reindex(tmp_path):
    env = os.environ | {"DATA_DIR": str(tmp_path / "data"), "LLM_PROVIDER": "mock",
                        "HUGGINGFACE_EMBEDDING_MODEL": "test-dim-4096",
                        "PYTHONIOENCODING": "utf-8"}
    def cli(*args, environment=None):
        result = subprocess.run([sys.executable, "-c", "from tests.conftest import offline_cli; offline_cli()", *args],
                                cwd=ROOT, env=environment or env,
                                capture_output=True, text=True, encoding="utf-8", timeout=60)
        assert result.returncode == 0, result.stderr
        return result.stdout
    cli("ingest", "sample_docs/sample_brd.md")
    hits = json.loads(cli("search", "FR-5", "--retrieval-mode", "keyword", "--requirement-ref", "FR-5"))
    assert hits and hits[0]["version"] == 1
    cli("ingest", "sample_docs/sample_brd.md")
    assert len(json.loads(cli("versions", "sample_brd.md"))) == 2
    from sdlc.workbench import Workbench

    workbench = Workbench(Settings(data_dir=tmp_path / "data", llm_provider="mock"))
    project = workbench.create("Semantic migration")["id"]
    try:
        workspace = workbench.coordinator(project)
        workspace.ingest_file("sample_docs/sample_brd.md")
        chunk_ids = {chunk.id for chunk in workspace.store.chunks}
        workspace.long.remember("Use concise acceptance criteria")
    finally:
        workbench.executor.shutdown(wait=True)
    new_env = env | {"HUGGINGFACE_EMBEDDING_MODEL": "test-dim-256"}
    reindexed = json.loads(cli("reindex", "--all-projects", environment=new_env))
    assert reindexed["embedding"]["dimensions"] == 256
    assert reindexed["projects"][project] == {"chunks": len(chunk_ids), "memory_notes": 1}
    migrated = Workbench(Settings(data_dir=tmp_path / "data", llm_provider="mock", sbert_model="test-dim-256"))
    try:
        workspace = migrated.coordinator(project)
        assert {chunk.id for chunk in workspace.store.chunks} == chunk_ids
        assert workspace.long.recall("concise acceptance criteria") == ["Use concise acceptance criteria"]
    finally:
        migrated.executor.shutdown(wait=True)
    assert json.loads(cli("search", "login", environment=new_env))
    output = tmp_path / "evaluation.json"
    report = json.loads(cli("evaluate", "--k", "3", "--mode", "hybrid", "--output", str(output)))
    assert output.exists() and report["results"]["hybrid"]["queries"] == 14
def test_dense_search_uses_chroma_with_project_and_document_scope(coord, tmp_path, monkeypatch):
    from sdlc.rag.vectorstore import VectorStore

    source = tmp_path / "separate.md"
    source.write_text("# Billing\n\nFR-77: The system must export invoice records.", encoding="utf-8")
    coord.ingest_file(source)
    store = coord.store
    expected = {chunk.id for chunk in store.all_chunks({"doc": "separate.md"})}
    other = VectorStore(tmp_path / "other-index", coord.embedder)
    other.add(store.all_chunks({"doc": "sample_brd.md"}))
    calls = []
    query = type(store._collection).query

    def observe(collection, **kwargs):
        calls.append((collection.name, set(kwargs["ids"])))
        return query(collection, **kwargs)

    monkeypatch.setattr(type(store._collection), "query", observe)
    dense, keyword = store.rankings("export invoices", filters={"doc": "separate.md"})
    assert dense and keyword
    assert {chunk.id for chunk, _ in dense} <= expected
    assert calls == [(store._collection.name, expected)]
    assert other._collection.name != store._collection.name
    assert other.search("export invoices", filters={"doc": "separate.md"}) == []


def test_failed_chroma_stage_keeps_previous_search_and_snapshot(coord, monkeypatch):
    store = coord.store
    snapshot = store.dir / "index.npz"
    before = snapshot.read_bytes()
    original = store._collection.name
    original_hits = store.search("login")
    collection_names = {collection.name for collection in store._client.list_collections()}

    def fail(*args, **kwargs):
        raise RuntimeError("Chroma insertion failed")

    monkeypatch.setattr(type(store._collection), "add", fail)
    with pytest.raises(RuntimeError, match="Chroma insertion failed"):
        coord.ingest_file("sample_docs/sample_brd.md")
    assert snapshot.read_bytes() == before
    assert store._collection.name == original
    assert store.search("login") == original_hits
    assert {collection.name for collection in store._client.list_collections()} == collection_names
