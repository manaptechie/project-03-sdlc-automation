"""Small labeled retrieval evaluation, isolated from the user's active index."""
import hashlib
import tempfile
from dataclasses import replace
from pathlib import Path

from pydantic import Field

from ..ingestion.chunking import chunk_sections
from ..ingestion.parsers import parse_document
from ..models import Text, ValidatedModel
from ..validation import Query
from .embeddings import get_embedder
from .retriever import Retriever
from .tokens import TokenCounter
from .vectorstore import VectorStore

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT / "evaluation" / "retrieval_labels.json"


class Judgment(ValidatedModel):
    doc: Text
    requirement_ref: Text


class EvaluationQuery(ValidatedModel):
    id: Text
    query: Query
    relevant: list[Judgment] = Field(min_length=1)
    filters: dict = Field(default_factory=dict)


class Dataset(ValidatedModel):
    description: str
    corpus: list[Text] = Field(min_length=1)
    queries: list[EvaluationQuery] = Field(min_length=1)


def ranking_metrics(retrieved_ids, relevant_ids, k):
    if type(k) is not int or k < 1 or not relevant_ids:
        raise ValueError("Evaluation requires a positive K and nonempty relevance judgments")
    ranked = list(retrieved_ids)[:k]
    relevant = set(relevant_ids)
    count = len(set(ranked).intersection(relevant))
    reciprocal_rank = next((1 / rank for rank, cid in enumerate(ranked, 1) if cid in relevant), 0.0)
    return {"recall_at_k": count / len(relevant), "precision_at_k": count / k, "mrr": reciprocal_rank}


def evaluate_queries(retriever, queries, k=3, mode="hybrid"):
    chunks = retriever.store.all_chunks()
    rows = []
    for query in queries:
        relevant = set()
        for judgment in query.relevant:
            matches = {c.id for c in chunks if c.metadata.get("doc") == judgment.doc
                       and judgment.requirement_ref in c.metadata.get("source_requirement_ids", [])}
            if not matches:
                raise ValueError(f"Unresolved relevance label for {query.id}: {judgment.doc}/{judgment.requirement_ref}")
            relevant.update(matches)
        hits = retriever.retrieve(query.query, k=k, mode=mode, filters=query.filters, include_neighbors=False)
        ids = [hit.chunk.id for hit in hits]
        rows.append({"id": query.id, "query": query.query, **ranking_metrics(ids, relevant, k),
                     "retrieved": [{"doc": hit.ref["doc"], "section": hit.ref["section"],
                                    "requirement_refs": hit.chunk.metadata.get("source_requirement_ids", [])} for hit in hits],
                     "relevant_chunks": len(relevant)})
    return {"k": k, "mode": mode, "queries": len(rows),
            "metrics": {key: round(sum(row[key] for row in rows) / len(rows), 6)
                        for key in ("recall_at_k", "precision_at_k", "mrr")}, "per_query": rows}


def evaluate_fixture(settings, k=3, mode="all", dataset_path=None):
    if type(k) is not int or not 1 <= k <= 50 or mode not in {"all", "hybrid", "vector", "keyword"}:
        raise ValueError("Evaluation requires K in 1..50 and a supported retrieval mode")
    path = Path(dataset_path) if dataset_path else DEFAULT_DATASET
    dataset = Dataset.model_validate_json(path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes())
    with tempfile.TemporaryDirectory(prefix="sdlc-evaluation-") as directory:
        local = replace(settings, data_dir=Path(directory))
        embedder = get_embedder(local)
        store = VectorStore(local.data_dir / "index", embedder)
        counter = TokenCounter(local.token_backend, local.tokenizer_encoding)
        for relative in dataset.corpus:
            source = (ROOT / relative).resolve()
            if not source.is_relative_to(ROOT):
                raise ValueError("Evaluation corpus paths must stay inside the project")
            digest.update(source.read_bytes())
            sections = parse_document(source, local)
            chunks = chunk_sections(sections, source.name, "BRD", local.chunk_words, local.chunk_overlap,
                                    counter, local.context_token_budget, local.context_char_budget)
            store.replace_doc(source.name, chunks)
        retriever = Retriever(store, local.context_char_budget, local)
        modes = ["vector", "keyword", "hybrid"] if mode == "all" else [mode]
        results = {item: evaluate_queries(retriever, dataset.queries, k, item) for item in modes}
        return {"dataset": str(path.name), "dataset_hash": digest.hexdigest(), "description": dataset.description,
                "embedding": embedder.signature, "reranker": local.reranker, "token_backend": local.token_backend,
                "retrieval_settings": {name: getattr(local, name) for name in ("chunk_words", "chunk_overlap", "retrieval_candidates",
                    "rrf_k", "min_relevance", "min_vector_score", "min_rerank_score", "context_char_budget", "context_token_budget")},
                "results": results}
