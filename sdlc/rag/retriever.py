"""Independent BM25/vector candidates -> RRF -> optional reranking -> budgeted cited context."""
from dataclasses import dataclass, field

from ..config import Settings
from ..ingestion.chunking import Chunk
from ..validation import SearchRequest
from .tokens import TokenCounter

CITATION_KEYS = ("doc_id", "doc", "doc_type", "section", "page", "heading_path", "version", "content_hash",
                 "parsed_hash", "sheet", "cell_range", "table_id", "row_start", "row_end", "line_start", "line_end",
                 "bbox", "format", "paragraph_index", "source_part", "ocr_language", "source_spans", "parse_method", "ocr", "source_requirement_ids", "section_index", "word_start")


def citation_metadata(chunk, word_offset=None):
    meta = chunk.metadata.copy()
    if word_offset is not None:
        for span in meta.get("source_spans", []):
            if span["start"] <= word_offset < span["end"]:
                meta.update(span)
                break
    return {"chunk_id": chunk.id} | {key: meta.get(key) for key in CITATION_KEYS if key in meta}


@dataclass
class Retrieved:
    label: str
    chunk: Chunk
    score: float
    scores: dict = field(default_factory=dict)
    is_neighbor: bool = False

    @property
    def ref(self):
        return citation_metadata(self.chunk)


def reciprocal_rank_fusion(rankings, constant=60):
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            chunk = item[0]
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1 / (constant + rank)
    return scores


class Retriever:
    def __init__(self, store, char_budget=12000, settings=None):
        self.store, self.char_budget = store, char_budget
        self.settings = settings or Settings(context_char_budget=char_budget)
        self.tokens = TokenCounter(self.settings.token_backend, self.settings.tokenizer_encoding)
        self._reranker = None

    def retrieve(self, query, k=8, filters=None, mode=None, min_score=None, rerank=None,
                 include_neighbors=False, token_budget=None):
        request = SearchRequest(query=query, k=k)
        mode = mode or self.settings.retrieval_mode
        threshold = self.settings.min_relevance if min_score is None else min_score
        if mode not in {"hybrid", "vector", "keyword"} or not 0 <= threshold <= 1:
            raise ValueError("Invalid retrieval mode or relevance threshold")
        ordered, details = self._rank(request.query, max(k, self.settings.retrieval_candidates),
                                      filters, mode, threshold, rerank)
        return self._pack(ordered, details, k, filters, include_neighbors, token_budget)

    def _rank(self, query, pool, filters, mode, threshold, rerank):
        dense, keyword = self.store.rankings(query, pool, filters, vector=mode != "keyword",
                                             keyword=mode != "vector", min_vector_score=self.settings.min_vector_score)
        rankings = [dense, keyword] if mode == "hybrid" else [dense if mode == "vector" else keyword]
        fused = reciprocal_rank_fusion(rankings, self.settings.rrf_k)
        candidates, details = {}, {}
        for name, ranking in (("vector", dense), ("keyword", keyword)):
            for rank, (chunk, score) in enumerate(ranking, 1):
                candidates[chunk.id] = chunk
                details.setdefault(chunk.id, {}).update({name: score, name + "_rank": rank})
        denominator = len(rankings)
        for cid in details:
            details[cid]["rrf"] = fused[cid]
            details[cid]["relevance"] = fused[cid] * (self.settings.rrf_k + 1) / denominator
        ordered = sorted(candidates.values(), key=lambda c: (-details[c.id]["relevance"], c.id))
        ordered = [c for c in ordered if details[c.id]["relevance"] >= threshold]
        enabled = self.settings.reranker != "none" if rerank is None else rerank
        if enabled and self.settings.reranker != "cross_encoder":
            raise ValueError("Configure RERANKER=cross_encoder before requesting reranking")
        if enabled and ordered:
            if self._reranker is None:
                self._reranker = self._load_reranker()
            values = self._reranker.score(query, ordered)
            if len(values) != len(ordered) or any(not 0 <= value <= 1 for value in values):
                raise ValueError("Reranker returned invalid scores")
            for chunk, score in zip(ordered, values):
                details[chunk.id]["rerank"] = score
            ordered = sorted((c for c in ordered if details[c.id]["rerank"] >= self.settings.min_rerank_score),
                             key=lambda c: (-details[c.id]["rerank"], c.id))
        return ordered, details

    def _pack(self, ordered, details, k, filters, include_neighbors, token_budget):
        chosen, seen, characters, tokens = [], set(), 0, 0
        budget = self.settings.context_token_budget if token_budget is None else token_budget
        if type(budget) is not int or budget < 1 or budget > self.settings.context_token_budget:
            raise ValueError("Token budget must be positive and cannot exceed the configured context budget")
        def add(chunk, neighbor=False):
            nonlocal characters, tokens
            key = (chunk.metadata.get("doc_id"), chunk.metadata.get("version"), chunk.metadata.get("section_index"),
                   tuple(chunk.metadata.get("word_positions", [])), " ".join(chunk.text.split()))
            if key in seen:
                return False
            hit = Retrieved(f"S{len(chosen) + 1}", chunk, details.get(chunk.id, {}).get("relevance", 0),
                            details.get(chunk.id, {}), neighbor)
            rendered = self.format_context([hit])
            rendered = ("\n" if chosen else "") + rendered
            cost = self.tokens.count(rendered)
            if characters + len(rendered) > self.char_budget or tokens + cost > budget:
                return False  # skip an oversized hit, still consider smaller later hits
            seen.add(key)
            chosen.append(hit)
            characters += len(rendered)
            tokens += cost
            return True
        seeds = []
        for chunk in ordered:
            if len(seeds) >= k:
                break
            if add(chunk):
                seeds.append(chunk)
        if include_neighbors:
            for seed in seeds:
                for neighbor in self._neighbors(seed, filters):
                    add(neighbor, True)
        return chosen

    def _neighbors(self, seed, filters):
        origin = seed.metadata
        for direction in ("previous_chunk_id", "next_chunk_id"):
            current = seed
            for _ in range(self.settings.neighbor_radius):
                chunk_id = current.metadata.get(direction)
                neighbor = self.store.get_chunk(chunk_id) if chunk_id else None
                if neighbor is None:
                    break
                meta = neighbor.metadata
                if meta.get("version") != origin.get("version") or meta.get("doc_id") != origin.get("doc_id"):
                    break
                if not self.store._match(meta, filters):
                    break
                same_section = meta.get("section_index") == origin.get("section_index")
                shared_requirements = set(meta.get("source_requirement_ids", [])).intersection(
                    origin.get("source_requirement_ids", []))
                if not (same_section or shared_requirements):
                    break
                yield neighbor
                current = neighbor

    def _load_reranker(self):
        from .reranker import CrossEncoderReranker
        return CrossEncoderReranker(self.settings.reranker_model)

    @staticmethod
    def format_context(items):
        return "\n".join(f"[{r.label}] ({r.chunk.metadata['doc']} > {r.chunk.metadata['section']}, "
                         f"version {r.chunk.metadata.get('version', 1)}, page {r.chunk.metadata.get('page')}, "
                         f"sheet {r.chunk.metadata.get('sheet')})\n{r.chunk.text}" for r in items)
