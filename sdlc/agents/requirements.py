"""Extract original statements, attach trusted provenance, and report review findings."""
import hashlib
import json
import re
from collections import defaultdict

from ..ingestion.chunking import document_id
from ..rag.retriever import citation_metadata
from ..models import (AnalysisResponse, Requirement, RequirementFinding, RequirementSource,
                      RequirementsResponse)
from .base import BaseAgent

from .prompts import REQUIREMENTS_EXTRACT as EXTRACT
from .prompts import REQUIREMENTS_ANALYZE as ANALYZE


def _digest(prefix, *parts):
    raw = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return prefix + "-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def requirement_id(doc_id: str, section: str, text: str) -> str:
    # Independent of query, model order, classification and ingestion revision UUID.
    return _digest("REQ", doc_id, section, " ".join(text.split()))


def requirement_batches(requirements, budget, token_counter=None, token_budget=None):
    """Bound each model call without dropping any requirement. Metadata stays outside the prompt."""
    batch, used, token_used = [], 0, 0
    for req in requirements:
        cost = 2 * len(req.text) + len(req.id) + 400
        token_cost = token_counter.count(req.text) * 2 + len(req.id) + 400 if token_counter else 0
        if cost > budget or (token_budget and token_cost > token_budget):
            raise ValueError(f"Requirement {req.id} exceeds the per-call context budget")
        if batch and (used + cost > budget or (token_budget and token_used + token_cost > token_budget)):
            yield batch
            batch, used, token_used = [], 0, 0
        batch.append(req)
        used += cost
        token_used += token_cost
    if batch:
        yield batch


def requirement_context(requirements):
    labels, lines = {}, []
    for req in requirements:
        source = req.sources[0]
        label = next((key for key, value in labels.items() if value == source.chunk_id), None)
        if label is None:
            label = f"S{len(labels) + 1}"
            labels[label] = source.chunk_id
        lines.append(f"[{label}] ({source.doc} > {source.section}, page {source.page})\n{req.text}")
    return "\n".join(lines), labels


def _body(text):
    text = re.sub(r"^(?:FR|NFR|BR|CON|REQ|C)-[\w-]+[:.]?\s*", "", text, flags=re.I)
    return " ".join(text.casefold().split()).rstrip(".!?")


class RequirementExtractionAgent(BaseAgent):
    name = "RequirementExtractionAgent"

    def run(self, hits):
        requirements, notes = {}, []
        for hit in hits:
            chunk = hit.chunk
            data = self._ask("requirements", EXTRACT, f"[S1]\n{chunk.text}",
                             {"section": chunk.metadata["section"], "source_requirement_ids": chunk.metadata.get("source_requirement_ids", [])},
                             RequirementsResponse)
            for candidate in data.requirements:
                text, quote = " ".join(candidate.text.split()), " ".join(candidate.evidence.split())
                quote_pattern = r"\s+".join(re.escape(word) for word in quote.split())
                if text not in quote or not re.search(quote_pattern, chunk.text):
                    notes.append(f"Rejected unsupported requirement excerpt from {chunk.id}.")
                    continue
                meta = chunk.metadata
                doc_id = meta.get("doc_id") or document_id(meta["doc"])
                rid = requirement_id(doc_id, meta["section"], text)
                sources = []
                for evidence_match in re.finditer(quote_pattern, chunk.text):
                    text_pattern = r"\s+".join(re.escape(word) for word in text.split())
                    for text_match in re.finditer(text_pattern, evidence_match.group()):
                        start = evidence_match.start() + text_match.start()
                        local_word = len(chunk.text[:start].split())
                        positions = meta.get("word_positions")
                        start_word = positions[local_word] if positions and local_word < len(positions) else (
                            meta["word_start"] + local_word if "word_start" in meta else None)
                        reference = citation_metadata(chunk, local_word)
                        fields = {key: value for key, value in reference.items() if key in RequirementSource.model_fields}
                        fields.update(doc_id=doc_id, doc=meta["doc"], doc_type=meta.get("doc_type", "Other"),
                                      section=meta["section"], page=meta.get("page"), chunk_id=chunk.id,
                                      evidence=evidence_match.group(), section_index=meta.get("section_index"), start_word=start_word)
                        sources.append(RequirementSource(**fields))
                if rid not in requirements:
                    requirements[rid] = Requirement(id=rid, text=text, category=candidate.category, sources=sources)
                else:
                    old = requirements[rid]
                    if old.category != candidate.category:
                        notes.append(f"Classification disagreement for {rid}; retained the first classification for review.")
                    for source in sources:
                        if source not in old.sources:
                            old.sources.append(source)
        return list(requirements.values()), notes

    def analyze(self, requirements: list[Requirement], budget: int):
        findings, notes = {}, ["Findings require human review; original requirement statements are unchanged."]

        def add(kind, ids, description, detector):
            ids = sorted(set(ids))
            key = (kind, tuple(ids))
            if key not in findings:
                findings[key] = RequirementFinding(id=_digest("FIND", kind, ids), kind=kind,
                                                  requirement_ids=ids, description=description, detector=detector)

        groups = defaultdict(list)
        for req in requirements:
            groups[_body(req.text)].append(req.id)
            positions = {(s.doc_id, s.section_index, s.start_word) for s in req.sources
                         if s.start_word is not None and s.section_index is not None}
            if len(positions) > 1:
                add("duplicate", [req.id], "The same original statement occurs at multiple source positions.", "rule")
        for ids in groups.values():
            if len(ids) > 1:
                add("duplicate", ids, "Original statements have identical wording apart from source reference labels.", "rule")

        # Each pair of batches is reviewed together so cross-document/batch conflicts are not skipped.
        batches = list(requirement_batches(requirements, budget // 2, self.tokens, self.settings.context_token_budget // 2))
        for i, left in enumerate(batches):
            for right in batches[i:]:
                batch = left if right is left else left + right
                payload = [{"id": r.id, "text": r.text, "category": r.category} for r in batch]
                context = "\n".join(f"{r.id}: {r.text}" for r in batch)
                data = self._ask("analyze_requirements", ANALYZE, context, {"requirements": payload}, AnalysisResponse)
                allowed = {r.id for r in batch}
                for finding in data.findings:
                    ids = finding.requirement_ids
                    if not set(ids).issubset(allowed) or (finding.kind in ("conflicting", "duplicate") and len(ids) < 2):
                        notes.append("Ignored an analysis finding with unsupported requirement references.")
                        continue
                    add(finding.kind, ids, finding.description, "llm")
        return list(findings.values()), notes
