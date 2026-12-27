"""Pack structural units; requirement statements and table rows are never cut at target word counts."""
import hashlib
import re
import uuid
from dataclasses import dataclass, field

from .parsers import Block, REQUIREMENT_RE, Section, _blocks


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


def document_id(name):
    return "doc-" + hashlib.sha256(name.encode("utf-8")).hexdigest()


def _units(section, max_words, overlap):
    units, offset = [], 0
    original_blocks = section.blocks or _blocks(section.text.splitlines())
    blocks = []
    for block in original_blocks:
        reference = REQUIREMENT_RE.search(block.text)
        if block.kind == "paragraph" and reference and reference.start() > 0:
            for part in re.split(r"(?<=[.!?])\s+|(?=\b(?:FR|NFR|BR|CON|REQ|C)-\d+:)", block.text):
                if part.strip():
                    kind = "requirement" if REQUIREMENT_RE.match(part.strip()) else "paragraph"
                    blocks.append(Block(kind, part.strip(), block.metadata.copy()))
        else:
            blocks.append(block)
    for block_index, block in enumerate(blocks):
        words = block.text.split()
        base = offset
        offset += len(words)
        unit_id = hashlib.sha256(f"{section.title}:{block_index}:{block.text}".encode("utf-8")).hexdigest()
        pieces = []
        if block.kind == "table":
            lines = block.text.splitlines()
            header = lines[0] if lines else ""
            row_offset = base
            header_positions = list(range(base, base + len(header.split())))
            for row_index, line in enumerate(lines):
                positions = list(range(row_offset, row_offset + len(line.split())))
                row_offset += len(line.split())
                if row_index == 1 and all(c in "|-: \t" for c in line):
                    continue
                text = line if row_index == 0 else header + "\n" + line
                mapped = positions if row_index == 0 else header_positions + positions
                pieces.append((text, mapped, block.metadata | {"row_start": row_index + 1, "row_end": row_index + 1,
                                                               "is_header": row_index == 0}, "table_row"))
        elif block.kind == "table_row":
            header = block.metadata.get("table_header", "")
            text = block.text if block.metadata.get("is_header") else header + "\n" + block.text
            # Header offsets are not used as evidence of the row's physical location.
            mapped = [None] * (len(header.split()) if not block.metadata.get("is_header") else 0)
            mapped += list(range(base, base + len(words)))
            pieces.append((text, mapped, block.metadata.copy(), "table_row"))
        elif len(words) > max_words and block.kind == "paragraph" and not REQUIREMENT_RE.search(block.text) and not re.search(r"\b(must|shall|should|may|only)\b", block.text, re.I):
            step = max_words - overlap
            for start in range(0, len(words), step):
                window = words[start:start + max_words]
                pieces.append((" ".join(window), list(range(base + start, base + start + len(window))),
                               block.metadata | {"fragment_index": start // step}, "paragraph"))
                if start + max_words >= len(words):
                    break
        else:
            pieces.append((block.text, list(range(base, base + len(words))), block.metadata.copy(), block.kind))
        for text, positions, metadata, kind in pieces:
            refs = list(dict.fromkeys(m.group().rstrip(".-") for m in REQUIREMENT_RE.finditer(text)))
            units.append({"text": text, "positions": positions, "metadata": metadata, "kind": kind,
                          "unit_id": unit_id, "source_requirement_ids": refs})
    return units


def chunk_sections(sections: list[Section], doc_name: str, doc_type="BRD", max_words=160, overlap=30,
                   token_counter=None, token_budget=None, char_budget=None):
    if max_words < 1 or not 0 <= overlap < max_words:
        raise ValueError("Chunk overlap must be nonnegative and smaller than max_words")
    chunks, doc_id, revision = [], document_id(doc_name), uuid.uuid4().hex
    for section_index, section in enumerate(sections):
        units = _units(section, max_words, overlap)
        batch = []
        def exceeds_budget(items):
            text = "\n".join(item["text"] for item in items)
            return ((char_budget is not None and len(text) > char_budget) or
                    (token_budget is not None and token_counter.count(text) > token_budget))
        def emit():
            if not batch:
                return
            text = "\n".join(unit["text"] for unit in batch)
            if exceeds_budget(batch):
                raise ValueError(f"An indivisible requirement/table row in {section.title!r} exceeds the context budget; increase the budget or revise the source")
            positions, spans = [], []
            for unit in batch:
                start = len(positions)
                positions.extend(unit["positions"])
                spans.append(unit["metadata"] | {"start": start, "end": len(positions), "kind": unit["kind"],
                                                  "unit_id": unit["unit_id"], "source_requirement_ids": unit["source_requirement_ids"]})
            concrete = [position for position in positions if position is not None]
            meta = section.metadata | {"doc": doc_name, "doc_id": doc_id, "doc_type": doc_type,
                "section": section.title, "page": section.page, "section_index": section_index,
                "word_start": min(concrete) if concrete else 0, "word_positions": positions,
                "source_spans": spans, "chunker_version": "requirements-v1",
                "source_requirement_ids": list(dict.fromkeys(ref for unit in batch for ref in unit["source_requirement_ids"]))}
            for key in ("sheet", "table_id", "cell_range", "line_start", "line_end", "row_start", "row_end"):
                values = [span[key] for span in spans if key in span]
                if values and len(set(map(str, values))) == 1:
                    meta[key] = values[0]
            meta["chunk_content_hash"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
            chunks.append(Chunk(f"{doc_id}-{revision}-{len(chunks):04d}", text, meta))
        for unit in units:
            if batch and (sum(len(item["positions"]) for item in batch) + len(unit["positions"]) > max_words
                          or exceeds_budget(batch + [unit])):
                emit()
                carry, count = [], 0
                for previous in reversed(batch):
                    if count + len(previous["positions"]) > overlap:
                        break
                    carry.insert(0, previous)
                    count += len(previous["positions"])
                batch = carry
                # A large requirement remains whole; optional overlap must not force a budget failure.
                if batch and (len(unit["positions"]) > max_words or exceeds_budget(batch + [unit])):
                    batch = []
            batch.append(unit)
        emit()
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        chunk.metadata["previous_chunk_id"] = chunks[i - 1].id if i else None
        chunk.metadata["next_chunk_id"] = chunks[i + 1].id if i + 1 < len(chunks) else None
    return chunks
