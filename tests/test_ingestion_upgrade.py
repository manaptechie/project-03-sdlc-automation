"""Structured parsing, traceable chunks, OCR boundaries and atomic document versions."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from docx import Document
from openpyxl import Workbook

from sdlc.agents.coordinator import Coordinator
from sdlc.config import Settings
from sdlc.ingestion.chunking import chunk_sections
from sdlc.ingestion.parsers import Section, parse_document, parse_pdf
from sdlc.memory import LongTermMemory
from tests.conftest import FixtureEmbedder
from sdlc.rag.tokens import TokenCounter
from sdlc.rag.vectorstore import VectorStore


def test_markdown_hierarchy_setext_code_and_tables_are_preserved(tmp_path):
    path = tmp_path / "structure.md"
    path.write_text("# Portal\nIntro paragraph.\n## Account\nFR-1: The system must lock login.\n"
                    "\n| ID | Rule |\n| --- | --- |\n| BR-1 | Applicants must be 18. |\n"
                    "\n```python\n# this is code, not a heading\nprint('hello')\n```\n"
                    "Next Section\n------------\nCON-1: The API must use Python.\n", encoding="utf-8")
    sections = parse_document(path)
    account = next(s for s in sections if s.title == "Account")
    assert account.metadata["heading_path"] == ["Portal", "Account"]
    assert {b.kind for b in account.blocks} >= {"requirement", "table", "code"}
    assert "# this is code" in account.text
    assert not any(s.title == "this is code, not a heading" for s in sections)
    assert any(s.title == "Next Section" for s in sections)
    assert all(b.metadata["line_start"] >= 1 for b in account.blocks)


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "cp1252"])
def test_text_encoding_has_no_silent_character_loss(tmp_path, encoding):
    path = tmp_path / "encoding.txt"
    text = "1. Rules\nFR-1: The system must display caf\u00e9 prices."
    path.write_bytes(text.encode(encoding))
    assert "caf\u00e9" in parse_document(path)[0].text


def test_docx_tables_stay_between_their_original_paragraphs(tmp_path):
    path = tmp_path / "ordered.docx"
    doc = Document()
    doc.add_heading("Portal", 1)
    doc.add_heading("Registration", 2)
    doc.add_paragraph("FR-1: The system must register customers.")
    table = doc.add_table(rows=2, cols=3)
    for cell, value in zip(table.rows[0].cells, ["ID", "Requirement", "Priority"]):
        cell.text = value
    for cell, value in zip(table.rows[1].cells, ["BR-1", "Only adults may apply.", ""]):
        cell.text = value
    doc.add_paragraph("FR-2: The system must verify identity.")
    doc.add_heading("Audit", 2)
    doc.add_paragraph("NFR-1: The system must retain logs.")
    doc.save(path)
    sections = parse_document(path)
    first = sections[0]
    assert first.metadata["heading_path"] == ["Portal", "Registration"]
    assert first.text.index("FR-1") < first.text.index("BR-1") < first.text.index("FR-2")
    assert first.blocks[1].kind == "table" and first.blocks[1].metadata["row_end"] == 2
    assert "| Only adults may apply. |  |" in first.blocks[1].text
    assert all(s.page is None for s in sections)
    assert "BR-1" not in sections[-1].text


def make_excel(path):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Rules"
    sheet.append(["ID", "Requirement", "Priority"])
    sheet.append(["FR-11", "The system must export account statements.", "Must"])
    sheet.append(["BR-11", "Only loan officers may approve credit.", "Must"])
    sheet.append(["CON-11", "The API must use Python 3.11.", "Must"])
    formula = workbook.create_sheet("Calculations")
    formula.append(["Input", "Formula"])
    formula.append([2, "=A2*12"])
    workbook.save(path)
    workbook.close()


def test_excel_preserves_sheets_rows_columns_and_formula_text(coord, tmp_path):
    path = tmp_path / "requirements.xlsx"
    make_excel(path)
    sections = parse_document(path)
    assert {s.title for s in sections} == {"Rules", "Calculations"}
    rules = next(s for s in sections if s.title == "Rules")
    assert rules.blocks[1].metadata["cell_range"] == "A2:C2"
    assert "=A2*12" in sections[-1].text
    coord.ingest_file(path, "PRD")
    report = coord.extract_requirements(filters={"doc": path.name}, analyze=False)
    assert len(report.requirements) == 3
    assert {r.category for r in report.requirements} == {"functional", "business_rule", "constraint"}
    for requirement in report.requirements:
        source = requirement.sources[0]
        assert source.sheet == "Rules" and source.page is None and source.version == 1
        assert source.cell_range in {"A2:C2", "A3:C3", "A4:C4"}
        assert source.row_start in {2, 3, 4} and source.table_id
    run = coord.run(mode="document", filters={"doc": path.name}, max_stories=3)
    assert len(run.requirements) == 3 and run.requirement_coverage["requirements_with_stories"] == 3
    assert all(r.sources[0].cell_range for r in run.requirements)


def test_chunking_keeps_multiline_requirements_whole_and_never_drops_tails():
    text = "BR-1: The system must apply these rules.\n" + " ".join(f"condition{i}" for i in range(70))
    chunks = chunk_sections([Section("Business rules", text)], "rules.md", max_words=12, overlap=3)
    assert len(chunks) == 1 and chunks[0].text == text
    assert chunks[0].metadata["source_requirement_ids"] == ["BR-1"]
    assert len(chunks[0].text.split()) > 12
    prose = " ".join(f"background{i}" for i in range(23))
    tails = chunk_sections([Section("Context", prose)], "context.txt", max_words=10, overlap=2)
    positions = {p for c in tails for p in c.metadata["word_positions"]}
    assert positions == set(range(23))
    assert "background22" in tails[-1].text


def test_long_table_chunks_repeat_headers_and_keep_each_row(tmp_path):
    path = tmp_path / "table.md"
    rows = [f"| FR-{i} | The system must export category{i} statements. |" for i in range(12)]
    path.write_text("## Reports\n| ID | Requirement |\n| --- | --- |\n" + "\n".join(rows), encoding="utf-8")
    chunks = chunk_sections(parse_document(path), path.name, max_words=25, overlap=0)
    assert len(chunks) > 1
    assert all("| ID | Requirement |" in c.text for c in chunks)
    assert {ref for c in chunks for ref in c.metadata["source_requirement_ids"]} == {f"FR-{i}" for i in range(12)}
    assert all(any(s.get("table_id") for s in c.metadata["source_spans"]) for c in chunks)


def test_oversized_atomic_requirement_fails_without_replacing_document(coord, tmp_path):
    before = deepcopy(coord.store.chunks)
    old_bytes = (coord.store.dir / "index.npz").read_bytes()
    coord.s.context_token_budget = 100
    path = tmp_path / "large.md"
    path.write_text("FR-1: The system must " + "carefully " * 60, encoding="utf-8")
    with pytest.raises(ValueError, match="indivisible"):
        coord.ingest_file(path, name="sample_brd.md")
    assert coord.store.chunks == before
    assert (coord.store.dir / "index.npz").read_bytes() == old_bytes


def fake_scan(monkeypatch):
    class Page:
        images = [object()]
        def extract_text(self):
            return ""
    class PDF:
        pages = [Page()]
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
    monkeypatch.setattr("pdfplumber.open", lambda path: PDF())


def test_scanned_pdf_requires_explicit_ocr_and_preserves_old_index(coord, tmp_path, monkeypatch):
    fake_scan(monkeypatch)
    path = tmp_path / "scan.pdf"
    path.write_bytes(b"scan fixture")
    before = deepcopy(coord.store.chunks)
    with pytest.raises(ValueError, match="Enable OCR"):
        coord.ingest_file(path, name="sample_brd.md")
    assert coord.store.chunks == before


def test_optional_ocr_path_preserves_page_method_and_evidence(coord, tmp_path, monkeypatch):
    fake_scan(monkeypatch)
    monkeypatch.setattr("sdlc.ingestion.parsers._ocr_page", lambda path, index, settings: "## Scanned Rules\nFR-90: The system must retain audit logs.")
    path = tmp_path / "scan.pdf"
    path.write_bytes(b"scan fixture")
    coord.ingest_file(path, ocr=True)
    report = coord.extract_requirements(filters={"doc": path.name}, analyze=False)
    source = report.requirements[0].sources[0]
    assert source.ocr and source.parse_method == "ocr" and source.page == 1
    assert "FR-90" in source.evidence
    assert coord.s.ocr_enabled is False


def test_ocr_empty_result_is_an_explicit_failure(coord, tmp_path, monkeypatch):
    fake_scan(monkeypatch)
    monkeypatch.setattr("sdlc.ingestion.parsers._ocr_page", lambda *args: "")
    path = tmp_path / "scan.pdf"
    path.write_bytes(b"scan fixture")
    with pytest.raises(ValueError, match="no text"):
        coord.ingest_file(path, ocr=True)
    assert path.name not in coord.store.docs()


def make_table_pdf(path):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    commands = ["BT /F1 18 Tf 50 730 Td (1. Audit) Tj ET"]
    for y in [700, 680, 660]:
        commands.append(f"50 {y} m 550 {y} l S")
    for x in [50, 150, 550]:
        commands.append(f"{x} 660 m {x} 700 l S")
    for x, y, text in [(60, 686, "ID"), (160, 686, "Requirement"),
                        (60, 666, "FR-77"), (160, 666, "The system must retain audit records.")]:
        commands.append(f"BT /F1 12 Tf {x} {y} Td ({text}) Tj ET")
    stream = DecodedStreamObject()
    stream.set_data("\n".join(commands).encode("ascii"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    with path.open("wb") as file:
        writer.write(file)


def test_pdf_tables_have_page_bbox_and_row_citations(coord, tmp_path):
    path = tmp_path / "audit.pdf"
    make_table_pdf(path)
    sections = parse_document(path)
    assert any(b.kind == "table" for s in sections for b in s.blocks)
    coord.ingest_file(path)
    report = coord.extract_requirements(filters={"doc": path.name}, analyze=False)
    assert len(report.requirements) == 1
    source = report.requirements[0].sources[0]
    assert source.page == 1 and source.table_id and source.row_start == 2 and len(source.bbox) == 4
    assert "FR-77" in source.evidence


def test_versions_archive_sources_and_duplicate_hashes(coord, tmp_path):
    doc = "sample_brd.md"
    first_chunk = coord.store.chunks[0]
    first_hash = coord.store.docs()[doc]["content_hash"]
    coord.ingest_file("sample_docs/sample_brd.md")
    assert coord.store.docs()[doc]["version"] == 2
    assert coord.store.docs()[doc]["content_hash"] == first_hash
    assert coord.store.docs()[doc]["duplicate_of"]
    archived = coord.store.get_chunk(first_chunk.id)
    assert archived.text == first_chunk.text and archived.metadata["version"] == 1
    assert [v["version"] for v in coord.store.versions(doc)] == [1, 2]
    coord.ingest_file("sample_docs/sample_brd.md", name="identical.md")
    assert any(d["doc"] == doc for d in coord.store.docs()["identical.md"]["duplicate_of"])
    restored = VectorStore(coord.store.dir, coord.embedder)
    assert restored.get_chunk(first_chunk.id).text == first_chunk.text
    assert len(restored.history) == 1
    assert restored.indexing_status(doc) == {"vector": "ready", "bm25": "ready"}
    assert restored.rankings("FR-5", vector=False)[1]
    coord.store.delete_doc(doc)
    assert coord.store.versions(doc) == [] and coord.store.get_chunk(first_chunk.id) is None


def test_failed_version_publication_rolls_back_history_and_active_chunks(coord, monkeypatch):
    before = deepcopy(coord.store.chunks)
    before_history = deepcopy(coord.store.history)
    before_bytes = (coord.store.dir / "index.npz").read_bytes()
    def fail(*args):
        raise OSError("rename failure")
    monkeypatch.setattr("sdlc.rag.vectorstore.os.replace", fail)
    with pytest.raises(OSError):
        coord.ingest_file("sample_docs/sample_brd.md")
    assert coord.store.history == before_history and coord.store.chunks == before
    assert (coord.store.dir / "index.npz").read_bytes() == before_bytes


def test_model_compatibility_cannot_be_inferred_from_dimension_alone(coord):
    class DifferentModel(FixtureEmbedder):
        @property
        def signature(self):
            return super().signature | {"model": "different-model-same-dimension"}
    with pytest.raises(ValueError, match="mismatch"):
        VectorStore(coord.store.dir, DifferentModel())


def test_explicit_reindex_preserves_sources_and_rebuilds_memory(coord):
    coord.long.remember("Use Given When Then criteria")
    ids = {c.id for c in coord.store.chunks}
    settings = Settings(data_dir=coord.s.data_dir, llm_provider="mock", sbert_model="test-dim-128")
    with pytest.raises(ValueError, match="mismatch"):
        Coordinator(settings)
    rebuilt = Coordinator(settings, rebuild_embeddings=True)
    assert {c.id for c in rebuilt.store.chunks} == ids
    assert rebuilt.store.matrix.shape[1] == len(rebuilt.long.notes[0]["vec"]) == 128
    assert rebuilt.long.notes[0]["text"] == "Use Given When Then criteria"
    assert Coordinator(settings).store.chunks == rebuilt.store.chunks


def test_unknown_legacy_embedding_vectors_fail_closed(coord, tmp_path):
    directory = tmp_path / "unknown"
    directory.mkdir()
    import json
    (directory / "chunks.json").write_text(json.dumps([c.__dict__ for c in coord.store.chunks]), encoding="utf-8")
    np.save(directory / "vectors.npy", np.zeros_like(coord.store.matrix))
    with pytest.raises(ValueError, match="mismatch"):
        VectorStore(directory, coord.embedder)


def test_archived_api_sources_keep_their_original_version(client, coord):
    run = coord.run("login", max_stories=1)
    old = run.stories[0].sources[0]
    coord.ingest_file("sample_docs/sample_brd.md")
    assert client.get(f"/sources/{old}").json()["metadata"]["version"] == 1
    assert len(client.get("/documents/sample_brd.md/versions").json()) == 2
    assert client.get(f"/runs/{run.run_id}").json()["requirements"][0]["sources"][0]["version"] == 1
    assert client.get("/sources/unknown").status_code == 404


def test_excel_cell_limit_is_an_error_not_a_partial_import(coord, tmp_path):
    path = tmp_path / "bounded.xlsx"
    make_excel(path)
    coord.s.max_excel_cells = 3
    with pytest.raises(ValueError, match="no rows were silently truncated"):
        coord.ingest_file(path)
    assert path.name not in coord.store.docs()


def test_reverted_content_is_detected_against_archived_versions(coord, tmp_path):
    original_hash = coord.store.docs()["sample_brd.md"]["content_hash"]
    path = tmp_path / "changed.md"
    path.write_text("FR-1: The system must export new records.", encoding="utf-8")
    coord.ingest_file(path, name="sample_brd.md")
    coord.ingest_file("sample_docs/sample_brd.md")
    info = coord.store.docs()["sample_brd.md"]
    assert info["version"] == 3 and info["content_hash"] == original_hash
    assert any(d["version"] == 1 for d in info["duplicate_of"])


def test_token_budget_splits_a_pack_without_rejecting_individually_valid_requirements():
    text = "FR-1: The system must validate alpha records.\nFR-2: The system must validate beta records."
    chunks = chunk_sections([Section("Rules", text)], "rules.md", max_words=160, overlap=0,
                            token_counter=TokenCounter(), token_budget=60, char_budget=1000)
    assert len(chunks) == 2
    assert all(TokenCounter().count(chunk.text) <= 60 for chunk in chunks)
    assert {ref for chunk in chunks for ref in chunk.metadata["source_requirement_ids"]} == {"FR-1", "FR-2"}


def test_input_change_during_parse_does_not_publish_a_false_content_hash(coord, tmp_path, monkeypatch):
    from sdlc.ingestion.parsers import parse_document as original
    path = tmp_path / "changing.md"
    path.write_text("FR-1: The system must export original records.", encoding="utf-8")
    def changed(source, settings):
        result = original(source, settings)
        source.write_text("FR-1: The system must export changed records.", encoding="utf-8")
        return result
    monkeypatch.setattr("sdlc.ingestion.parsers.parse_document", changed)
    with pytest.raises(ValueError, match="changed while parsing"):
        coord.ingest_file(path)
    assert path.name not in coord.store.docs()


def test_excel_api_upload_retains_cell_locations_and_content_hash(client, tmp_path):
    path = tmp_path / "upload.xlsx"
    make_excel(path)
    with path.open("rb") as file:
        response = client.post("/documents", files={"file": (path.name, file)}, data={"doc_type": "PRD", "ocr": "false"})
    assert response.status_code == 200 and response.json()["details"]["content_hash"]
    report = client.post("/requirements/extract", json={"doc": path.name, "analyze": False}).json()
    assert all(source["cell_range"] for req in report["requirements"] for source in req["sources"])


def test_requirement_before_a_markdown_separator_is_not_misclassified_as_heading(tmp_path):
    path = tmp_path / "separators.md"
    path.write_text("## Rules\nFR-1: The system must export statements.\n---\n"
                    "1. Applicants must be at least 18\n", encoding="utf-8")
    sections = parse_document(path)
    assert any("FR-1: The system must export statements." in section.text for section in sections)
    assert any("Applicants must be at least 18" in section.text for section in sections)
    assert not any(section.title.startswith("FR-1") for section in sections)


def test_docx_header_and_footer_requirements_remain_explicit_source_parts(coord, tmp_path):
    path = tmp_path / "parts.docx"
    document = Document()
    document.add_heading("Body", 1)
    document.add_paragraph("FR-1: The system must export customer records.")
    document.sections[0].header.paragraphs[0].text = "BR-90: Only administrators may authorize access."
    document.sections[0].footer.paragraphs[0].text = "CON-90: The system must retain records for seven years."
    document.save(path)
    coord.ingest_file(path)
    report = coord.extract_requirements(filters={"doc": path.name}, analyze=False)
    assert len(report.requirements) == 3
    parts = {r.sources[0].source_part for r in report.requirements}
    assert parts == {None, "header", "footer"}
    assert all(r.sources[0].page is None for r in report.requirements)
