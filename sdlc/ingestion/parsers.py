"""Structured local parsers. OCR is explicit; unsupported raster pages never disappear silently."""
import re
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

HEADING_RE = re.compile(r"^(#{1,6}\s+.+|\d+(?:\.\d+)*\.?\s+[A-Z][^.!?]{2,100})$")
REQUIREMENT_RE = re.compile(r"\b(?:FR|NFR|BR|CON|REQ|C)-[A-Za-z0-9][\w.-]*", re.I)


@dataclass
class Block:
    kind: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Section:
    title: str
    text: str
    page: int | None = None
    metadata: dict = field(default_factory=dict)
    blocks: list[Block] = field(default_factory=list)


def _blocks(lines, first_line=1):
    out, buffer, kind, start = [], [], "paragraph", first_line
    fenced = False
    def flush(end):
        nonlocal buffer
        if buffer:
            out.append(Block(kind, "\n".join(buffer), {"line_start": start, "line_end": end}))
            buffer = []
    for i, line in enumerate(lines, first_line):
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            if not fenced:
                flush(i - 1)
                start, kind, fenced = i, "code", True
                buffer.append(line)
            else:
                buffer.append(line)
                flush(i)
                fenced = False
            continue
        if fenced:
            buffer.append(line)
            continue
        if not stripped:
            flush(i - 1)
            continue
        new_kind = "table" if stripped.count("|") >= 2 else "paragraph"
        is_requirement = REQUIREMENT_RE.match(stripped.lstrip("-* ")) or re.match(r"^(?:[-*]\s+)?(?:Only|The .+ (?:must|shall|should))\b", stripped)
        if is_requirement and new_kind != "table":
            new_kind = "requirement"
        if buffer and kind == "requirement" and new_kind == "paragraph" and not is_requirement:
            new_kind = "requirement"
        if buffer and (new_kind != kind or (is_requirement and new_kind == "requirement")):
            flush(i - 1)
        if not buffer:
            kind, start = new_kind, i
        buffer.append(line)
    flush(first_line + len(lines) - 1)
    for i, block in enumerate(out):
        if block.kind == "table":
            block.metadata["table_id"] = f"table-{i}"
    return out


def _section(title, lines, page=None, metadata=None, first_line=1):
    text = "\n".join(lines).strip()
    return Section(title, text, page, metadata or {}, _blocks(lines, first_line))


def _split_by_headings(text, page=None, default_title="Introduction", metadata=None):
    lines = text.splitlines()
    sections, title, buffer, path, first_line = [], default_title, [], [], 1
    fenced = False
    i = 0
    while i < len(lines):
        line, heading, level = lines[i], None, 1
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            fenced = not fenced
        normative = REQUIREMENT_RE.search(stripped) or re.search(r"\b(must|shall|should|may)\b", stripped, re.I)
        if not fenced and HEADING_RE.match(stripped) and (stripped.startswith("#") or not normative):
            heading = stripped.lstrip("# ").strip()
            level = len(stripped) - len(stripped.lstrip("#")) if stripped.startswith("#") else stripped.split()[0].count(".") + 1
        elif not fenced and stripped and not normative and i + 1 < len(lines) and re.fullmatch(r"\s*(?:={3,}|-{3,})\s*", lines[i + 1]):
            heading, level = stripped, 1 if "=" in lines[i + 1] else 2
        if heading:
            if "\n".join(buffer).strip():
                sections.append(_section(title, buffer, page, (metadata or {}) | {"heading_path": path.copy()}, first_line))
            path = path[:max(0, level - 1)] + [heading]
            title, buffer = heading, []
            if i + 1 < len(lines) and re.fullmatch(r"\s*(?:={3,}|-{3,})\s*", lines[i + 1]):
                i += 1
            first_line = i + 2
        else:
            buffer.append(line)
        i += 1
    if "\n".join(buffer).strip():
        sections.append(_section(title, buffer, page, (metadata or {}) | {"heading_path": path.copy()}, first_line))
    return sections


def parse_text(path: Path):
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text, encoding = data.decode("utf-16"), "utf-16"
    else:
        try:
            text, encoding = data.decode("utf-8-sig"), "utf-8"
        except UnicodeDecodeError:
            text, encoding = data.decode("cp1252"), "cp1252"
    return _split_by_headings(text, metadata={"format": path.suffix.lower()[1:], "encoding": encoding,
                                               "parse_method": "text", "parser_version": "structured-v1"})


def _table_text(rows):
    return "\n".join("| " + " | ".join("" if cell is None else str(cell).replace("\n", " ") for cell in row) + " |"
                     for row in rows)


def parse_docx(path: Path):
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    document = docx.Document(str(path))
    sections, blocks, path_parts, title = [], [], [], "Introduction"
    def flush():
        nonlocal blocks
        if blocks:
            sections.append(Section(title, "\n".join(b.text for b in blocks), None,
                                    {"format": "docx", "heading_path": path_parts.copy(), "parse_method": "docx",
                                     "parser_version": "structured-v1"}, blocks))
            blocks = []
    table_index = 0
    for position, element in enumerate(document.element.body.iterchildren()):
        if element.tag.endswith("}p"):
            paragraph = Paragraph(element, document)
            text = paragraph.text.strip()
            if not text:
                continue
            style = paragraph.style.name if paragraph.style is not None else ""
            if style.lower().startswith("heading"):
                flush()
                match = re.search(r"(\d+)", style)
                level = int(match.group()) if match else 1
                path_parts = path_parts[:level - 1] + [text]
                title = text
            else:
                kind = "requirement" if REQUIREMENT_RE.match(text) else "paragraph"
                blocks.append(Block(kind, text, {"paragraph_index": position}))
        elif element.tag.endswith("}tbl"):
            table = Table(element, document)
            rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
            if rows:
                table_index += 1
                blocks.append(Block("table", _table_text(rows), {"table_id": f"table-{table_index}",
                                                              "row_start": 1, "row_end": len(rows)}))
    flush()
    # Headers/footers are separate source parts; indexing them must not relocate body tables.
    seen_parts = set()
    for section_number, word_section in enumerate(document.sections, 1):
        for label in ("header", "first_page_header", "even_page_header", "footer", "first_page_footer", "even_page_footer"):
            part = getattr(word_section, label)
            part_name = str(part.part.partname)
            if part_name in seen_parts:
                continue
            seen_parts.add(part_name)
            source_blocks = []
            for position, element in enumerate(part._element.iterchildren()):
                if element.tag.endswith("}p"):
                    text = Paragraph(element, part).text.strip()
                    if text:
                        source_blocks.append(Block("requirement" if REQUIREMENT_RE.match(text) else "paragraph", text,
                                                   {"paragraph_index": position, "source_part": label}))
                elif element.tag.endswith("}tbl"):
                    rows = [[cell.text.strip() for cell in row.cells] for row in Table(element, part).rows]
                    if rows:
                        source_blocks.append(Block("table", _table_text(rows),
                            {"table_id": f"{label}-table-{position}", "source_part": label}))
            if source_blocks:
                source_title = f"{label} (section {section_number})"
                sections.append(Section(source_title, "\n".join(b.text for b in source_blocks), None,
                    {"format": "docx", "heading_path": [source_title], "source_part": label,
                     "parse_method": "docx", "parser_version": "structured-v1"}, source_blocks))
    return sections


def _ocr_page(path, index, settings):
    try:
        import pypdfium2
        import pytesseract
    except ImportError as error:
        raise ValueError("OCR requires pytesseract, pypdfium2 and the Tesseract executable") from error
    try:
        with pypdfium2.PdfDocument(str(path)) as pdf:
            page = pdf[index]
            bitmap = page.render(scale=settings.ocr_dpi / 72)
            try:
                image = bitmap.to_pil()
                try:
                    return pytesseract.image_to_string(image, lang=settings.ocr_language)
                finally:
                    image.close()
            finally:
                bitmap.close()
                page.close()
    except Exception as error:
        raise ValueError(f"OCR failed on page {index + 1}: {error}") from error


def parse_pdf(path: Path, settings=None):
    import pdfplumber
    from ..config import Settings
    settings = settings or Settings()
    sections, title, headings = [], "Introduction", []
    with pdfplumber.open(path) as pdf:
        for page_number, page in enumerate(pdf.pages, 1):
            text = page.extract_text() or ""
            raster = bool(page.images) and len(text.strip()) < 40
            if raster:
                if not settings.ocr_enabled:
                    raise ValueError(f"PDF page {page_number} contains raster content without usable text. Enable OCR explicitly.")
                text = _ocr_page(path, page_number - 1, settings)
                if not text.strip():
                    raise ValueError(f"OCR produced no text on page {page_number}; document was not partially ingested")
                parsed = _split_by_headings(text, page_number, title,
                    {"format": "pdf", "parse_method": "ocr", "ocr": True, "ocr_language": settings.ocr_language,
                     "parser_version": "structured-v1"})
                sections.extend(parsed)
                if parsed:
                    title = parsed[-1].title
                continue
            if not text.strip():
                sections.append(Section(title, "", page_number, {"blank_page": True, "parse_method": "pdf"}))
                continue
            tables = page.find_tables()
            events = []
            for table_index, table in enumerate(tables, 1):
                rows = table.extract()
                if rows:
                    events.append((table.bbox[1], "table", _table_text(rows),
                                   {"bbox": list(table.bbox), "table_id": f"p{page_number}-table-{table_index}",
                                    "row_start": 1, "row_end": len(rows)}))
            sizes = [float(c.get("size", 0)) for c in page.chars]
            typical = median(sizes) if sizes else 12
            for line in page.extract_text_lines(return_chars=True):
                if any(line["x0"] >= t.bbox[0] - 1 and line["x1"] <= t.bbox[2] + 1
                       and line["top"] >= t.bbox[1] - 1 and line["bottom"] <= t.bbox[3] + 1 for t in tables):
                    continue
                content = line["text"]
                size = max((float(c.get("size", typical)) for c in line.get("chars", [])), default=typical)
                heading = not REQUIREMENT_RE.match(content) and not re.search(r"\b(must|shall|should|may)\b", content, re.I) and (HEADING_RE.match(content) or (size > typical * 1.2 and len(content) < 120))
                events.append((line["top"], "heading" if heading else "text", content,
                               {"bbox": [line["x0"], line["top"], line["x1"], line["bottom"]]}))
            blocks = []
            def flush():
                nonlocal blocks
                if blocks:
                    sections.append(Section(title, "\n".join(b.text for b in blocks), page_number,
                        {"format": "pdf", "heading_path": headings.copy(), "parse_method": "pdfplumber",
                         "parser_version": "structured-v1"}, blocks))
                    blocks = []
            for _, kind, content, meta in sorted(events, key=lambda e: e[0]):
                if kind == "heading":
                    flush()
                    title = content.lstrip("# ")
                    headings = [title]
                else:
                    block_kind = "table" if kind == "table" else ("requirement" if REQUIREMENT_RE.match(content) else "paragraph")
                    # Keep PDF visual lines together when they continue an identified requirement.
                    if block_kind == "paragraph" and blocks and blocks[-1].kind == "requirement" and not blocks[-1].text.rstrip().endswith((".", "!", "?")):
                        blocks[-1].text += "\n" + content
                        previous = blocks[-1].metadata["bbox"]
                        current = meta["bbox"]
                        blocks[-1].metadata["bbox"] = [min(previous[0], current[0]), min(previous[1], current[1]),
                                                         max(previous[2], current[2]), max(previous[3], current[3])]
                    else:
                        blocks.append(Block(block_kind, content, meta))
            flush()
    return sections


def parse_excel(path: Path, settings=None):
    from openpyxl import load_workbook
    from openpyxl.utils import get_column_letter
    from ..config import Settings
    settings = settings or Settings()
    workbook = load_workbook(path, data_only=False, read_only=False, keep_links=False)
    sections = []
    try:
        cells = sum(sheet.max_row * sheet.max_column for sheet in workbook.worksheets)
        if cells > settings.max_excel_cells:
            raise ValueError(f"Workbook exceeds MAX_EXCEL_CELLS={settings.max_excel_cells}; no rows were silently truncated")
        for sheet in workbook.worksheets:
            rows = [(i, list(row)) for i, row in enumerate(sheet.iter_rows(values_only=True), 1)
                    if any(value is not None for value in row)]
            if not rows:
                continue
            first_row = rows[0][0]
            lines = [_table_text([values]) for _, values in rows]
            blocks = []
            header = lines[0]
            for (row_number, values), line in zip(rows, lines):
                blocks.append(Block("table_row", line, {"sheet": sheet.title, "table_id": f"sheet-{sheet.title}",
                    "row_start": row_number, "row_end": row_number,
                    "cell_range": f"A{row_number}:{get_column_letter(len(values))}{row_number}",
                    "table_header": header, "is_header": row_number == first_row,
                    "formulas": [str(v) for v in values if isinstance(v, str) and v.startswith("=")]}))
            sections.append(Section(sheet.title, "\n".join(lines), None,
                {"format": path.suffix[1:], "sheet": sheet.title, "heading_path": [sheet.title],
                 "parse_method": "openpyxl", "parser_version": "structured-v1"}, blocks))
    finally:
        workbook.close()
    return sections


PARSERS = {".pdf": parse_pdf, ".docx": parse_docx, ".md": parse_text, ".txt": parse_text,
           ".xlsx": parse_excel, ".xlsm": parse_excel}


def parse_document(path, settings=None):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in PARSERS:
        raise ValueError(f"Unsupported file type {path.suffix}. Supported: {', '.join(PARSERS)}")
    if suffix == ".pdf":
        return parse_pdf(path, settings)
    if suffix in {".xlsx", ".xlsm"}:
        return parse_excel(path, settings)
    return PARSERS[suffix](path)
