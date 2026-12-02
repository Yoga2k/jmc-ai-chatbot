"""Multimodal document loader & smart chunker with Gemini Vision OCR fallback for scanned JMC circulars."""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pypdf import PdfReader

import config

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt", ".docx", ".csv", ".png", ".jpg", ".jpeg", ".webp"}


@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    source: str
    page: int | None = None
    category: str = "general"
    extraction_method: str = "text"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "source": self.source,
            "page": self.page,
            "category": self.category,
            "extraction_method": self.extraction_method,
            "extra": self.extra,
        }


def compute_file_hash(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _gemini_vision_ocr(
    image_bytes: bytes,
    mime_type: str,
    api_key: str,
    hint: str = "",
) -> str:
    """Use Gemini Vision (with automatic model fallback) to extract clean Markdown & tables from scanned circulars."""
    if not api_key:
        return ""

    from google import genai
    from google.genai import types

    opts = types.HttpOptions(
        timeout=config.API_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(attempts=2),
    )
    client = genai.Client(api_key=api_key, http_options=opts)
    prompt = (
        "You are an expert OCR system for college circulars, fee tables, exam timetables, and notices "
        "from Jamal Mohamed College, Tiruchirappalli.\n"
        "Extract ALL text accurately into clean Markdown. Preserve tables as Markdown tables, "
        "preserve dates, fee amounts, course codes, shift timings, and Tamil/English text verbatim. "
        "Do NOT add commentary—return only the extracted content."
    )
    if hint:
        prompt += f"\nDocument hint: {hint}"

    candidates = [config.GEMINI_CHAT_MODEL] + [
        m for m in config.CHAT_FALLBACK_MODELS if m != config.GEMINI_CHAT_MODEL
    ]
    last_exc: Exception | None = None
    for model_name in candidates:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    prompt,
                ],
            )
            return (response.text or "").strip()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            err = f"{type(exc).__name__}: {exc}"
            if any(tok in err for tok in ("404", "NOT_FOUND", "503", "UNAVAILABLE", "504", "DEADLINE_EXCEEDED", "429", "RemoteProtocolError", "Timeout")):
                continue
            raise
    if last_exc:
        raise last_exc
    return ""


def _format_pdfplumber_tables(tables: list[Any], carry_col0: bool = False) -> str:
    """Format pdfplumber extracted tables cleanly into Markdown (optionally carrying merged col-0 headers)."""
    md_tables: list[str] = []
    for table in tables or []:
        cleaned_rows = [
            [(" ".join((cell or "").split())) for cell in row]
            for row in table
            if row and any((cell or "").strip() for cell in row)
        ]
        if len(cleaned_rows) < 2:
            continue
        ncols = max(len(r) for r in cleaned_rows)
        norm_rows = [r + [""] * (ncols - len(r)) for r in cleaned_rows]
        if carry_col0:
            last_col0 = ""
            for r in norm_rows[1:]:
                if r[0]:
                    last_col0 = r[0]
                elif last_col0:
                    r[0] = last_col0
        lines = [
            "| " + " | ".join(norm_rows[0]) + " |",
            "| " + " | ".join(["---"] * ncols) + " |",
        ]
        for r in norm_rows[1:]:
            lines.append("| " + " | ".join(r) + " |")
        md_tables.append("\n".join(lines))
    return "\n\n".join(md_tables)


def _extract_pdf_pages(
    file_path: Path,
    api_key: str = "",
    enable_vision_ocr: bool = True,
    force_tables: bool = False,
) -> list[tuple[int, str, str]]:
    """Return list of (page_number, text, method). Uses fast PyMuPDF + pdfplumber tables + Gemini Vision OCR fallback."""
    import pymupdf

    results: list[tuple[int, str, str]] = []
    file_size = file_path.stat().st_size
    fitz_doc = pymupdf.open(str(file_path))
    plumber_doc = None

    try:
        total_pages = len(fitz_doc)
        # Fast C++ PyMuPDF text extraction for all pages (15x faster than pure-Python pypdf on large college archives)
        raw_texts = [(page.get_text("text") or "").strip() for page in fitz_doc]

        # Run pdfplumber table extraction on compact fee/prospectus/timetable/schedule PDFs (or any compact uploaded PDF)
        low_path = file_path.as_posix().lower()
        low_name = file_path.name.lower()
        first_head = (raw_texts[0][:400].lower() if raw_texts else "")
        is_timetable_pdf = (
            any(k in low_path for k in ("timetable", "time_table", "time-table"))
            or low_name.startswith("gt-")
            or ("time table" in first_head and "day" in first_head and "hour" in first_head)
        )
        use_pdfplumber = (
            total_pages <= 25
            and file_size <= 5 * 1024 * 1024
            and (
                force_tables
                or is_timetable_pdf
                or any(k in low_path for k in ("fee", "prospectus", "schedule", "program"))
            )
        )
        if use_pdfplumber:
            try:
                import pdfplumber

                plumber_doc = pdfplumber.open(str(file_path))
            except Exception:  # noqa: BLE001
                plumber_doc = None

        sparse_pages = sum(1 for t in raw_texts if len(t) < config.MIN_PDF_TEXT_CHARS_PER_PAGE)
        # Only run Vision OCR on short scanned circulars/notices (<= 5 pages & <= 4 MB), never on huge photo galleries
        is_scanned_pdf = (
            total_pages <= 5
            and file_size <= 4 * 1024 * 1024
            and total_pages > 0
            and (sparse_pages / total_pages) >= 0.5
        )

        for idx, text in enumerate(raw_texts, start=1):
            method = "pymupdf"

            if plumber_doc is not None and len(text) >= config.MIN_PDF_TEXT_CHARS_PER_PAGE and (idx - 1) < len(plumber_doc.pages):
                try:
                    table_md = _format_pdfplumber_tables(
                        plumber_doc.pages[idx - 1].extract_tables(),
                        carry_col0=is_timetable_pdf,
                    )
                    if table_md:
                        if is_timetable_pdf:
                            # Keep clean department/college heading lines above the structured Markdown timetable
                            header_lines: list[str] = []
                            for ln in text.splitlines():
                                s = ln.strip()
                                if not s:
                                    continue
                                if re.match(r"^day(\s+order)?\b", s, flags=re.IGNORECASE):
                                    break
                                header_lines.append(s)
                                if len(header_lines) >= 8:
                                    break
                            prefix = "\n".join(header_lines).strip()
                            text = f"{prefix}\n\n{table_md}".strip() if prefix else table_md
                            method = "timetable_table"
                        else:
                            text = f"{text}\n\n### Extracted Table(s)\n{table_md}"
                            method = "pymupdf+pdfplumber"
                except Exception:  # noqa: BLE001
                    pass

            if len(text) < config.MIN_PDF_TEXT_CHARS_PER_PAGE and enable_vision_ocr and is_scanned_pdf and api_key:
                try:
                    pix = fitz_doc[idx - 1].get_pixmap(dpi=180)
                    img_bytes = pix.tobytes("png")
                    ocr_text = _gemini_vision_ocr(
                        img_bytes,
                        mime_type="image/png",
                        api_key=api_key,
                        hint=f"{file_path.name} page {idx}",
                    )
                    if ocr_text:
                        text = ocr_text
                        method = "gemini_vision_ocr"
                except Exception as exc:  # noqa: BLE001
                    if not text:
                        text = f"[Scanned PDF page {idx} — Vision OCR unavailable: {exc}]"

            if text:
                results.append((idx, text, method))
    finally:
        fitz_doc.close()
        if plumber_doc is not None:
            plumber_doc.close()

    return results


def _extract_image(file_path: Path, api_key: str = "") -> list[tuple[int | None, str, str]]:
    """Run Gemini Vision OCR on a notice board photo or circular screenshot."""
    if not api_key:
        return [
            (
                None,
                f"[Image circular '{file_path.name}' requires GEMINI_API_KEY for Gemini Vision OCR extraction.]",
                "ocr_pending",
            )
        ]

    suffix = file_path.suffix.lower()
    mime_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }
    mime_type = mime_map.get(suffix, "image/png")
    ocr_text = _gemini_vision_ocr(
        file_path.read_bytes(),
        mime_type=mime_type,
        api_key=api_key,
        hint=file_path.name,
    )
    return [(1, ocr_text, "gemini_vision_ocr")] if ocr_text else []


def _extract_docx(file_path: Path) -> list[tuple[int | None, str, str]]:
    from docx import Document

    doc = Document(str(file_path))
    parts: list[str] = []

    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())

    for table in doc.tables:
        rows_md: list[str] = []
        for r_idx, row in enumerate(table.rows):
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            rows_md.append("| " + " | ".join(cells) + " |")
            if r_idx == 0:
                rows_md.append("| " + " | ".join(["---"] * len(cells)) + " |")
        if rows_md:
            parts.append("\n".join(rows_md))

    combined = "\n\n".join(parts).strip()
    return [(None, combined, "docx")] if combined else []


def _extract_csv(file_path: Path) -> list[tuple[int | None, str, str]]:
    lines: list[str] = [f"# Table from {file_path.name}"]
    with file_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            kv = [f"{k.strip()}: {(v or '').strip()}" for k, v in row.items() if k and (v or "").strip()]
            if kv:
                lines.append(f"- Row {idx}: " + " | ".join(kv))
    text = "\n".join(lines).strip()
    return [(None, text, "csv")] if len(lines) > 1 else []


def smart_chunk_text(
    text: str,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[str]:
    """Split text cleanly along markdown sections, paragraphs, or sentences with overlap."""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    # Split into logical blocks (blank lines or headings)
    blocks = [b.strip() for b in re.split(r"\n{2,}", cleaned) if b.strip()]
    chunks: list[str] = []
    current = ""

    for block in blocks:
        if len(block) > chunk_size:
            # Preserve a short preceding header/title block (<=320 chars) onto every split piece instead of emitting an orphan stub
            prefix = ""
            if current and len(current) <= 320:
                prefix = current.strip() + "\n\n"
                current = ""
            elif current:
                chunks.append(current.strip())
                current = ""
            start = 0
            eff_size = max(chunk_size - len(prefix), 400)
            step = max(eff_size - chunk_overlap, 150)
            while start < len(block):
                piece = (prefix + block[start : start + eff_size]).strip()
                if piece:
                    chunks.append(piece)
                start += step
            continue

        candidate = f"{current}\n\n{block}".strip() if current else block
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            # Keep overlap tail from previous chunk
            tail = current[-chunk_overlap:].strip() if chunk_overlap > 0 and current else ""
            current = f"{tail}\n\n{block}".strip() if tail and len(tail) + len(block) + 2 <= chunk_size else block

    if current.strip():
        chunks.append(current.strip())

    return chunks


def load_file_chunks(
    file_path: Path,
    base_dir: Path | None = None,
    api_key: str = "",
    enable_vision_ocr: bool = True,
    force_tables: bool = False,
) -> list[DocumentChunk]:
    """Extract and chunk a single supported file into DocumentChunk objects."""
    base = base_dir or config.DATA_DIR
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        return []

    try:
        rel_source = file_path.relative_to(base).as_posix()
    except ValueError:
        rel_source = file_path.name

    category = rel_source.split("/")[0] if "/" in rel_source else "general"

    if suffix == ".pdf":
        sections = _extract_pdf_pages(
            file_path,
            api_key=api_key,
            enable_vision_ocr=enable_vision_ocr,
            force_tables=force_tables,
        )
    elif suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        sections = _extract_image(file_path, api_key=api_key)
    elif suffix == ".docx":
        sections = _extract_docx(file_path)
    elif suffix == ".csv":
        sections = _extract_csv(file_path)
    else:
        raw = file_path.read_text(encoding="utf-8", errors="ignore").strip()
        sections = [(None, raw, "text")] if raw else []

    chunks: list[DocumentChunk] = []
    chunk_counter = 0
    for page_num, text, method in sections:
        c_size = 2800 if method == "timetable_table" else config.CHUNK_SIZE
        for piece in smart_chunk_text(text, chunk_size=c_size):
            chunk_counter += 1
            cid = hashlib.md5(f"{rel_source}:{page_num}:{chunk_counter}:{piece[:80]}".encode("utf-8")).hexdigest()[:16]
            chunks.append(
                DocumentChunk(
                    chunk_id=cid,
                    text=piece,
                    source=rel_source,
                    page=page_num,
                    category=category,
                    extraction_method=method,
                )
            )
    return chunks


def discover_data_files(data_dir: Path | None = None) -> list[Path]:
    """Return all supported knowledge files inside data/ (excluding data/README.md)."""
    root = data_dir or config.DATA_DIR
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.name.lower() == "readme.md" and path.parent == root:
            continue
        if path.name.lower() in ("academic_calendar.csv", "syllabus_subjects.csv") and path.parent.name.lower() == "structured":
            continue
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(path)
    return files
