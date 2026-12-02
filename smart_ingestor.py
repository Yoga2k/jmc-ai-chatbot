"""Smart Multimodal Document Analyzer, Auto-Classifier & Auto-Router for JMC AI Assistant.

When an Admin uploads ANY PDF, Image, DOCX, TXT, MD, or CSV via the web console:
1. Reads content cleanly (PyMuPDF + pdfplumber tables + Gemini Vision OCR for images/scanned PDFs).
2. Uses Gemini (`gemini-3.5-flash-lite`, JSON mode) to analyze WHAT type of college data it is:
   - Known types: fees, syllabus, timetable, calendar, scholarships, contacts, programmes, bus_routes,
     library, exam_notice, hostel, placement, circular
   - Or ANY brand-new custom topic (auto-creates `data/smart_uploads/<topic_slug>/`)
3. Routes & saves the file into the right folder, safely upserts extracted structured rows into
   SQLite (for fees, scholarships, contacts, syllabus, calendar, bus_routes, programmes), enriches
   every chunk with clean searchable metadata headers, appends live to FAISS + BM25, and logs to
   `uploaded_documents` for Admin tracking!
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from google.genai import types

import config
import document_loader
import structured_db
from agent_rag import _is_fallback_error, _make_client, _model_candidates
from document_loader import DocumentChunk
from vector_store import HybridVectorStore

KNOWN_DOC_TYPES: dict[str, tuple[str, str]] = {
    "fees": ("Fees Structure", "admissions/uploaded_fees"),
    "syllabus": ("Department Syllabus", "departments/uploaded_syllabus"),
    "timetable": ("Class Timetable", "academics/timetables"),
    "calendar": ("Academic Calendar / Dates", "academics/calendar"),
    "scholarships": ("Scholarships & Aid", "admissions/uploaded_scholarships"),
    "contacts": ("Contacts & Intercom Directory", "contacts"),
    "programmes": ("Courses & Programmes", "admissions/uploaded_programmes"),
    "bus_routes": ("College Bus Routes", "campus/bus_routes"),
    "library": ("Library & E-Resources", "academics/library"),
    "exam_notice": ("Exam Circular / Dates", "academics/exams"),
    "hostel": ("Hostel Information", "campus/hostel"),
    "placement": ("Placement & Careers", "campus/placements"),
    "circular": ("Official Circular / Notice", "notices"),
}


def _slugify(text: str, max_len: int = 36) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return slug[:max_len] or "general_notice"


def _heuristic_classify(filename: str, sample_text: str, user_hint: str = "") -> dict[str, Any]:
    """Fast local fallback classifier when Gemini API is unavailable."""
    blob = f"{filename}\n{user_hint}\n{sample_text[:2000]}".lower()
    if any(k in blob for k in ("time table", "timetable", "i hour", "ii hour", "day order")) and "hour" in blob:
        dtype = "timetable"
    elif any(k in blob for k in ("fee structure", "tuition fee", "annual fee", "fees:", "₹")) and "fee" in blob:
        dtype = "fees"
    elif any(k in blob for k in ("syllabus", "course code", "credits", "unit i", "unit - i")):
        dtype = "syllabus"
    elif any(k in blob for k in ("scholarship", "post-matric", "pudhumai", "income limit")):
        dtype = "scholarships"
    elif any(k in blob for k in ("intercom", "contact number", "email:", "phone:")):
        dtype = "contacts"
    elif any(k in blob for k in ("bus route", "boarding point", "departure time")):
        dtype = "bus_routes"
    elif any(k in blob for k in ("academic calendar", "working day", "holiday list")):
        dtype = "calendar"
    elif any(k in blob for k in ("library", "e-library", "n-list", "inflibnet", "periodicals")):
        dtype = "library"
    elif any(k in blob for k in ("hostel", "mess", "warden")):
        dtype = "hostel"
    elif any(k in blob for k in ("placement", "recruiter", "campus drive")):
        dtype = "placement"
    elif any(k in blob for k in ("cia", "semester exam", "hall ticket", "arrear")):
        dtype = "exam_notice"
    elif any(k in blob for k in ("circular", "notice", "memo", "scheme")):
        dtype = "circular"
    else:
        dtype = "custom"

    stem_title = re.sub(r"[_-]+", " ", Path(filename).stem).strip().title() or "Uploaded Document"
    label = KNOWN_DOC_TYPES[dtype][0] if dtype in KNOWN_DOC_TYPES else f"New Topic: {stem_title[:32]}"
    return {
        "doc_type": dtype,
        "type_label": label,
        "custom_slug": _slugify(stem_title),
        "title": stem_title,
        "department": "General / College-Wide",
        "summary": (sample_text.strip().replace("\n", " ")[:180] or f"Uploaded file {filename}"),
        "keywords": [w for w in re.findall(r"[A-Za-z0-9]{3,}", stem_title)][:8],
        "structured_rows": [],
        "analysis_engine": "local_heuristic",
    }


def analyze_document_with_ai(
    filename: str,
    sample_text: str,
    api_key: str = "",
    user_hint: str = "",
) -> dict[str, Any]:
    """Use Gemini structured JSON to classify any uploaded file & extract structured rows if applicable."""
    key = config.get_api_key(api_key)
    if not key or not sample_text.strip():
        return _heuristic_classify(filename, sample_text, user_hint=user_hint)

    hint_block = f"Admin Hint (1-2 lines describing this file): {user_hint}\n" if user_hint else ""
    prompt = f"""You are the Smart Knowledge Ingestion Analyzer for {config.COLLEGE_NAME}.
Analyze the uploaded document below (using the Admin Hint if provided as a strong clue for category, title, department, and keywords) and return ONLY valid JSON with these exact keys:

1. "doc_type": Choose the SINGLE best category from:
   "fees", "syllabus", "timetable", "calendar", "scholarships", "contacts", "programmes",
   "bus_routes", "library", "exam_notice", "hostel", "placement", "circular", or "custom"
   (Use "custom" if this is a brand-new topic not matching any above, e.g., staff profile, sports event, club notice, research scheme).
2. "type_label": Clear human-friendly category name (e.g., "Fees Structure", "Class Timetable", "Staff Profile", "Sports Day Circular", "Research Scheme").
3. "custom_slug": Short snake_case folder name if doc_type is "custom" (e.g., "staff_profile", "sports_day", "seed_money_scheme"), else "".
4. "title": Clean concise title of this document.
5. "department": Specific department/stream if applicable (e.g., "Computer Science (Aided)", "MBA"), else "All Departments".
6. "summary": 1-2 crisp sentences summarizing the key information inside this document.
7. "keywords": Array of 5 to 10 concise search keywords (including short forms like CS, SF, Aided, MCA, COE, etc. that students/staff might search).
8. "structured_rows": Array of structured objects ONLY if the document explicitly contains exact structured entries for one of these SQLite tables (otherwise return []):
   - If doc_type == "fees": objects with keys: course_name, level ("UG"/"PG"), stream ("Aided"/"Self-Financing"), fee_2025_26, fee_2026_27, notes
   - If doc_type == "scholarships": objects with keys: scholarship_name, category, eligible_stream, provider, details
   - If doc_type == "contacts": objects with keys: office_or_unit, phone, email, location_or_url, notes
   - If doc_type == "syllabus": objects with keys: programme, semester, course_code, course_title
   - If doc_type == "bus_routes": objects with keys: route_no, route_name, major_stops, departure_time, shift_covered, notes
   - If doc_type == "programmes": objects with keys: programme_name, level, stream, shift, gender, department, notes
   - If doc_type == "calendar": objects with keys: iso_date ("YYYY-MM-DD"), month_label, day_of_week, status, working_day, particulars
   STRICT RULE: NEVER guess or invent rows/numbers not explicitly written in the document! Max 40 rows.

Filename: {filename}
{hint_block}
Document Content Excerpt:
{sample_text[:4000]}

Return raw JSON only."""

    cfg_fast = types.GenerateContentConfig(
        temperature=0.0,
        response_mime_type="application/json",
        thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
    )
    cfg_plain = types.GenerateContentConfig(
        temperature=0.0,
        response_mime_type="application/json",
    )

    for cand_model in _model_candidates(config.GEMINI_FAST_MODEL):
        for cfg in (cfg_fast, cfg_plain):
            try:
                client = _make_client(key)
                resp = client.models.generate_content(
                    model=cand_model,
                    contents=prompt,
                    config=cfg,
                )
                parsed = json.loads((resp.text or "").strip())
                if isinstance(parsed, dict) and parsed.get("doc_type"):
                    dtype = str(parsed.get("doc_type", "custom")).strip().lower()
                    if dtype not in KNOWN_DOC_TYPES and dtype != "custom":
                        dtype = "custom"
                    parsed["doc_type"] = dtype
                    parsed["type_label"] = str(
                        parsed.get("type_label")
                        or (KNOWN_DOC_TYPES[dtype][0] if dtype in KNOWN_DOC_TYPES else "Custom Topic")
                    ).strip()
                    parsed["custom_slug"] = _slugify(
                        str(parsed.get("custom_slug") or parsed["type_label"])
                    )
                    parsed["title"] = str(parsed.get("title") or Path(filename).stem).strip()
                    parsed["department"] = str(parsed.get("department") or "All Departments").strip()
                    parsed["summary"] = str(parsed.get("summary") or "").strip()
                    kws = parsed.get("keywords")
                    parsed["keywords"] = [str(k).strip() for k in kws if str(k).strip()][:12] if isinstance(kws, list) else []
                    rows = parsed.get("structured_rows")
                    parsed["structured_rows"] = rows[:40] if isinstance(rows, list) else []
                    parsed["analysis_engine"] = cand_model
                    return parsed
            except Exception as exc:  # noqa: BLE001
                err_s = str(exc)
                if cfg is cfg_fast and ("400" in err_s or "INVALID_ARGUMENT" in err_s):
                    continue
                if _is_fallback_error(exc):
                    break
                return _heuristic_classify(filename, sample_text, user_hint=user_hint)

    return _heuristic_classify(filename, sample_text, user_hint=user_hint)


def _resolve_target_folder(doc_type: str, custom_slug: str) -> Path:
    if doc_type in KNOWN_DOC_TYPES:
        rel_folder = KNOWN_DOC_TYPES[doc_type][1]
    else:
        rel_folder = f"smart_uploads/{_slugify(custom_slug)}"
    folder = config.DATA_DIR / rel_folder
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def smart_ingest_uploaded_file(
    temp_file: Path,
    original_filename: str,
    store: HybridVectorStore,
    api_key: str = "",
    user_hint: str = "",
) -> dict[str, Any]:
    """Read, AI-classify (with optional 1-2 line Admin hint), route to folder, upsert SQLite & live FAISS."""
    key = config.get_api_key(api_key)

    # 1. Multimodal content extraction (PyMuPDF + pdfplumber tables + Vision OCR for images/scanned PDFs)
    raw_chunks = document_loader.load_file_chunks(
        temp_file,
        base_dir=config.DATA_DIR,
        api_key=key,
        enable_vision_ocr=True,
        force_tables=True,
    )
    if not raw_chunks:
        return {
            "ok": False,
            "error": "No readable text could be extracted from this file.",
        }

    # Combine first few chunks for AI classification & structured row extraction
    sample_text = "\n\n".join(ch.text for ch in raw_chunks[:4])[:4500]
    clean_hint = (user_hint or "").strip()
    analysis = analyze_document_with_ai(original_filename, sample_text, api_key=key, user_hint=clean_hint)

    doc_type = analysis["doc_type"]
    type_label = analysis["type_label"]
    custom_slug = analysis["custom_slug"]
    title = analysis["title"]
    department = analysis["department"]
    summary = analysis["summary"]
    keywords = analysis["keywords"]
    structured_rows = analysis["structured_rows"]

    # 2. Route file into its auto-detected category folder
    target_dir = _resolve_target_folder(doc_type, custom_slug)
    final_dest = target_dir / temp_file.name
    if temp_file.resolve() != final_dest.resolve():
        shutil.move(str(temp_file), str(final_dest))

    rel_saved = final_dest.relative_to(config.DATA_DIR).as_posix()
    fhash = document_loader.compute_file_hash(final_dest)

    # 3. Enrich chunks with clean searchable metadata header (works universally in BM25 + FAISS!)
    kw_line = ", ".join(keywords)
    hint_part = f" | Hint: {clean_hint}" if clean_hint else ""
    meta_header = f"[{type_label} | {title} | {department}{hint_part}" + (f" | {kw_line}]" if kw_line else "]")
    cat_tag = custom_slug if doc_type == "custom" else doc_type

    enriched_chunks: list[DocumentChunk] = []
    for ch in raw_chunks:
        enriched_text = f"{meta_header}\n{ch.text}" if meta_header not in ch.text else ch.text
        enriched_chunks.append(
            DocumentChunk(
                chunk_id=ch.chunk_id,
                text=enriched_text,
                source=rel_saved,
                page=ch.page,
                category=cat_tag,
                extraction_method=ch.extraction_method,
                extra={
                    "doc_type": doc_type,
                    "type_label": type_label,
                    "title": title,
                    "department": department,
                    "uploaded_smart": True,
                },
            )
        )

    # 4. Auto-upsert structured rows into SQLite if applicable (fees, scholarships, contacts, syllabus, etc.)
    sqlite_table, sqlite_rows_added = structured_db.upsert_smart_rows(
        doc_type=doc_type,
        rows=structured_rows,
        source_name=final_dest.name,
    )

    # 5. Live incremental FAISS + BM25 indexing (<0.1s)
    added_chunks = store.add_chunks_incremental(
        enriched_chunks,
        api_key=key,
        file_hash_map={rel_saved: fhash},
    )

    # 6. Log into uploaded_documents table for Admin visibility
    doc_record_id = structured_db.record_uploaded_document(
        filename=final_dest.name,
        saved_path=rel_saved,
        doc_type=doc_type,
        type_label=type_label,
        title=title,
        department=department,
        summary=summary,
        keywords=keywords,
        chunks_added=added_chunks,
        sqlite_table=sqlite_table,
        sqlite_rows_added=sqlite_rows_added,
    )

    return {
        "ok": True,
        "id": doc_record_id,
        "filename": final_dest.name,
        "saved_path": rel_saved,
        "doc_type": doc_type,
        "type_label": type_label,
        "is_new_type": doc_type == "custom",
        "title": title,
        "department": department,
        "hint": clean_hint,
        "summary": summary,
        "keywords": keywords,
        "chunks_extracted": len(enriched_chunks),
        "chunks_added": added_chunks,
        "sqlite_table": sqlite_table,
        "sqlite_rows_added": sqlite_rows_added,
        "total_chunks": len(store.chunks),
        "analysis_engine": analysis.get("analysis_engine", "gemini"),
    }
