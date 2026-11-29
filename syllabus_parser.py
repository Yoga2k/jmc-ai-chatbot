"""Auto-extract Semester-by-Semester Subject Lists (Course Code + Course Title) from JMC 2026-27 Syllabus PDFs."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import pymupdf

import config

COURSE_CODE_RE = re.compile(r"\b(2[56][A-Z]{2,5}[1-6][A-Z]{2,4}\d{1,2}(?::\d)?)\b")
SEM_DIGIT_RE = re.compile(r"^2[56][A-Z]{2,5}([1-6])")

FILENAME_PROGRAMME_MAP: list[tuple[str, str]] = [
    ("mca-26-27", "MCA (Master of Computer Applications)"),
    ("bca-26-27", "BCA (Bachelor of Computer Applications)"),
    ("pgdca-26-27", "PGDCA"),
    ("b.sc.cs-26-27", "B.Sc. Computer Science"),
    ("m.sc.cs-26-27", "M.Sc. Computer Science"),
    ("m.sc.it-26-27", "M.Sc. Information Technology"),
    ("b.sc.data-science-26-27", "B.Sc. Data Science"),
    ("b.com-26-27", "B.Com. (General)"),
    ("b.com.ca-26-27", "B.Com. (Computer Applications)"),
    ("b.com.international-finance-26-27", "B.Com. (International Finance)"),
    ("m.com-26-27", "M.Com."),
    ("bba-26-27", "BBA (Business Administration)"),
    ("bba-aviation-26-27", "BBA (Aviation Management)"),
    ("b.sc.mathematics-26-27", "B.Sc. Mathematics"),
    ("m.sc.mathematics-26-27", "M.Sc. Mathematics"),
    ("b.sc.physics-26-27", "B.Sc. Physics"),
    ("m.sc.physics-26-27", "M.Sc. Physics"),
    ("b.sc.chemistry-26-27", "B.Sc. Chemistry"),
    ("m.sc.chemistry-26-27", "M.Sc. Chemistry"),
    ("b.a.english-26-27", "B.A. English"),
    ("m.a.english-26-27", "M.A. English"),
    ("b.a.literature-26-27", "B.A. Tamil Literature"),
    ("b.a.arabic-26-27", "B.A. Arabic"),
    ("m.a.arabic-26-27", "M.A. Arabic"),
]


def _guess_programme_name(filename: str) -> str:
    low = filename.lower()
    for pat, label in FILENAME_PROGRAMME_MAP:
        if pat in low:
            return label
    return Path(filename).stem.replace("-", " ").replace("_", " ")


def _clean_title(raw: str) -> str:
    # Stop before lab exercise instructions or unit listings
    cleaned = re.split(
        r"\b(?:I\.\s*Data|1\.\s|Develop\s+a|Implement\s+The|SYLLABUS|Unit\s+I)\b",
        raw,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -:|,.")
    return cleaned[:110]


def parse_syllabus_pdf(pdf_path: Path) -> list[dict[str, str]]:
    """Extract course codes, semester, and course titles from a JMC 2026-27 syllabus PDF."""
    prog_name = _guess_programme_name(pdf_path.name)
    rel_src = pdf_path.name
    subjects: dict[str, dict[str, str]] = {}

    doc = pymupdf.open(str(pdf_path))
    try:
        for page_num, page in enumerate(doc, start=1):
            txt = page.get_text("text") or ""
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]

            # Case 1: Individual subject syllabus page ("Course Title" header present)
            if "Course Title" in lines:
                m_code = COURSE_CODE_RE.search(txt)
                if m_code:
                    code = m_code.group(1)
                    t_idx = lines.index("Course Title")
                    parts = []
                    for nxt in lines[t_idx + 1 : t_idx + 4]:
                        if nxt.upper().startswith(("SYLLABUS", "UNIT", "OBJECTIVE", "COURSE", "SEMESTER", "PREAMBLE", "HOURS")):
                            break
                        if COURSE_CODE_RE.search(nxt):
                            break
                        parts.append(nxt)
                    title = _clean_title(" ".join(parts))
                    if title and len(title) >= 3 and not title.upper().startswith(("I ", "II ", "III ", "IV ")):
                        m_sem = SEM_DIGIT_RE.match(code)
                        sem = f"Semester {m_sem.group(1)}" if m_sem else ""
                        subjects[code] = {
                            "programme": prog_name,
                            "semester": sem,
                            "course_code": code,
                            "course_title": title,
                            "source_pdf": rel_src,
                            "page": str(page_num),
                        }
                        continue

            # Case 2: Overview / Elective table pages (code on one line, title on next line)
            for idx, ln in enumerate(lines[:-1]):
                m_line = COURSE_CODE_RE.fullmatch(ln)
                if m_line:
                    code = m_line.group(1)
                    if code in subjects:
                        continue
                    nxt = lines[idx + 1]
                    if nxt.upper() in ("CORE", "ELECTIVE", "ALLIED", "PRACTICAL") or nxt.isdigit():
                        continue
                    if COURSE_CODE_RE.search(nxt):
                        continue
                    title = _clean_title(nxt)
                    if title and len(title) >= 4:
                        m_sem = SEM_DIGIT_RE.match(code)
                        sem = f"Semester {m_sem.group(1)}" if m_sem else ""
                        subjects[code] = {
                            "programme": prog_name,
                            "semester": sem,
                            "course_code": code,
                            "course_title": title,
                            "source_pdf": rel_src,
                            "page": str(page_num),
                        }
    finally:
        doc.close()

    return sorted(subjects.values(), key=lambda r: (r["semester"], r["course_code"]))


def sync_syllabus_pdfs_to_csv(
    departments_dir: Path | None = None,
    output_csv: Path | None = None,
) -> dict[str, Any]:
    """Scan data/departments/ for 2026-27 syllabus PDFs and export data/structured/syllabus_subjects.csv."""
    root = departments_dir or (config.DATA_DIR / "departments")
    out = output_csv or (config.STRUCTURED_DIR / "syllabus_subjects.csv")
    if not root.exists():
        return {"parsed_pdfs": 0, "subjects_extracted": 0}

    all_rows: dict[tuple[str, str], dict[str, str]] = {}
    parsed_files: list[str] = []

    for pdf in sorted(root.rglob("*.pdf")):
        low = pdf.name.lower()
        if "26-27" not in low or "vac" in low or "profile" in low or "outcome" in low:
            continue
        rows = parse_syllabus_pdf(pdf)
        if rows:
            parsed_files.append(pdf.name)
            for r in rows:
                all_rows[(r["programme"], r["course_code"])] = r

    if all_rows:
        out.parent.mkdir(parents=True, exist_ok=True)
        cols = ["programme", "semester", "course_code", "course_title", "source_pdf", "page"]
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            for key in sorted(all_rows):
                writer.writerow(all_rows[key])

    return {"parsed_pdfs": len(parsed_files), "subjects_extracted": len(all_rows), "files": parsed_files}
