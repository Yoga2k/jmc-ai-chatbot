"""Extract day-by-day official schedule from JMC Academic Calendar PDFs into data/structured/academic_calendar.csv."""

from __future__ import annotations

import csv
import re
from datetime import date
from pathlib import Path
from typing import Any

import pymupdf

import config

MONTH_MAP = {
    "JANUARY": 1,
    "FEBRUARY": 2,
    "MARCH": 3,
    "APRIL": 4,
    "MAY": 5,
    "JUNE": 6,
    "JULY": 7,
    "AUGUST": 8,
    "SEPTEMBER": 9,
    "OCTOBER": 10,
    "NOVEMBER": 11,
    "DECEMBER": 12,
}
WEEKDAYS = {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"}
MONTH_HEADER_RE = re.compile(
    r"^(JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER)\s*[-–]\s*(20\d{2})$",
    re.IGNORECASE,
)
WORKING_CODE_RE = re.compile(r"^(?:SE\d+|CIA\d*|\d{1,3})$", re.IGNORECASE)


def parse_jmc_calendar_pdf(pdf_path: Path) -> list[dict[str, str]]:
    """Parse monthly 'Date / Day / Particulars / Working Days' pages from JMC Academic Calendar PDF."""
    records_by_date: dict[str, dict[str, str]] = {}
    doc = pymupdf.open(str(pdf_path))
    try:
        for page in doc:
            text = page.get_text("text") or ""
            if "Particulars" not in text or "Date" not in text:
                continue

            raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            month_num: int | None = None
            year_num: int | None = None
            month_label = ""
            start_idx = 0

            for idx, ln in enumerate(raw_lines):
                m = MONTH_HEADER_RE.match(ln)
                if m:
                    month_name = m.group(1).upper()
                    month_num = MONTH_MAP[month_name]
                    year_num = int(m.group(2))
                    month_label = f"{month_name.title()} {year_num}"
                if ln == "Days" and idx >= 1 and raw_lines[idx - 1] == "Working":
                    start_idx = idx + 1
                    break

            if not (month_num and year_num and start_idx):
                continue

            lines = raw_lines[start_idx:]
            i = 0
            while i < len(lines):
                ln = lines[i]
                if ln.lower().startswith("number of working days"):
                    break

                # Detect start of a day row: numeric day followed by weekday name
                if ln.isdigit() and i + 1 < len(lines) and lines[i + 1] in WEEKDAYS:
                    day_num = int(ln)
                    weekday = lines[i + 1]
                    i += 2

                    entry_lines: list[str] = []
                    while i < len(lines):
                        nxt = lines[i]
                        if nxt.lower().startswith("number of working days"):
                            break
                        if nxt.isdigit() and i + 1 < len(lines) and lines[i + 1] in WEEKDAYS:
                            break
                        entry_lines.append(nxt)
                        i += 1

                    # Last line is working day number or exam code (e.g. "6", "SE17") if present
                    working_day = ""
                    if entry_lines and WORKING_CODE_RE.match(entry_lines[-1]):
                        working_day = entry_lines.pop()

                    particulars = " | ".join(p for p in entry_lines if p)

                    # Determine status cleanly
                    low_p = particulars.lower()
                    if working_day.upper().startswith("SE"):
                        status = f"Semester Exam ({working_day.upper()})"
                    elif working_day.isdigit():
                        status = f"Working Day (Day {working_day})"
                    elif "holiday" in low_p or weekday == "Sunday":
                        status = "Holiday"
                    elif particulars:
                        status = "Non-Working / Special Event"
                    else:
                        status = "Holiday / Non-Working Day"

                    try:
                        iso = date(year_num, month_num, day_num).isoformat()
                    except ValueError:
                        continue

                    records_by_date[iso] = {
                        "iso_date": iso,
                        "month_label": month_label,
                        "day_of_week": weekday,
                        "status": status,
                        "working_day": working_day,
                        "particulars": particulars or ("Sunday Holiday" if weekday == "Sunday" else ""),
                    }
                else:
                    i += 1
    finally:
        doc.close()

    return [records_by_date[k] for k in sorted(records_by_date)]


def sync_calendar_pdfs_to_csv(
    data_dir: Path | None = None,
    output_csv: Path | None = None,
) -> dict[str, Any]:
    """Find any JMC Academic Calendar PDF inside data/, extract rows, and write academic_calendar.csv."""
    root = data_dir or config.DATA_DIR
    out = output_csv or (config.STRUCTURED_DIR / "academic_calendar.csv")

    calendar_pdfs = [
        p for p in sorted(root.rglob("*.pdf"))
        if "calendar" in p.name.lower()
    ]
    all_rows: dict[str, dict[str, str]] = {}
    parsed_files: list[str] = []

    for pdf in calendar_pdfs:
        rows = parse_jmc_calendar_pdf(pdf)
        if rows:
            parsed_files.append(pdf.name)
            for r in rows:
                all_rows[r["iso_date"]] = r

    if all_rows:
        out.parent.mkdir(parents=True, exist_ok=True)
        cols = ["iso_date", "month_label", "day_of_week", "status", "working_day", "particulars"]
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            for k in sorted(all_rows):
                writer.writerow(all_rows[k])

    return {"parsed_pdfs": parsed_files, "days_extracted": len(all_rows)}
