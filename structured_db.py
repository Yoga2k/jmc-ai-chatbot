"""SQLite structured database for exact JMC lookups, unanswered query logging, and feedback analytics."""

from __future__ import annotations

import csv
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import config


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or config.SQLITE_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | None = None) -> None:
    """Create structured knowledge tables and analytics tables if they do not exist."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS programmes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                programme_name TEXT NOT NULL,
                level TEXT NOT NULL,
                stream TEXT NOT NULL,
                shift TEXT NOT NULL,
                gender TEXT NOT NULL,
                department TEXT NOT NULL,
                notes TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS fees (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                course_name TEXT NOT NULL,
                level TEXT NOT NULL,
                stream TEXT NOT NULL,
                fee_2025_26 TEXT DEFAULT '',
                fee_2026_27 TEXT DEFAULT '',
                notes TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS scholarships (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scholarship_name TEXT NOT NULL,
                category TEXT NOT NULL,
                eligible_stream TEXT NOT NULL,
                provider TEXT NOT NULL,
                details TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS contacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                office_or_unit TEXT NOT NULL,
                phone TEXT DEFAULT '',
                email TEXT DEFAULT '',
                location_or_url TEXT DEFAULT '',
                notes TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS academic_calendar (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                iso_date TEXT NOT NULL,
                month_label TEXT NOT NULL,
                day_of_week TEXT NOT NULL,
                status TEXT NOT NULL,
                working_day TEXT DEFAULT '',
                particulars TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS syllabus_subjects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                programme TEXT NOT NULL,
                semester TEXT DEFAULT '',
                course_code TEXT NOT NULL,
                course_title TEXT NOT NULL,
                source_pdf TEXT DEFAULT '',
                page TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS bus_routes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                route_no TEXT NOT NULL,
                route_name TEXT NOT NULL,
                major_stops TEXT DEFAULT '',
                departure_time TEXT DEFAULT '',
                shift_covered TEXT DEFAULT '',
                notes TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS query_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                user_query TEXT NOT NULL,
                rewritten_query TEXT DEFAULT '',
                tools_used TEXT DEFAULT '',
                answered INTEGER NOT NULL DEFAULT 1,
                sources_count INTEGER NOT NULL DEFAULT 0,
                latency_ms INTEGER NOT NULL DEFAULT 0,
                response_preview TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                query_log_id INTEGER,
                user_query TEXT NOT NULL,
                rating TEXT NOT NULL CHECK(rating IN ('up', 'down')),
                comment TEXT DEFAULT '',
                client_token TEXT DEFAULT '',
                reasons TEXT DEFAULT '',
                answer_preview TEXT DEFAULT '',
                status TEXT DEFAULT 'open',
                FOREIGN KEY(query_log_id) REFERENCES query_logs(id)
            );

            CREATE TABLE IF NOT EXISTS auto_learned (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                user_query TEXT NOT NULL,
                rewritten_query TEXT DEFAULT '',
                saved_file TEXT NOT NULL,
                source_urls TEXT DEFAULT '',
                summary_preview TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS uploaded_documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                saved_path TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                type_label TEXT DEFAULT '',
                title TEXT DEFAULT '',
                department TEXT DEFAULT '',
                summary TEXT DEFAULT '',
                keywords TEXT DEFAULT '',
                chunks_added INTEGER NOT NULL DEFAULT 0,
                sqlite_table TEXT DEFAULT '',
                sqlite_rows_added INTEGER NOT NULL DEFAULT 0
            );
            """
        )

        # Non-destructive schema migration for existing SQLite databases
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(feedback)").fetchall()
        }
        for col_name, col_def in (
            ("client_token", "TEXT DEFAULT ''"),
            ("reasons", "TEXT DEFAULT ''"),
            ("answer_preview", "TEXT DEFAULT ''"),
            ("status", "TEXT DEFAULT 'open'"),
        ):
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE feedback ADD COLUMN {col_name} {col_def}")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_feedback_client_token ON feedback(client_token)"
        )


def _load_csv_into_table(
    conn: sqlite3.Connection,
    csv_path: Path,
    table: str,
    columns: list[str],
) -> int:
    if not csv_path.exists():
        return 0

    conn.execute(f"DELETE FROM {table}")
    placeholders = ", ".join("?" for _ in columns)
    col_sql = ", ".join(columns)
    inserted = 0

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            values = [(row.get(col) or "").strip() for col in columns]
            if not any(values):
                continue
            conn.execute(
                f"INSERT INTO {table} ({col_sql}) VALUES ({placeholders})",
                values,
            )
            inserted += 1
    return inserted


def sync_structured_csvs(
    structured_dir: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, int]:
    """Load all structured CSV files from data/structured/ into SQLite."""
    init_db(db_path)
    src = structured_dir or config.STRUCTURED_DIR
    counts: dict[str, int] = {}

    table_specs: list[tuple[str, str, list[str]]] = [
        (
            "programmes",
            "programmes.csv",
            ["programme_name", "level", "stream", "shift", "gender", "department", "notes"],
        ),
        (
            "fees",
            "fees.csv",
            ["course_name", "level", "stream", "fee_2025_26", "fee_2026_27", "notes"],
        ),
        (
            "scholarships",
            "scholarships.csv",
            ["scholarship_name", "category", "eligible_stream", "provider", "details"],
        ),
        (
            "contacts",
            "contacts.csv",
            ["office_or_unit", "phone", "email", "location_or_url", "notes"],
        ),
        (
            "academic_calendar",
            "academic_calendar.csv",
            ["iso_date", "month_label", "day_of_week", "status", "working_day", "particulars"],
        ),
        (
            "syllabus_subjects",
            "syllabus_subjects.csv",
            ["programme", "semester", "course_code", "course_title", "source_pdf", "page"],
        ),
        (
            "bus_routes",
            "bus_routes.csv",
            ["route_no", "route_name", "major_stops", "departure_time", "shift_covered", "notes"],
        ),
    ]

    with _connect(db_path) as conn:
        for table, filename, cols in table_specs:
            counts[table] = _load_csv_into_table(conn, src / filename, table, cols)

    return counts


# ---------------------------------------------------------------------------
# Exact Structured Query Functions (exposed as Agentic Tools for Gemini)
# ---------------------------------------------------------------------------

def query_programmes(
    level: str | None = None,
    stream: str | None = None,
    shift: str | None = None,
    gender: str | None = None,
    department: str | None = None,
    keyword: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Filter JMC academic programmes by level (UG/PG/Ph.D.), stream, shift, gender, department, or keyword."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[str] = []

    if level:
        clauses.append("LOWER(level) LIKE ?")
        params.append(f"%{level.strip().lower()}%")
    if stream:
        s = stream.strip().lower()
        if s in ("sf", "self financing", "self-finance", "self finance"):
            s = "self-financing"
        elif s in ("aided", "govt aided", "government aided"):
            s = "aided"
        clauses.append("LOWER(stream) LIKE ?")
        params.append(f"%{s}%")
    if shift:
        sh = shift.strip().lower().replace("shift 1", "shift-i").replace("shift 2", "shift-ii")
        sh = sh.replace("shift1", "shift-i").replace("shift2", "shift-ii")
        clauses.append("LOWER(shift) LIKE ?")
        params.append(f"%{sh}%")
    if gender:
        g = gender.strip().lower()
        if g in ("male", "boys", "boy", "men"):
            clauses.append("(LOWER(gender) LIKE '%men%' AND LOWER(gender) NOT LIKE '%women%') OR LOWER(gender) LIKE '%both%'")
        elif g in ("female", "girls", "girl", "women"):
            clauses.append("(LOWER(gender) LIKE '%women%' OR LOWER(gender) LIKE '%both%')")
        else:
            clauses.append("LOWER(gender) LIKE ?")
            params.append(f"%{g}%")
    if department:
        clauses.append("(LOWER(department) LIKE ? OR LOWER(programme_name) LIKE ?)")
        d = f"%{department.strip().lower()}%"
        params.extend([d, d])
    if keyword:
        k = f"%{keyword.strip().lower()}%"
        clauses.append(
            "(LOWER(programme_name) LIKE ? OR LOWER(department) LIKE ? OR LOWER(notes) LIKE ?)"
        )
        params.extend([k, k, k])

    sql = "SELECT programme_name, level, stream, shift, gender, department, notes FROM programmes"
    if clauses:
        sql += " WHERE " + " AND ".join(f"({c})" for c in clauses)
    sql += " ORDER BY level, stream, programme_name"

    with _connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def query_fees(
    course_or_keyword: str | None = None,
    stream: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Query JMC annual fee structure by course name (e.g. MCA, MBA, BCA, B.Sc CS) or stream."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[str] = []

    if course_or_keyword:
        raw = course_or_keyword.strip().lower()
        normalized = raw.replace(".", "").replace(" ", "")
        clauses.append(
            "(LOWER(course_name) LIKE ? OR REPLACE(REPLACE(LOWER(course_name), '.', ''), ' ', '') LIKE ? OR LOWER(notes) LIKE ?)"
        )
        params.extend([f"%{raw}%", f"%{normalized}%", f"%{raw}%"])
    if stream:
        s = stream.strip().lower()
        if s in ("sf", "self financing", "self-finance", "self finance"):
            s = "self-financing"
        clauses.append("LOWER(stream) LIKE ?")
        params.append(f"%{s}%")

    sql = "SELECT course_name, level, stream, fee_2025_26, fee_2026_27, notes FROM fees"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY level, course_name"

    with _connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def query_scholarships(
    category: str | None = None,
    keyword: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Search JMC scholarships by community/category or keyword."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[str] = []

    if category:
        c = f"%{category.strip().lower()}%"
        clauses.append("(LOWER(category) LIKE ? OR LOWER(scholarship_name) LIKE ?)")
        params.extend([c, c])
    if keyword:
        k = f"%{keyword.strip().lower()}%"
        clauses.append(
            "(LOWER(scholarship_name) LIKE ? OR LOWER(category) LIKE ? OR LOWER(details) LIKE ? OR LOWER(provider) LIKE ?)"
        )
        params.extend([k, k, k, k])

    sql = "SELECT scholarship_name, category, eligible_stream, provider, details FROM scholarships"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)

    with _connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def query_contacts(
    unit_or_keyword: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Lookup official JMC contact details for college offices, COE, hostel, library, placement cell."""
    init_db(db_path)
    sql = "SELECT office_or_unit, phone, email, location_or_url, notes FROM contacts"
    params: list[str] = []
    if unit_or_keyword:
        k = f"%{unit_or_keyword.strip().lower()}%"
        sql += " WHERE LOWER(office_or_unit) LIKE ? OR LOWER(notes) LIKE ? OR LOWER(location_or_url) LIKE ?"
        params.extend([k, k, k])

    with _connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def query_calendar(
    iso_date: str | None = None,
    month: str | None = None,
    keyword: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Query the exact JMC 2026-2027 day-by-day Academic Calendar table."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[str] = []

    if iso_date:
        clauses.append("iso_date = ?")
        params.append(iso_date.strip())
    if start_date:
        clauses.append("iso_date >= ?")
        params.append(start_date.strip())
    if end_date:
        clauses.append("iso_date <= ?")
        params.append(end_date.strip())
    if month:
        clauses.append("LOWER(month_label) LIKE ?")
        params.append(f"%{month.strip().lower()}%")
    if keyword:
        k = f"%{keyword.strip().lower()}%"
        clauses.append("(LOWER(particulars) LIKE ? OR LOWER(status) LIKE ? OR LOWER(day_of_week) LIKE ?)")
        params.extend([k, k, k])

    sql = "SELECT iso_date, month_label, day_of_week, status, working_day, particulars FROM academic_calendar"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY iso_date LIMIT 60"

    with _connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def query_syllabus(
    programme: str | None = None,
    semester: str | None = None,
    keyword: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Query exact 2026-2027 semester-wise JMC subjects & course codes by programme (e.g. MCA, BCA, B.Sc CS, B.Com)."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[str] = []

    if programme:
        raw = programme.strip().lower()
        norm = raw.replace(".", "").replace(" ", "")
        clauses.append(
            "(LOWER(programme) LIKE ? OR REPLACE(REPLACE(LOWER(programme), '.', ''), ' ', '') LIKE ? OR LOWER(source_pdf) LIKE ?)"
        )
        params.extend([f"%{raw}%", f"%{norm}%", f"%{raw}%"])
    if semester:
        s = semester.strip().lower()
        m = re.search(r"([1-6])", s)
        if m:
            clauses.append("LOWER(semester) LIKE ?")
            params.append(f"%semester {m.group(1)}%")
        else:
            clauses.append("LOWER(semester) LIKE ?")
            params.append(f"%{s}%")
    if keyword:
        k = f"%{keyword.strip().lower()}%"
        clauses.append("(LOWER(course_title) LIKE ? OR LOWER(course_code) LIKE ?)")
        params.extend([k, k])

    sql = "SELECT programme, semester, course_code, course_title, source_pdf, page FROM syllabus_subjects"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY programme, semester, course_code LIMIT 80"

    with _connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def query_bus_routes(
    stop_or_route: str | None = None,
    shift: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Lookup JMC college bus routes by stop, area, route number, or shift."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[str] = []

    if stop_or_route:
        k = f"%{stop_or_route.strip().lower()}%"
        clauses.append(
            "(LOWER(route_no) LIKE ? OR LOWER(route_name) LIKE ? OR LOWER(major_stops) LIKE ?)"
        )
        params.extend([k, k, k])
    if shift:
        clauses.append("LOWER(shift_covered) LIKE ?")
        params.append(f"%{shift.strip().lower()}%")

    sql = "SELECT route_no, route_name, major_stops, departure_time, shift_covered, notes FROM bus_routes"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)

    with _connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Analytics: Query Logs, Unanswered Questions & User Feedback
# ---------------------------------------------------------------------------

def log_query(
    user_query: str,
    rewritten_query: str,
    tools_used: list[str],
    answered: bool,
    sources_count: int,
    latency_ms: int,
    response_preview: str,
    db_path: Path | None = None,
) -> int:
    """Persist a query interaction for admin analytics and unanswered-question tracking."""
    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO query_logs
                (created_at, user_query, rewritten_query, tools_used, answered, sources_count, latency_ms, response_preview)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                user_query,
                rewritten_query,
                ", ".join(tools_used),
                1 if answered else 0,
                sources_count,
                latency_ms,
                response_preview[:300],
            ),
        )
        return int(cur.lastrowid)


def record_feedback(
    user_query: str,
    rating: str,
    query_log_id: int | None = None,
    comment: str = "",
    client_token: str = "",
    reasons: list[str] | None = None,
    answer_preview: str = "",
    db_path: Path | None = None,
) -> int:
    """Record private student/staff thumbs-up or thumbs-down feedback with optional reason tags."""
    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    reasons_str = " | ".join(r.strip() for r in (reasons or []) if r and r.strip())
    status = "resolved" if rating == "up" else "open"
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO feedback
                (created_at, query_log_id, user_query, rating, comment, client_token, reasons, answer_preview, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                query_log_id,
                user_query[:500],
                rating,
                comment.strip()[:800],
                client_token.strip()[:120],
                reasons_str[:400],
                answer_preview.strip()[:400],
                status,
            ),
        )
        return int(cur.lastrowid)


def get_user_feedback(
    client_token: str,
    limit: int = 50,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return ONLY the feedback entries submitted by this specific browser/device token."""
    token = (client_token or "").strip()
    if not token:
        return []
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, query_log_id, user_query, rating, comment, reasons, answer_preview, status
            FROM feedback
            WHERE client_token = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (token, limit),
        ).fetchall()
    result: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        d["reasons"] = [x.strip() for x in (d.get("reasons") or "").split("|") if x.strip()]
        result.append(d)
    return result


def get_all_feedback(
    status: str | None = None,
    limit: int = 120,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Admin-only view of all student/staff feedback across devices."""
    init_db(db_path)
    sql = """
        SELECT id, created_at, query_log_id, user_query, rating, comment, reasons, answer_preview, status
        FROM feedback
    """
    params: list[Any] = []
    if status in ("open", "resolved"):
        sql += " WHERE status = ?"
        params.append(status)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    with _connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    result: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        d["reasons"] = [x.strip() for x in (d.get("reasons") or "").split("|") if x.strip()]
        result.append(d)
    return result


def update_feedback_status(
    feedback_id: int,
    status: str,
    db_path: Path | None = None,
) -> bool:
    """Admin-only: mark a feedback item open or resolved."""
    if status not in ("open", "resolved"):
        return False
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute(
            "UPDATE feedback SET status = ? WHERE id = ?",
            (status, feedback_id),
        )
        return cur.rowcount > 0


def get_today_campus_status(db_path: Path | None = None) -> dict[str, Any]:
    """Return live IST date and official JMC Academic Calendar day order/status for today."""
    init_db(db_path)
    ist = timezone(timedelta(hours=5, minutes=30))
    now_ist = datetime.now(ist)
    iso_today = now_ist.strftime("%Y-%m-%d")
    rows = query_calendar(iso_date=iso_today, db_path=db_path)
    if rows:
        row = rows[0]
        raw_status = (row.get("status") or "").strip()
        working_day = (row.get("working_day") or "").strip()
        particulars = (row.get("particulars") or "").strip()
        badge = f"Day {working_day}" if working_day else (raw_status or "Campus")
        return {
            "iso_date": iso_today,
            "display_date": now_ist.strftime("%a, %d %b %Y"),
            "short_date": now_ist.strftime("%a, %d %b"),
            "status": raw_status or "Working Day",
            "working_day": working_day,
            "particulars": particulars,
            "badge": badge,
        }
    return {
        "iso_date": iso_today,
        "display_date": now_ist.strftime("%a, %d %b %Y"),
        "short_date": now_ist.strftime("%a, %d %b"),
        "status": "Campus Portal Live",
        "working_day": "",
        "particulars": "",
        "badge": now_ist.strftime("%a · %d %b"),
    }


def record_auto_learned(
    user_query: str,
    rewritten_query: str,
    saved_file: str,
    source_urls: list[str],
    summary_preview: str,
    db_path: Path | None = None,
) -> int:
    """Log a web-learned knowledge entry saved into data/auto_learned/."""
    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO auto_learned
                (created_at, user_query, rewritten_query, saved_file, source_urls, summary_preview)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (now, user_query, rewritten_query, saved_file, " | ".join(source_urls), summary_preview[:300]),
        )
        return int(cur.lastrowid)


def get_auto_learned_entries(db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return recently auto-learned knowledge files for Admin review."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, user_query, saved_file, source_urls, summary_preview
            FROM auto_learned
            ORDER BY id DESC
            LIMIT 100
            """
        ).fetchall()
    return [dict(r) for r in rows]


def delete_auto_learned_entry(entry_id: int, db_path: Path | None = None) -> str:
    """Remove an auto_learned record from SQLite and return its relative file path."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT saved_file FROM auto_learned WHERE id = ?", (entry_id,)).fetchone()
        if not row:
            return ""
        rel_file = str(row["saved_file"])
        conn.execute("DELETE FROM auto_learned WHERE id = ?", (entry_id,))
        return rel_file


# ---------------------------------------------------------------------------
# Smart Upload Tracking & Automatic Structured SQLite Upserts
# ---------------------------------------------------------------------------

def upsert_smart_rows(
    doc_type: str,
    rows: list[dict[str, Any]],
    source_name: str = "",
    db_path: Path | None = None,
) -> tuple[str, int]:
    """Safely upsert AI-extracted structured rows into the matching SQLite table.

    Returns (table_name, rows_affected).
    """
    if not rows or not isinstance(rows, list):
        return "", 0

    init_db(db_path)
    dtype = (doc_type or "").strip().lower()
    affected = 0

    with _connect(db_path) as conn:
        if dtype == "fees":
            for r in rows:
                course = str(r.get("course_name") or r.get("course") or "").strip()
                if not course:
                    continue
                level = str(r.get("level") or ("PG" if any(k in course.upper() for k in ("M.", "MCA", "MBA", "MSW")) else "UG")).strip()
                stream = str(r.get("stream") or "General").strip()
                f25 = str(r.get("fee_2025_26") or "").strip()
                f26 = str(r.get("fee_2026_27") or r.get("fee") or "").strip()
                notes = str(r.get("notes") or f"Auto-ingested from {source_name}").strip()
                if not (f25 or f26):
                    continue
                existing = conn.execute(
                    "SELECT id FROM fees WHERE LOWER(course_name) = LOWER(?) AND LOWER(stream) = LOWER(?)",
                    (course, stream),
                ).fetchone()
                if existing:
                    conn.execute(
                        """
                        UPDATE fees
                        SET level = COALESCE(NULLIF(?, ''), level),
                            fee_2025_26 = COALESCE(NULLIF(?, ''), fee_2025_26),
                            fee_2026_27 = COALESCE(NULLIF(?, ''), fee_2026_27),
                            notes = ?
                        WHERE id = ?
                        """,
                        (level, f25, f26, notes, existing["id"]),
                    )
                else:
                    conn.execute(
                        "INSERT INTO fees (course_name, level, stream, fee_2025_26, fee_2026_27, notes) VALUES (?, ?, ?, ?, ?, ?)",
                        (course, level, stream, f25, f26, notes),
                    )
                affected += 1
            return ("fees" if affected else ""), affected

        if dtype == "scholarships":
            for r in rows:
                name = str(r.get("scholarship_name") or r.get("name") or "").strip()
                if not name:
                    continue
                cat = str(r.get("category") or "All Categories").strip()
                elig = str(r.get("eligible_stream") or "All Students").strip()
                prov = str(r.get("provider") or "JMC / Government").strip()
                details = str(r.get("details") or "").strip()
                existing = conn.execute(
                    "SELECT id FROM scholarships WHERE LOWER(scholarship_name) = LOWER(?)",
                    (name,),
                ).fetchone()
                if existing:
                    conn.execute(
                        "UPDATE scholarships SET category=?, eligible_stream=?, provider=?, details=? WHERE id=?",
                        (cat, elig, prov, details, existing["id"]),
                    )
                else:
                    conn.execute(
                        "INSERT INTO scholarships (scholarship_name, category, eligible_stream, provider, details) VALUES (?, ?, ?, ?, ?)",
                        (name, cat, elig, prov, details),
                    )
                affected += 1
            return ("scholarships" if affected else ""), affected

        if dtype == "contacts":
            for r in rows:
                unit = str(r.get("office_or_unit") or r.get("name") or "").strip()
                if not unit:
                    continue
                phone = str(r.get("phone") or "").strip()
                email = str(r.get("email") or "").strip()
                loc = str(r.get("location_or_url") or "").strip()
                notes = str(r.get("notes") or f"From {source_name}").strip()
                if not (phone or email or loc):
                    continue
                existing = conn.execute(
                    "SELECT id FROM contacts WHERE LOWER(office_or_unit) = LOWER(?)",
                    (unit,),
                ).fetchone()
                if existing:
                    conn.execute(
                        "UPDATE contacts SET phone=COALESCE(NULLIF(?,''),phone), email=COALESCE(NULLIF(?,''),email), location_or_url=COALESCE(NULLIF(?,''),location_or_url), notes=? WHERE id=?",
                        (phone, email, loc, notes, existing["id"]),
                    )
                else:
                    conn.execute(
                        "INSERT INTO contacts (office_or_unit, phone, email, location_or_url, notes) VALUES (?, ?, ?, ?, ?)",
                        (unit, phone, email, loc, notes),
                    )
                affected += 1
            return ("contacts" if affected else ""), affected

        if dtype == "syllabus":
            for r in rows:
                prog = str(r.get("programme") or "").strip()
                code = str(r.get("course_code") or "").strip()
                title = str(r.get("course_title") or "").strip()
                sem = str(r.get("semester") or "").strip()
                if not (prog and code and title):
                    continue
                exists = conn.execute(
                    "SELECT id FROM syllabus_subjects WHERE LOWER(programme) = LOWER(?) AND LOWER(course_code) = LOWER(?)",
                    (prog, code),
                ).fetchone()
                if not exists:
                    conn.execute(
                        "INSERT INTO syllabus_subjects (programme, semester, course_code, course_title, source_pdf, page) VALUES (?, ?, ?, ?, ?, ?)",
                        (prog, sem, code, title, source_name, str(r.get("page") or "1")),
                    )
                    affected += 1
            return ("syllabus_subjects" if affected else ""), affected

        if dtype == "bus_routes":
            for r in rows:
                rno = str(r.get("route_no") or "").strip()
                rname = str(r.get("route_name") or "").strip()
                if not (rno or rname):
                    continue
                rno = rno or rname[:20]
                stops = str(r.get("major_stops") or "").strip()
                dep = str(r.get("departure_time") or "").strip()
                shift = str(r.get("shift_covered") or "Shift-I & II").strip()
                notes = str(r.get("notes") or f"From {source_name}").strip()
                existing = conn.execute(
                    "SELECT id FROM bus_routes WHERE LOWER(route_no) = LOWER(?)",
                    (rno,),
                ).fetchone()
                if existing:
                    conn.execute(
                        "UPDATE bus_routes SET route_name=?, major_stops=?, departure_time=?, shift_covered=?, notes=? WHERE id=?",
                        (rname, stops, dep, shift, notes, existing["id"]),
                    )
                else:
                    conn.execute(
                        "INSERT INTO bus_routes (route_no, route_name, major_stops, departure_time, shift_covered, notes) VALUES (?, ?, ?, ?, ?, ?)",
                        (rno, rname, stops, dep, shift, notes),
                    )
                affected += 1
            return ("bus_routes" if affected else ""), affected

        if dtype == "programmes":
            for r in rows:
                pname = str(r.get("programme_name") or "").strip()
                if not pname:
                    continue
                lvl = str(r.get("level") or "UG").strip()
                strm = str(r.get("stream") or "Self-Financing").strip()
                shft = str(r.get("shift") or "Shift-I").strip()
                gen = str(r.get("gender") or "Both").strip()
                dept = str(r.get("department") or pname).strip()
                notes = str(r.get("notes") or f"From {source_name}").strip()
                exists = conn.execute(
                    "SELECT id FROM programmes WHERE LOWER(programme_name)=LOWER(?) AND LOWER(stream)=LOWER(?) AND LOWER(shift)=LOWER(?)",
                    (pname, strm, shft),
                ).fetchone()
                if not exists:
                    conn.execute(
                        "INSERT INTO programmes (programme_name, level, stream, shift, gender, department, notes) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (pname, lvl, strm, shft, gen, dept, notes),
                    )
                    affected += 1
            return ("programmes" if affected else ""), affected

        if dtype == "calendar":
            for r in rows:
                iso = str(r.get("iso_date") or "").strip()
                if not re.match(r"^\d{4}-\d{2}-\d{2}$", iso):
                    continue
                mlabel = str(r.get("month_label") or "").strip()
                dow = str(r.get("day_of_week") or "").strip()
                status = str(r.get("status") or "Event").strip()
                wday = str(r.get("working_day") or "").strip()
                part = str(r.get("particulars") or "").strip()
                existing = conn.execute(
                    "SELECT id FROM academic_calendar WHERE iso_date = ?",
                    (iso,),
                ).fetchone()
                if existing:
                    conn.execute(
                        "UPDATE academic_calendar SET status=COALESCE(NULLIF(?,''),status), working_day=COALESCE(NULLIF(?,''),working_day), particulars=CASE WHEN particulars='' THEN ? ELSE particulars || ' | ' || ? END WHERE id=?",
                        (status, wday, part, part, existing["id"]),
                    )
                else:
                    conn.execute(
                        "INSERT INTO academic_calendar (iso_date, month_label, day_of_week, status, working_day, particulars) VALUES (?, ?, ?, ?, ?, ?)",
                        (iso, mlabel, dow, status, wday, part),
                    )
                affected += 1
            return ("academic_calendar" if affected else ""), affected

    return "", 0


def record_uploaded_document(
    filename: str,
    saved_path: str,
    doc_type: str,
    type_label: str,
    title: str,
    department: str,
    summary: str,
    keywords: list[str],
    chunks_added: int,
    sqlite_table: str = "",
    sqlite_rows_added: int = 0,
    db_path: Path | None = None,
) -> int:
    """Persist metadata of a smart-analyzed uploaded document for Admin visibility."""
    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    kw_str = ", ".join(k.strip() for k in keywords if k and k.strip())
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO uploaded_documents
                (created_at, filename, saved_path, doc_type, type_label, title, department, summary, keywords, chunks_added, sqlite_table, sqlite_rows_added)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                filename[:200],
                saved_path[:300],
                doc_type[:60],
                type_label[:120],
                title[:240],
                department[:160],
                summary[:600],
                kw_str[:400],
                int(chunks_added),
                sqlite_table[:60],
                int(sqlite_rows_added),
            ),
        )
        return int(cur.lastrowid)


def get_uploaded_documents(limit: int = 60, db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return recent AI-classified uploaded documents for Admin dashboard."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, filename, saved_path, doc_type, type_label, title, department,
                   summary, keywords, chunks_added, sqlite_table, sqlite_rows_added
            FROM uploaded_documents
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def delete_uploaded_document(doc_id: int, db_path: Path | None = None) -> str:
    """Delete an uploaded_documents record and return its relative saved_path."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT saved_path FROM uploaded_documents WHERE id = ?", (doc_id,)).fetchone()
        if not row:
            return ""
        rel = str(row["saved_path"])
        conn.execute("DELETE FROM uploaded_documents WHERE id = ?", (doc_id,))
        return rel


def get_analytics_summary(db_path: Path | None = None) -> dict[str, Any]:
    """Return high-level metrics and tables for the Admin Analytics dashboard."""
    init_db(db_path)
    with _connect(db_path) as conn:
        total_queries = conn.execute("SELECT COUNT(*) FROM query_logs").fetchone()[0]
        unanswered_count = conn.execute(
            "SELECT COUNT(*) FROM query_logs WHERE answered = 0"
        ).fetchone()[0]
        avg_latency = conn.execute(
            "SELECT COALESCE(ROUND(AVG(latency_ms)), 0) FROM query_logs"
        ).fetchone()[0]
        thumbs_up = conn.execute(
            "SELECT COUNT(*) FROM feedback WHERE rating = 'up'"
        ).fetchone()[0]
        thumbs_down = conn.execute(
            "SELECT COUNT(*) FROM feedback WHERE rating = 'down'"
        ).fetchone()[0]

        unanswered_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, created_at, user_query, rewritten_query, response_preview
                FROM query_logs
                WHERE answered = 0
                ORDER BY id DESC
                LIMIT 50
                """
            ).fetchall()
        ]
        recent_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, created_at, user_query, tools_used, answered, sources_count, latency_ms
                FROM query_logs
                ORDER BY id DESC
                LIMIT 50
                """
            ).fetchall()
        ]
        table_counts = {
            t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("programmes", "fees", "scholarships", "contacts", "academic_calendar", "syllabus_subjects", "bus_routes")
        }

    return {
        "total_queries": total_queries,
        "unanswered_count": unanswered_count,
        "avg_latency_ms": int(avg_latency),
        "thumbs_up": thumbs_up,
        "thumbs_down": thumbs_down,
        "unanswered_queries": unanswered_rows,
        "recent_queries": recent_rows,
        "table_counts": table_counts,
    }
