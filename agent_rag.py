"""Plan B Advanced Agentic RAG Engine for Jamal Mohamed College (Autonomous), Tiruchirappalli.

Features:
1. Tanglish / Tamil / English Query Rewriter + Conversation Context Resolution
2. Agentic Tool Calling (Gemini 2.5 Flash routes between SQLite structured DB & Hybrid Vector+BM25 Docs)
3. LLM Relevance Reranking on document search results
4. Strict Anti-Hallucination Grounding + Automatic Unanswered Question Logging + Source Citations
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from google import genai
from google.genai import types

import config
import structured_db
import web_learner
from vector_store import HybridVectorStore

UNANSWERED_TAG = "[[UNANSWERED]]"


@dataclass
class AgentResponse:
    answer: str
    rewritten_query: str
    detected_language: str
    model_used: str = ""
    sources: list[dict[str, Any]] = field(default_factory=list)
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    answered: bool = True
    auto_learned: bool = False
    auto_learned_file: str = ""
    latency_ms: int = 0
    query_log_id: int | None = None


def _is_fallback_error(exc: Exception) -> bool:
    err = f"{type(exc).__name__}: {exc}"
    return any(
        tok in err
        for tok in (
            "404",
            "NOT_FOUND",
            "503",
            "UNAVAILABLE",
            "504",
            "DEADLINE_EXCEEDED",
            "429",
            "RESOURCE_EXHAUSTED",
            "RemoteProtocolError",
            "Server disconnected",
            "ReadTimeout",
            "ConnectTimeout",
            "ConnectError",
            "Timeout",
        )
    )


def _model_candidates(preferred: str) -> list[str]:
    base = preferred.strip() if preferred and preferred.strip() else config.GEMINI_CHAT_MODEL
    return [base] + [m for m in config.CHAT_FALLBACK_MODELS if m != base]


def _make_client(api_key: str) -> genai.Client:
    opts = types.HttpOptions(
        timeout=config.API_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(attempts=1),
    )
    return genai.Client(api_key=api_key, http_options=opts)


def _rewrite_query(
    client: genai.Client,
    user_query: str,
    chat_history: list[dict[str, str]],
    model_name: str = config.GEMINI_CHAT_MODEL,
) -> tuple[str, str]:
    """Rewrite Tanglish/Tamil/follow-up student queries into a clean English search query & detect language."""
    history_text = ""
    recent = chat_history[-6:] if chat_history else []
    if recent:
        lines = [f"{m['role'].upper()}: {m['content'][:220]}" for m in recent]
        history_text = "\n".join(lines)

    prompt = (
        "You are a query preprocessor for the Jamal Mohamed College (JMC), Tiruchirappalli student assistant.\n"
        "Given the recent conversation (if any) and the latest student question, return ONLY valid JSON with two keys:\n"
        '  - "rewritten_query": A clear, standalone English search query expanding college abbreviations '
        '(e.g., "clg"->"college", "shift 2"->"Shift-II Women", "sf"->"Self-Financing", "coe"->"Controller of Examinations").\n'
        '  - "language": One of "English", "Tamil", or "Tanglish" matching how the student wrote the latest message.\n\n'
        f"Recent conversation:\n{history_text or '(none)'}\n\n"
        f"Latest student question: {user_query}\n\n"
        "Respond with raw JSON only."
    )

    try:
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        raw = (resp.text or "").strip()
        parsed = json.loads(raw)
        rewritten = str(parsed.get("rewritten_query") or user_query).strip()
        language = str(parsed.get("language") or "English").strip()
        return rewritten, language
    except Exception:  # noqa: BLE001
        return user_query, "English"


def _rerank_chunks(
    client: genai.Client,
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int = config.FINAL_TOP_K,
    model_name: str = config.GEMINI_CHAT_MODEL,
) -> list[dict[str, Any]]:
    """Lightweight LLM listwise reranker over hybrid search candidates."""
    if len(candidates) <= top_k:
        return candidates

    numbered = []
    for idx, ch in enumerate(candidates):
        snippet = ch["text"][:450].replace("\n", " ")
        numbered.append(f"[{idx}] ({ch['source']}) {snippet}")

    prompt = (
        f"Query: {query}\n\n"
        "Rank the passages below by how directly they answer the query. "
        f"Return ONLY a JSON array of the top {top_k} integer indices (most relevant first).\n\n"
        + "\n".join(numbered)
    )
    try:
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        indices = json.loads((resp.text or "").strip())
        if isinstance(indices, list):
            reranked: list[dict[str, Any]] = []
            seen: set[int] = set()
            for i in indices:
                if isinstance(i, int) and 0 <= i < len(candidates) and i not in seen:
                    seen.add(i)
                    reranked.append(candidates[i])
                if len(reranked) >= top_k:
                    break
            if reranked:
                return reranked
    except Exception:  # noqa: BLE001
        pass

    return candidates[:top_k]


class JMCAgenticRAG:
    """Orchestrates query rewriting, Gemini tool-calling over SQLite + Hybrid Vector Store, and logging."""

    def __init__(self, store: HybridVectorStore | None = None) -> None:
        structured_db.init_db()
        self.store = store or HybridVectorStore()

    def reload_index(self) -> None:
        self.store.load()

    def ask(
        self,
        user_query: str,
        chat_history: list[dict[str, str]] | None = None,
        api_key: str = "",
        model_name: str = "",
        enable_rerank: bool = True,
        enable_auto_learn: bool = True,
        log_to_db: bool = True,
    ) -> AgentResponse:
        t0 = time.perf_counter()
        key = config.get_api_key(api_key)
        active_model = model_name.strip() if model_name and model_name.strip() else config.GEMINI_CHAT_MODEL
        history = chat_history or []

        if not key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Add it to your .env file or enter it in the sidebar."
            )

        client = _make_client(key)
        candidate_models = _model_candidates(active_model)
        fast_model = config.GEMINI_FAST_MODEL

        # 1. Rewrite Tanglish/follow-up query + detect user language (uses fast lite model first)
        rewritten_query, detected_lang = _rewrite_query(client, user_query, history, model_name=fast_model)
        working_model = candidate_models[0]

        # Request-scoped state captured by agent tools
        tool_trace: list[dict[str, Any]] = []
        sources_map: dict[str, dict[str, Any]] = {}

        def _add_source(source: str, page: int | None, snippet: str, kind: str) -> None:
            k = f"{source}#p{page}" if page else source
            if k not in sources_map:
                sources_map[k] = {
                    "source": source,
                    "page": page,
                    "snippet": snippet[:240],
                    "kind": kind,
                }

        # 1b. Always prefetch Top-K Hybrid RAG chunks (Dense Gemini Embeddings + BM25 RRF)
        # so fast models never miss college facts on Tanglish/Tamil/slang queries!
        prefetched_candidates = self.store.search(
            query=rewritten_query,
            top_k=config.HYBRID_CANDIDATES if enable_rerank else config.FINAL_TOP_K,
            api_key=key,
        )
        if enable_rerank and len(prefetched_candidates) > config.FINAL_TOP_K:
            prefetched_docs = _rerank_chunks(
                client,
                rewritten_query,
                prefetched_candidates,
                top_k=config.FINAL_TOP_K,
                model_name=fast_model,
            )
        else:
            prefetched_docs = prefetched_candidates[: config.FINAL_TOP_K]

        prefetch_blocks: list[str] = []
        # Fast SQLite exact-fee prefetch whenever student asks about fees/tuition so large syllabus PDFs never dilute fee tables
        low_rq = f"{user_query} {rewritten_query}".lower()
        if any(k in low_rq for k in ("fee", "fees", "tuition", "cost", "kattanum", "amount")):
            fee_rows = structured_db.query_fees()
            if fee_rows:
                _add_source(
                    "structured/fees.csv (SQLite)",
                    None,
                    f"Loaded {len(fee_rows)} official JMC 2025-26 & 2026-27 annual fee rows.",
                    kind="sqlite",
                )
                fee_lines = [
                    f"- {f['course_name']} ({f['stream']}): 2026-27 = {f['fee_2026_27']} | 2025-26 = {f['fee_2025_26']} ({f['notes']})"
                    for f in fee_rows
                ]
                prefetch_blocks.append("[Source: structured/fees.csv (Official JMC Fee Table)]\n" + "\n".join(fee_lines))

        # Fast SQLite exact-syllabus prefetch whenever student asks about a degree's syllabus/subjects
        if any(k in low_rq for k in ("syllabus", "syllabi", "subject", "subjects", "curriculum", "paper", "semester")):
            prog_hints = [
                ("mca", "MCA"),
                ("bca", "BCA"),
                ("pgdca", "PGDCA"),
                ("data science", "Data Science"),
                ("m.sc. cs", "M.Sc. Computer Science"),
                ("msc cs", "M.Sc. Computer Science"),
                ("m.sc. it", "M.Sc. Information Technology"),
                ("msc it", "M.Sc. Information Technology"),
                ("b.sc. cs", "B.Sc. Computer Science"),
                ("bsc cs", "B.Sc. Computer Science"),
                ("computer science", "Computer Science"),
                ("b.com", "B.Com"),
                ("bcom", "B.Com"),
                ("m.com", "M.Com"),
                ("mcom", "M.Com"),
                ("bba", "BBA"),
                ("math", "Mathematics"),
                ("physics", "Physics"),
                ("chemistry", "Chemistry"),
                ("english", "English"),
                ("tamil", "Tamil"),
                ("arabic", "Arabic"),
            ]
            matched_prog = next((lbl for pat, lbl in prog_hints if pat in low_rq), None)
            sem_m = re.search(r"\b(?:sem(?:ester)?\s*([1-6])|([1-6])(?:st|nd|rd|th)\s*sem)", low_rq)
            matched_sem = (sem_m.group(1) or sem_m.group(2)) if sem_m else None
            if matched_prog:
                syl_rows = structured_db.query_syllabus(programme=matched_prog, semester=matched_sem)
                if syl_rows:
                    _add_source(
                        f"structured/syllabus_subjects.csv ({syl_rows[0]['source_pdf']})",
                        None,
                        f"Loaded {len(syl_rows)} official 2026-27 syllabus subjects for {matched_prog}.",
                        kind="sqlite",
                    )
                    syl_lines = [
                        f"- {s['programme']} | {s['semester']} | {s['course_code']} — {s['course_title']} (PDF p.{s['page']})"
                        for s in syl_rows[:45]
                    ]
                    prefetch_blocks.append(
                        f"[Source: Official 2026-2027 Syllabus Subject List ({syl_rows[0]['source_pdf']})]\n"
                        + "\n".join(syl_lines)
                    )

        for r in prefetched_docs:
            page = r.get("page")
            src = r.get("source", "unknown")
            _add_source(src, page, r.get("text", ""), kind="document")
            loc = f"{src} (Page {page})" if page else src
            prefetch_blocks.append(f"[Source: {loc}]\n{r['text'][:1100]}")
        prefetched_context = "\n\n---\n\n".join(prefetch_blocks) if prefetch_blocks else "(No pre-retrieved documents.)"
        base_trace_entry = {
            "tool": "hybrid_rag_prefetch",
            "args": {"query": rewritten_query},
            "hits": len(prefetched_docs),
        }
        base_sources_snapshot = dict(sources_map)

        # 2. Define request-scoped Agentic Tools (simple str params for strict OpenAPI schema safety)
        def search_college_documents(query: str, category: str = "") -> str:
            """Search Jamal Mohamed College documents, rules, circulars, FAQs, hostel, library, placements, and syllabus.

            Args:
                query: Clear English search query describing what to look up.
                category: Optional category filter (general, admissions, academics, campus, faqs, web_synced, uploads). Leave empty to search all categories.
            """
            candidates = self.store.search(
                query=query,
                top_k=config.HYBRID_CANDIDATES if enable_rerank else config.FINAL_TOP_K,
                category=category,
                api_key=key,
            )
            if enable_rerank and len(candidates) > config.FINAL_TOP_K:
                results = _rerank_chunks(
                    client,
                    query,
                    candidates,
                    top_k=config.FINAL_TOP_K,
                    model_name=fast_model,
                )
            else:
                results = candidates[: config.FINAL_TOP_K]

            tool_trace.append(
                {
                    "tool": "search_college_documents",
                    "args": {"query": query, "category": category},
                    "hits": len(results),
                }
            )
            if not results:
                return "No matching college documents found."

            blocks = []
            for r in results:
                page = r.get("page")
                src = r.get("source", "unknown")
                _add_source(src, page, r.get("text", ""), kind="document")
                loc = f"{src} (Page {page})" if page else src
                blocks.append(f"[Source: {loc}]\n{r['text']}")
            return "\n\n---\n\n".join(blocks)

        def lookup_jmc_programmes(
            level: str = "",
            stream: str = "",
            shift: str = "",
            gender: str = "",
            department: str = "",
            keyword: str = "",
        ) -> str:
            """Query the exact SQLite table of UG, PG, and Ph.D. programmes offered at Jamal Mohamed College.

            Args:
                level: UG, PG, or Ph.D. (leave empty for all).
                stream: Government Aided or Self-Financing (leave empty for all).
                shift: Shift-I or Shift-II (leave empty for all).
                gender: Men or Women (leave empty for all).
                department: Department name e.g. Computer Science, Commerce, Mathematics (leave empty for all).
                keyword: Specific degree or keyword e.g. MCA, MBA, BCA, Data Science (leave empty for all).
            """
            rows = structured_db.query_programmes(
                level=level or None,
                stream=stream or None,
                shift=shift or None,
                gender=gender or None,
                department=department or None,
                keyword=keyword or None,
            )
            tool_trace.append(
                {
                    "tool": "lookup_jmc_programmes",
                    "args": {
                        "level": level,
                        "stream": stream,
                        "shift": shift,
                        "gender": gender,
                        "department": department,
                        "keyword": keyword,
                    },
                    "hits": len(rows),
                }
            )
            if not rows:
                return "No matching programmes found in SQLite programmes table."

            _add_source(
                "structured/programmes.csv (SQLite)",
                None,
                f"Matched {len(rows)} JMC academic programmes.",
                kind="sqlite",
            )
            return json.dumps(rows, ensure_ascii=False)

        def lookup_jmc_fees(course_or_keyword: str = "", stream: str = "") -> str:
            """Query the exact SQLite table of JMC annual fee structures (2025-26 & 2026-27) for MCA, MBA, BCA, B.Sc., B.Com., BBA, M.Sc., M.Com., MSW, etc.

            Args:
                course_or_keyword: Course name or abbreviation e.g. MCA, MBA, BCA, B.Sc Computer Science, B.Com (leave empty for all).
                stream: Government Aided or Self-Financing (leave empty for all).
            """
            rows = structured_db.query_fees(
                course_or_keyword=course_or_keyword or None,
                stream=stream or None,
            )
            tool_trace.append(
                {
                    "tool": "lookup_jmc_fees",
                    "args": {"course_or_keyword": course_or_keyword, "stream": stream},
                    "hits": len(rows),
                }
            )
            if not rows:
                return "No matching fee entry found in SQLite fees table."

            _add_source(
                "structured/fees.csv (SQLite)",
                None,
                f"Matched {len(rows)} JMC annual fee structure rows.",
                kind="sqlite",
            )
            return json.dumps(rows, ensure_ascii=False)

        def lookup_jmc_scholarships(category: str = "", keyword: str = "") -> str:
            """Query the exact SQLite table of scholarships available at Jamal Mohamed College.

            Args:
                category: Community or category e.g. BC, MBC, SC, ST, Minority, PwD, Merit (leave empty for all).
                keyword: Any scholarship keyword e.g. hostel, central, post-matric (leave empty for all).
            """
            rows = structured_db.query_scholarships(
                category=category or None,
                keyword=keyword or None,
            )
            tool_trace.append(
                {
                    "tool": "lookup_jmc_scholarships",
                    "args": {"category": category, "keyword": keyword},
                    "hits": len(rows),
                }
            )
            if not rows:
                return "No matching scholarships found in SQLite scholarships table."

            _add_source(
                "structured/scholarships.csv (SQLite)",
                None,
                f"Matched {len(rows)} scholarship schemes.",
                kind="sqlite",
            )
            return json.dumps(rows, ensure_ascii=False)

        def lookup_jmc_contacts(unit_or_keyword: str = "") -> str:
            """Lookup official Jamal Mohamed College office, COE, hostel, library, and placement contact details.

            Args:
                unit_or_keyword: Office or unit name e.g. Principal, COE, Hostel, Library, Placement (leave empty for all).
            """
            rows = structured_db.query_contacts(unit_or_keyword=unit_or_keyword or None)
            tool_trace.append(
                {
                    "tool": "lookup_jmc_contacts",
                    "args": {"unit_or_keyword": unit_or_keyword},
                    "hits": len(rows),
                }
            )
            if not rows:
                return "No matching contacts found."

            _add_source(
                "structured/contacts.csv (SQLite)",
                None,
                f"Matched {len(rows)} official JMC contact entries.",
                kind="sqlite",
            )
            return json.dumps(rows, ensure_ascii=False)

        def lookup_jmc_calendar(
            iso_date: str = "",
            month: str = "",
            keyword: str = "",
        ) -> str:
            """Query the official day-by-day JMC 2026-2027 Academic Calendar (holidays, working days, working Saturdays, CIA/exam dates, fee deadlines, events).

            Args:
                iso_date: Exact date in YYYY-MM-DD format e.g. 2026-12-06 or 2026-12-09 (leave empty to search by month/keyword).
                month: Month name e.g. November, December, January, April (leave empty for all months).
                keyword: Search word e.g. Holiday, Fee, Christmas, Diwali, Reopens, CIA, Placement (leave empty for all).
            """
            rows = structured_db.query_calendar(
                iso_date=iso_date or None,
                month=month or None,
                keyword=keyword or None,
            )
            tool_trace.append(
                {
                    "tool": "lookup_jmc_calendar",
                    "args": {"iso_date": iso_date, "month": month, "keyword": keyword},
                    "hits": len(rows),
                }
            )
            if not rows:
                return "No matching calendar entry found in JMC Academic Calendar."

            _add_source(
                "structured/academic_calendar.csv (Official JMC Calendar PDF)",
                None,
                f"Matched {len(rows)} official JMC calendar day(s).",
                kind="sqlite",
            )
            return json.dumps(rows, ensure_ascii=False)

        def lookup_jmc_syllabus(programme: str = "", semester: str = "", keyword: str = "") -> str:
            """Query the official 2026-2027 JMC semester-by-semester subject & course code list for MCA, BCA, B.Sc CS, Data Science, M.Sc CS/IT, B.Com, M.Com, BBA, Maths, Physics, Chemistry, English, Tamil, Arabic.

            Args:
                programme: Programme name e.g. MCA, BCA, Data Science, B.Sc. Computer Science, B.Com, BBA (leave empty for all).
                semester: Semester number 1 to 6 e.g. '1' or 'Semester 2' (leave empty for all semesters).
                keyword: Subject keyword or course code e.g. Java, Python, Data Structures, 26MCA1CC01 (leave empty for all).
            """
            rows = structured_db.query_syllabus(
                programme=programme or None,
                semester=semester or None,
                keyword=keyword or None,
            )
            tool_trace.append(
                {
                    "tool": "lookup_jmc_syllabus",
                    "args": {"programme": programme, "semester": semester, "keyword": keyword},
                    "hits": len(rows),
                }
            )
            if not rows:
                return "No matching 2026-27 syllabus subject found in SQLite syllabus_subjects table."

            _add_source(
                f"structured/syllabus_subjects.csv ({rows[0]['source_pdf']})",
                None,
                f"Matched {len(rows)} official 2026-27 syllabus subjects.",
                kind="sqlite",
            )
            return json.dumps(rows, ensure_ascii=False)

        def lookup_jmc_bus_routes(stop_or_route: str = "", shift: str = "") -> str:
            """Lookup Jamal Mohamed College transport / bus routes by stop, area, route number, or shift.

            Args:
                stop_or_route: Area, stop name, or route number (leave empty for all).
                shift: Shift-I or Shift-II (leave empty for all).
            """
            rows = structured_db.query_bus_routes(
                stop_or_route=stop_or_route or None,
                shift=shift or None,
            )
            tool_trace.append(
                {
                    "tool": "lookup_jmc_bus_routes",
                    "args": {"stop_or_route": stop_or_route, "shift": shift},
                    "hits": len(rows),
                }
            )
            if not rows:
                return "No bus routes found."

            _add_source(
                "structured/bus_routes.csv (SQLite)",
                None,
                f"Matched {len(rows)} bus route entries.",
                kind="sqlite",
            )
            return json.dumps(rows, ensure_ascii=False)

        # 3. Compute live IST date/time & pull exact official JMC Calendar rows for today + next 10 days
        ist = timezone(timedelta(hours=5, minutes=30))
        now_ist = datetime.now(ist)
        today_iso = now_ist.strftime("%Y-%m-%d")
        end_iso = (now_ist + timedelta(days=10)).strftime("%Y-%m-%d")
        upcoming_cal = structured_db.query_calendar(start_date=today_iso, end_date=end_iso)

        if upcoming_cal:
            cal_lines = [
                f"- {c['iso_date']} ({c['day_of_week']}): {c['status']}"
                + (f" — {c['particulars']}" if c.get("particulars") else "")
                for c in upcoming_cal
            ]
            upcoming_block = "Official JMC 2026-2027 Calendar (Today + Next 10 Days):\n" + "\n".join(cal_lines)
        else:
            upcoming_days = ", ".join(
                (now_ist + timedelta(days=d)).strftime("%a %d %b %Y") for d in range(1, 8)
            )
            upcoming_block = f"Upcoming 7 Days: {upcoming_days}"

        live_clock_block = (
            f"Current India Time (IST): {now_ist.strftime('%A, %d %B %Y, %I:%M %p IST')}\n"
            f"{upcoming_block}"
        )

        # Build conversation prompt & strict grounding system instructions
        system_instruction = f"""You are the official AI Student Assistant for {config.COLLEGE_NAME}.

LIVE DATE & TIME CONTEXT:
{live_clock_block}

STRICT GROUNDING RULES:
1. Relevant college document excerpts are already provided under `Pre-Retrieved JMC Context`. Use them immediately when they answer the student's question!
2. Use the LIVE DATE & TIME CONTEXT above whenever students ask time-relative questions like "today", "tomorrow", "ippo open-aa", "next sunday clg eruka", or "when is the next working day":
   - Check the actual day of the week (e.g., if today or the asked date is Sunday, clearly state the exact date and that Sunday is a regular college holiday unless a special circular/exam is scheduled).
   - Also mention regular weekday shift timings (Shift-I: 8:30 AM - 1:30 PM, Shift-II: 2:00 PM - 6:25 PM) when relevant.
3. For structured/exact questions (listing UG/PG programmes, fee structures like MCA/MBA/BCA/B.Sc fees, specific dates/holidays/fee deadlines in any month, scholarships, contacts, or bus routes), ALWAYS call the matching SQLite tool (`lookup_jmc_calendar`, `lookup_jmc_fees`, `lookup_jmc_programmes`, `lookup_jmc_scholarships`, `lookup_jmc_contacts`, `lookup_jmc_bus_routes`). If you need different document passages, call `search_college_documents`.
4. Answer ONLY from facts present in `Pre-Retrieved JMC Context`, `LIVE DATE & TIME CONTEXT`, or returned by tools. NEVER fabricate fee amounts, specific exam dates, faculty names, or bus stops.
5. CLEAN USER-FACING TONE: NEVER mention internal file names (like `admissions_and_scholarships.md`) or placeholder tags like `[UPDATE HERE]` in your answer! Speak naturally like a friendly college helpdesk.
6. If the exact detail asked is truly not available in the knowledge base:
   - Politely tell the student that this specific detail isn't updated in the assistant yet.
   - Share official JMC contact ({config.COLLEGE_PHONE}, {config.COLLEGE_EMAIL}, {config.COLLEGE_WEBSITE}).
   - Append the exact marker `{UNANSWERED_TAG}` at the very end of your response so admins know what to add next.
7. LANGUAGE MATCHING: The student's detected language is **{detected_lang}**. Reply warmly, directly, and concisely in **{detected_lang}** (natural Tamil, Tanglish, or English—keeping official degree names, ₹ fee amounts, dates, timings, and contact info accurate).
"""

        # Build concise multi-turn context
        history_snippet = ""
        if history:
            recent_lines = [f"{m['role'].capitalize()}: {m['content'][:350]}" for m in history[-6:]]
            history_snippet = "Conversation so far:\n" + "\n".join(recent_lines) + "\n\n"

        user_prompt = (
            f"{history_snippet}"
            f"Pre-Retrieved JMC Context:\n{prefetched_context}\n\n"
            f"Student Question ({detected_lang}): {user_query}\n"
            f"Normalized Search Intent: {rewritten_query}"
        )

        gen_config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
            tools=[
                search_college_documents,
                lookup_jmc_syllabus,
                lookup_jmc_calendar,
                lookup_jmc_fees,
                lookup_jmc_programmes,
                lookup_jmc_scholarships,
                lookup_jmc_contacts,
                lookup_jmc_bus_routes,
            ],
        )

        # Use SDK-recommended Chat.send_message for Automatic Function Calling (AFC)
        # with automatic model fallback if a model returns 503/404/429 or drops connection.
        ordered_models = [working_model] + [m for m in candidate_models if m != working_model]
        response = None
        raw_answer = ""
        model_used = working_model
        last_exc: Exception | None = None
        for cand_model in ordered_models:
            try:
                tool_trace.clear()
                tool_trace.append(base_trace_entry)
                sources_map.clear()
                sources_map.update(base_sources_snapshot)
                attempt_client = _make_client(key)
                chat = attempt_client.chats.create(model=cand_model, config=gen_config)
                response = chat.send_message(user_prompt)
                raw_answer = (response.text or "").strip()

                # Guard against empty text when AFC stops on a function_call part
                if not raw_answer:
                    synth = attempt_client.models.generate_content(
                        model=cand_model,
                        contents=(
                            f"{user_prompt}\n\n"
                            "IMPORTANT: Do NOT call any tools. Write the final helpful, strictly grounded answer directly from the context above."
                        ),
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.2,
                        ),
                    )
                    raw_answer = (synth.text or "").strip()

                model_used = cand_model
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if _is_fallback_error(exc):
                    continue
                raise

        if response is None and last_exc is not None:
            raise last_exc

        answered = UNANSWERED_TAG not in raw_answer
        clean_answer = re.sub(r"\[\[UNANSWERED\]\]", "", raw_answer).strip()
        if not clean_answer:
            clean_answer = (
                f"Sorry, I couldn't generate an answer right now. Please check {config.COLLEGE_WEBSITE} "
                f"or contact JMC office at {config.COLLEGE_PHONE}."
            )
            answered = False

        # 4. Self-Learning Web Fallback: if missing from local data/, search live web, answer, and save to data/auto_learned/!
        auto_learned = False
        auto_learned_file = ""
        if not answered and enable_auto_learn:
            try:
                web_context, web_hits = web_learner.gather_web_evidence(rewritten_query, max_results=5, max_fetch=2)
                if web_context and web_hits:
                    learn_prompt = (
                        f"You are the AI Student Assistant for {config.COLLEGE_NAME}.\n"
                        "The student asked a question that was NOT in our local college database, so we searched the live web.\n"
                        "Examine the web search results carefully and return ONLY valid JSON with these 3 keys:\n"
                        '  - "found": true if the web results contain concrete, factual information about Jamal Mohamed College that directly answers the student\'s question; false otherwise.\n'
                        f'  - "student_answer": A clear, helpful answer written in **{detected_lang}** strictly grounded in the web results (if citing figures from education portals like collegedunia/collegebatch, politely add a 1-line note to verify latest official figures with JMC office / jmc.edu).\n'
                        '  - "knowledge_note": A clean, concise, factual English Markdown summary (bullet points with exact numbers/facts & caveats) to save permanently into our JMC knowledge base so future students get instant answers.\n\n'
                        f"Student Question ({detected_lang}): {user_query}\n"
                        f"Normalized Query: {rewritten_query}\n\n"
                        f"Live Web Evidence:\n{web_context}\n\n"
                        "Respond with raw JSON only."
                    )
                    learn_client = _make_client(key)
                    learn_resp = learn_client.models.generate_content(
                        model=model_used,
                        contents=learn_prompt,
                        config=types.GenerateContentConfig(
                            temperature=0.1,
                            response_mime_type="application/json",
                        ),
                    )
                    parsed = json.loads((learn_resp.text or "").strip())
                    if parsed.get("found") and parsed.get("student_answer") and parsed.get("knowledge_note"):
                        urls = [h["href"] for h in web_hits[:3] if h.get("href")]
                        saved_rel = web_learner.save_learned_knowledge(
                            user_query=user_query,
                            rewritten_query=rewritten_query,
                            knowledge_note=str(parsed["knowledge_note"]),
                            source_urls=urls,
                            store=self.store,
                            api_key=key,
                        )
                        clean_answer = str(parsed["student_answer"]).strip()
                        answered = True
                        auto_learned = True
                        auto_learned_file = saved_rel
                        sources_map.clear()
                        _add_source(saved_rel, None, str(parsed["knowledge_note"])[:240], kind="auto_learned")
                        for h in web_hits[:3]:
                            _add_source(h["href"], None, h.get("title", ""), kind="web")
                        tool_trace.append(
                            {
                                "tool": "web_auto_learn",
                                "args": {"query": rewritten_query, "saved_file": saved_rel},
                                "hits": len(web_hits),
                            }
                        )
            except Exception:  # noqa: BLE001
                pass

        latency_ms = int((time.perf_counter() - t0) * 1000)
        sources = list(sources_map.values())
        tools_used = [t["tool"] for t in tool_trace]

        log_id: int | None = None
        if log_to_db:
            log_id = structured_db.log_query(
                user_query=user_query,
                rewritten_query=rewritten_query,
                tools_used=tools_used,
                answered=answered,
                sources_count=len(sources),
                latency_ms=latency_ms,
                response_preview=clean_answer,
            )

        return AgentResponse(
            answer=clean_answer,
            rewritten_query=rewritten_query,
            detected_language=detected_lang,
            model_used=model_used,
            sources=sources,
            tool_trace=tool_trace,
            answered=answered,
            auto_learned=auto_learned,
            auto_learned_file=auto_learned_file,
            latency_ms=latency_ms,
            query_log_id=log_id,
        )
