"""Fast Self-Learning Agentic RAG Engine for Jamal Mohamed College (Autonomous), Tiruchirappalli.

Performance-optimized for Render Free Tier (0.1 vCPU) & instant UX:
1. Sub-millisecond local Tanglish / Tamil / English Query Normalizer & Language Detector (saves 2-4s LLM call!)
2. Instant All-Table SQLite Prefetch (365-day Calendar, 473 Syllabus Subjects, Fees, Programmes, Scholarships, Contacts)
   + FAISS IndexFlatIP & Inverted-Index BM25 Hybrid RRF (< 5ms local retrieval!)
3. Single-turn Gemini Flash generation with live word-by-word streaming (`ask_stream`) & Auto-Fallback model chain
4. Self-Learning Web Fallback (`web_learner.py`) when local data doesn't cover a question -> auto-saves to
   `data/auto_learned/` & appends live to FAISS in <0.1s!
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from google import genai
from google.genai import types

import config
import structured_db
import web_learner
from vector_store import HybridVectorStore

UNANSWERED_TAG = "[[UNANSWERED]]"

TANGLISH_MARKERS = {
    "enna", "eppo", "epadi", "eppadi", "evlo", "eruka", "eruku", "iruka", "irukka", "irukku",
    "sollu", "sollunga", "venum", "vendam", "clg", "naalaikku", "innikki", "innaiku", "kattanum",
    "yaaru", "enga", "panna", "pannanum", "pathina", "pathi", "bro", "machan", "la", "ku",
    "adhuku", "athuku", "ennaku", "enaku", "vanakkam", "irundha", "iruntha", "theriyuma", "kudunga",
}

ABBREV_EXPANSIONS: list[tuple[str, str]] = [
    (r"\bclg\b", "college"),
    (r"\bsem\b", "semester"),
    (r"\bsf\b", "Self-Financing"),
    (r"\bshift\s*1\b", "Shift-I Men"),
    (r"\bshift\s*2\b", "Shift-II Women"),
    (r"\bcoe\b", "Controller of Examinations COE"),
    (r"\bnaalaikku\b", "tomorrow"),
    (r"\binnikki\b|\binnaiku\b", "today"),
    (r"\beruka\b|\biruka\b|\birukka\b", "working day holiday open"),
    (r"\beppo\b", "date time schedule"),
    (r"\bevlo\b", "fee amount"),
    (r"\byaaru\b", "name contact"),
    (r"\bkattanum\b|\bkatturathuku\b", "payment fee last date"),
]

MONTH_NAMES = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]

PROG_HINTS: list[tuple[str, str]] = [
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
            "404", "NOT_FOUND", "503", "UNAVAILABLE", "504", "DEADLINE_EXCEEDED",
            "429", "RESOURCE_EXHAUSTED", "RemoteProtocolError", "Server disconnected",
            "ReadTimeout", "ConnectTimeout", "ConnectError", "Timeout",
        )
    )


def _model_candidates(preferred: str) -> list[str]:
    base = preferred.strip() if preferred and preferred.strip() else config.GEMINI_CHAT_MODEL
    return [base] + [m for m in config.CHAT_FALLBACK_MODELS if m != base]


_CLIENT_CACHE: dict[str, genai.Client] = {}


def _make_client(api_key: str, fresh: bool = False) -> genai.Client:
    """Reuse a keep-alive HTTPX/TLS client per API key to eliminate handshake latency on every turn."""
    if not fresh and api_key in _CLIENT_CACHE:
        return _CLIENT_CACHE[api_key]
    opts = types.HttpOptions(
        timeout=config.API_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(attempts=1),
    )
    client = genai.Client(api_key=api_key, http_options=opts)
    _CLIENT_CACHE[api_key] = client
    return client


def _fast_local_normalize(user_query: str, chat_history: list[dict[str, str]]) -> tuple[str, str]:
    """Zero-latency (<0.1ms) language detector & Tanglish/slang query expander."""
    text = user_query.strip()
    if re.search(r"[\u0B80-\u0BFF]", text):
        lang = "Tamil"
    else:
        words = set(re.findall(r"[a-zA-Z]+", text.lower()))
        lang = "Tanglish" if (words & TANGLISH_MARKERS) else "English"

    expanded = text
    for pattern, repl in ABBREV_EXPANSIONS:
        expanded = re.sub(pattern, repl, expanded, flags=re.IGNORECASE)

    # Carry forward topic from previous user question if current message is a short follow-up (<=4 words)
    if len(text.split()) <= 4 and chat_history:
        for prev in reversed(chat_history):
            if prev.get("role") == "user":
                prev_txt = prev.get("content", "").strip()
                if prev_txt and prev_txt.lower() != text.lower():
                    expanded = f"{expanded} ({prev_txt[:100]})"
                break

    return expanded.strip(), lang


def _rerank_chunks(
    client: genai.Client,
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int = config.FINAL_TOP_K,
    model_name: str = config.GEMINI_FAST_MODEL,
) -> list[dict[str, Any]]:
    """Optional lightweight LLM listwise reranker over hybrid search candidates."""
    if len(candidates) <= top_k:
        return candidates

    numbered = [
        f"[{idx}] ({ch['source']}) {ch['text'][:400].replace(chr(10), ' ')}"
        for idx, ch in enumerate(candidates)
    ]
    prompt = (
        f"Query: {query}\n\n"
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
            reranked, seen = [], set()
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
    """Fast Dual-Engine (SQLite + FAISS/BM25 Hybrid) Self-Learning RAG with streaming support."""

    def __init__(self, store: HybridVectorStore | None = None) -> None:
        structured_db.init_db()
        self.store = store or HybridVectorStore()

    def reload_index(self) -> None:
        self.store.load()

    def _prepare_context(
        self,
        user_query: str,
        chat_history: list[dict[str, str]],
        key: str,
        enable_rerank: bool,
    ) -> dict[str, Any]:
        """Run all fast local SQLite lookups + FAISS/BM25 hybrid search in <5ms."""
        rewritten_query, detected_lang = _fast_local_normalize(user_query, chat_history)
        low_rq = f"{user_query} {rewritten_query}".lower()

        tool_trace: list[dict[str, Any]] = []
        sources_map: dict[str, dict[str, Any]] = {}
        context_blocks: list[str] = []

        def _add_source(source: str, page: int | None, snippet: str, kind: str) -> None:
            k = f"{source}#p{page}" if page else source
            if k not in sources_map:
                sources_map[k] = {
                    "source": source,
                    "page": page,
                    "snippet": snippet[:220],
                    "kind": kind,
                }

        # 1. Live IST Clock + Official 365-Day Calendar (Today + Next 10 Days + any queried month!)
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
            upcoming_days = ", ".join((now_ist + timedelta(days=d)).strftime("%a %d %b %Y") for d in range(1, 8))
            upcoming_block = f"Upcoming 7 Days: {upcoming_days}"

        live_clock_block = (
            f"Current India Time (IST): {now_ist.strftime('%A, %d %B %Y, %I:%M %p IST')}\n"
            f"{upcoming_block}"
        )

        # Extra calendar lookup if user asks about a specific month, weekly day orders, or festival/holiday/deadline
        mentioned_months = [m for m in MONTH_NAMES if m in low_rq]
        if mentioned_months or any(k in low_rq for k in ("holiday", "christmas", "diwali", "reopen", "last date", "working day", "day order", "weekly", "this week", "saturday", "sunday", "cia", "exam date")):
            cal_rows = []
            if mentioned_months:
                for m in mentioned_months[:2]:
                    cal_rows.extend(structured_db.query_calendar(month=m))
            elif any(k in low_rq for k in ("day order", "weekly", "this week")) and upcoming_cal:
                cal_rows.extend(upcoming_cal)
            else:
                for kw in ("Holiday", "Fees", "CIA", "Reopens"):
                    if kw.lower() in low_rq or "last date" in low_rq or "holiday" in low_rq:
                        cal_rows.extend(structured_db.query_calendar(keyword=kw))
            if cal_rows:
                seen_dates = set()
                dedup_cal = []
                for r in cal_rows:
                    if r["iso_date"] not in seen_dates:
                        seen_dates.add(r["iso_date"])
                        dedup_cal.append(r)
                _add_source("structured/academic_calendar.csv (Official JMC Calendar)", None, f"{len(dedup_cal)} calendar day(s)", "sqlite")
                tool_trace.append({"tool": "sqlite_calendar", "args": {"months": mentioned_months}, "hits": len(dedup_cal)})
                lines = [
                    f"- {c['iso_date']} ({c['day_of_week']}): {c['status']}" + (f" — {c['particulars']}" if c.get("particulars") else "")
                    for c in dedup_cal[:35]
                ]
                context_blocks.append("[Source: Official 2026-2027 JMC Academic Calendar]\n" + "\n".join(lines))

        # 2. Exact Fee Structure Prefetch
        if any(k in low_rq for k in ("fee", "fees", "tuition", "cost", "amount", "payment")):
            fee_rows = structured_db.query_fees()
            if fee_rows:
                _add_source("structured/fees.csv (SQLite)", None, f"{len(fee_rows)} annual fee rows", "sqlite")
                tool_trace.append({"tool": "sqlite_fees", "args": {}, "hits": len(fee_rows)})
                fee_lines = [
                    f"- {f['course_name']} ({f['stream']}): 2026-27 = {f['fee_2026_27']} | 2025-26 = {f['fee_2025_26']} ({f['notes']})"
                    for f in fee_rows
                ]
                context_blocks.append("[Source: Official JMC 2025-26 & 2026-27 Fee Table]\n" + "\n".join(fee_lines))

        is_timetable_query = any(
            k in low_rq for k in ("time table", "timetable", "gt-even", "gt-odd", "class timing", "class schedule")
        )

        # 3. Exact 2026-27 Syllabus Subjects Prefetch (skip when user specifically asks for a class timetable)
        if (not is_timetable_query) and any(k in low_rq for k in ("syllabus", "syllabi", "subject", "subjects", "curriculum", "paper", "semester")):
            matched_prog = next((lbl for pat, lbl in PROG_HINTS if pat in low_rq), None)
            sem_m = re.search(r"\b(?:sem(?:ester)?\s*([1-6])|([1-6])(?:st|nd|rd|th)\s*sem)", low_rq)
            matched_sem = (sem_m.group(1) or sem_m.group(2)) if sem_m else None
            if matched_prog:
                syl_rows = structured_db.query_syllabus(programme=matched_prog, semester=matched_sem)
                if syl_rows:
                    _add_source(f"structured/syllabus_subjects.csv ({syl_rows[0]['source_pdf']})", None, f"{len(syl_rows)} subjects", "sqlite")
                    tool_trace.append({"tool": "sqlite_syllabus", "args": {"programme": matched_prog, "semester": matched_sem}, "hits": len(syl_rows)})
                    syl_lines = [
                        f"- {s['programme']} | {s['semester']} | {s['course_code']} — {s['course_title']} (p.{s['page']})"
                        for s in syl_rows[:45]
                    ]
                    context_blocks.append(f"[Source: Official 2026-27 Syllabus Subject List ({syl_rows[0]['source_pdf']})]\n" + "\n".join(syl_lines))

        # 4. Exact Programmes List Prefetch (skip when user specifically asks for a class timetable)
        if (not is_timetable_query) and any(k in low_rq for k in ("course", "courses", "programme", "programmes", "degree", "ug ", "pg ", "shift-i", "shift-ii", "aided", "self-financing", "women", "men", "phd", "ph.d")):
            lvl = "PG" if re.search(r"\bpg\b|post\s*grad|m\.sc|m\.com|m\.a\.|mca|mba|msw", low_rq) else ("UG" if re.search(r"\bug\b|under\s*grad|b\.sc|b\.com|b\.a\.|bca|bba", low_rq) else None)
            gen = "Women" if any(w in low_rq for w in ("women", "girl", "female", "shift-ii", "shift 2")) else ("Men" if any(w in low_rq for w in ("men", "boy", "male", "shift-i", "shift 1")) else None)
            strm = "Aided" if "aided" in low_rq else ("Self-Financing" if "self-financing" in low_rq or "self finance" in low_rq else None)
            prog_rows = structured_db.query_programmes(level=lvl, gender=gen, stream=strm)
            if prog_rows:
                _add_source("structured/programmes.csv (SQLite)", None, f"{len(prog_rows)} programmes", "sqlite")
                tool_trace.append({"tool": "sqlite_programmes", "args": {"level": lvl, "gender": gen, "stream": strm}, "hits": len(prog_rows)})
                p_lines = [f"- {p['programme_name']} ({p['level']}, {p['stream']}, {p['shift']}, {p['gender']})" for p in prog_rows[:35]]
                context_blocks.append("[Source: Official JMC Programmes Offered]\n" + "\n".join(p_lines))

        # 5. Exact Scholarships Prefetch
        if any(k in low_rq for k in ("scholar", "bc", "mbc", "dnc", "sc/st", "minority", "nsp", "concession")):
            sch_rows = structured_db.query_scholarships()
            if sch_rows:
                _add_source("structured/scholarships.csv (SQLite)", None, f"{len(sch_rows)} scholarships", "sqlite")
                tool_trace.append({"tool": "sqlite_scholarships", "args": {}, "hits": len(sch_rows)})
                s_lines = [f"- {s['scholarship_name']} ({s['category']} — {s['eligible_stream']}): {s['details']}" for s in sch_rows]
                context_blocks.append("[Source: Official JMC Scholarships]\n" + "\n".join(s_lines))

        # 6. Exact Contacts & Intercom Prefetch
        if any(k in low_rq for k in ("contact", "phone", "number", "email", "address", "principal", "secretary", "coe", "intercom", "office", "bonafide", "tc", "certificate", "warden")):
            c_rows = structured_db.query_contacts()
            if c_rows:
                _add_source("structured/contacts.csv (SQLite)", None, f"{len(c_rows)} official contacts", "sqlite")
                tool_trace.append({"tool": "sqlite_contacts", "args": {}, "hits": len(c_rows)})
                c_lines = [f"- {c['office_or_unit']} | Phone: {c['phone']} | Email: {c['email']} | {c['notes']}" for c in c_rows]
                context_blocks.append("[Source: Official JMC Contacts & Intercom Directory]\n" + "\n".join(c_lines))

        # 7. FAISS (IndexFlatIP) + Inverted-Index BM25 Hybrid Search (< 30ms!)
        # Always pass top document chunks (never starve uploaded docs); expand char cap automatically for Markdown tables
        doc_limit = 3 if is_timetable_query else config.FINAL_TOP_K

        candidates = self.store.search(
            query=rewritten_query,
            top_k=config.HYBRID_CANDIDATES if enable_rerank else doc_limit,
            api_key=key,
        )
        if enable_rerank and len(candidates) > config.FINAL_TOP_K:
            rerank_client = _make_client(key)
            top_docs = _rerank_chunks(rerank_client, rewritten_query, candidates, top_k=config.FINAL_TOP_K)
        else:
            top_docs = candidates[:doc_limit]

        tool_trace.append({"tool": "faiss_bm25_hybrid", "args": {"query": rewritten_query[:80]}, "hits": len(top_docs)})
        for r in top_docs:
            page = r.get("page")
            src = r.get("source", "unknown")
            chunk_txt = r.get("text", "")
            _add_source(src, page, chunk_txt, "document")
            loc = f"{src} (Page {page})" if page else src
            # General table-aware cap: preserve full Markdown tables (timetables, fees, schedules) intact!
            cap = 2800 if ("| --- |" in chunk_txt) else 1350
            context_blocks.append(f"[Source: {loc}]\n{chunk_txt[:cap]}")

        full_context = "\n\n---\n\n".join(context_blocks) if context_blocks else "(No matching local context.)"

        system_instruction = f"""You are the official AI Assistant for all Students and Staff of {config.COLLEGE_NAME} (covering all UG/PG/Research programmes across Aided Shift-I and Self-Financing Shift-II, academic calendar & day orders, syllabi, scholarships, and staff/office contacts).

LIVE DATE & TIME CONTEXT:
{live_clock_block}

STRICT GROUNDING RULES:
1. Answer directly and accurately ONLY from facts present in `JMC Knowledge Context` or `LIVE DATE & TIME CONTEXT`.
2. For time-relative questions ("today", "tomorrow", "this week", "weekly day orders", "next sunday", "Dec 5 saturday", "ippo open-aa"), check the exact dates in `LIVE DATE & TIME CONTEXT` and the 2026-2027 calendar rows!
3. NEVER fabricate fee amounts, specific dates, faculty names, passwords, or rules not present in the provided context.
4. CLEAN USER-FACING TONE: NEVER mention internal file names (like `admissions_and_scholarships.md`) or placeholder tags like `[UPDATE HERE]` in your reply.
5. If the exact detail asked is NOT present in the provided context:
   - Politely say that this exact detail is not yet available in the college database.
   - Share official JMC contact ({config.COLLEGE_PHONE}, {config.COLLEGE_EMAIL}, {config.COLLEGE_WEBSITE}).
   - Append the exact marker `{UNANSWERED_TAG}` at the very end of your response.
6. LANGUAGE MATCHING: The user's language is **{detected_lang}**. Reply warmly, concisely, and clearly in **{detected_lang}** (natural Tamil, Tanglish, or English—keeping official degree names, ₹ fee amounts, course codes, dates, and contacts exact).
"""

        history_snippet = ""
        if chat_history:
            recent_lines = [f"{m['role'].capitalize()}: {m['content'][:280]}" for m in chat_history[-4:]]
            history_snippet = "Recent conversation:\n" + "\n".join(recent_lines) + "\n\n"

        user_prompt = (
            f"{history_snippet}"
            f"JMC Knowledge Context:\n{full_context}\n\n"
            f"Student Question ({detected_lang}): {user_query}"
        )

        return {
            "rewritten_query": rewritten_query,
            "detected_lang": detected_lang,
            "system_instruction": system_instruction,
            "user_prompt": user_prompt,
            "tool_trace": tool_trace,
            "sources_map": sources_map,
        }

    def _run_auto_learn(
        self,
        key: str,
        model_used: str,
        user_query: str,
        rewritten_query: str,
        detected_lang: str,
        sources_map: dict[str, dict[str, Any]],
        tool_trace: list[dict[str, Any]],
    ) -> tuple[bool, str, str]:
        """Search live web for missing JMC info, verify, save to data/auto_learned/ + live FAISS."""
        try:
            web_context, web_hits = web_learner.gather_web_evidence(rewritten_query, max_results=3, max_fetch=1)
            if not (web_context and web_hits):
                return False, "", ""

            learn_prompt = (
                f"You are the AI Assistant for Students & Staff of {config.COLLEGE_NAME}.\n"
                "The user asked a question NOT in our local database, so we searched the live web.\n"
                "Examine the web results carefully and return ONLY valid JSON with these 3 keys:\n"
                '  - "found": true if the web results contain concrete factual information about Jamal Mohamed College that directly answers the question; false otherwise.\n'
                f'  - "student_answer": A clear, helpful answer written in **{detected_lang}** strictly grounded in the web results (if citing third-party portals like collegedunia/shiksha, add a brief 1-line note to verify latest official details with JMC office / jmc.edu).\n'
                '  - "knowledge_note": A concise factual English Markdown summary to save permanently into our JMC knowledge base.\n\n'
                f"User Question ({detected_lang}): {user_query}\n"
                f"Normalized Query: {rewritten_query}\n\n"
                f"Live Web Evidence:\n{web_context}\n\n"
                "Respond with raw JSON only."
            )
            learn_client = _make_client(key)
            try:
                learn_resp = learn_client.models.generate_content(
                    model=model_used,
                    contents=learn_prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                        response_mime_type="application/json",
                        thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
                    ),
                )
            except Exception:  # noqa: BLE001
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
                sources_map.clear()
                sources_map[saved_rel] = {
                    "source": saved_rel,
                    "page": None,
                    "snippet": str(parsed["knowledge_note"])[:220],
                    "kind": "auto_learned",
                }
                for h in web_hits[:3]:
                    sources_map[h["href"]] = {
                        "source": h["href"],
                        "page": None,
                        "snippet": h.get("title", ""),
                        "kind": "web",
                    }
                tool_trace.append(
                    {
                        "tool": "web_auto_learn",
                        "args": {"query": rewritten_query, "saved_file": saved_rel},
                        "hits": len(web_hits),
                    }
                )
                return True, str(parsed["student_answer"]).strip(), saved_rel
        except Exception:  # noqa: BLE001
            pass
        return False, "", ""

    def ask(
        self,
        user_query: str,
        chat_history: list[dict[str, str]] | None = None,
        api_key: str = "",
        model_name: str = "",
        enable_rerank: bool = False,
        enable_auto_learn: bool = True,
        log_to_db: bool = True,
        on_token: Callable[[str], None] | None = None,
    ) -> AgentResponse:
        """Fast single-turn grounded RAG answer (supports optional live token callback for streaming UI!)."""
        t0 = time.perf_counter()
        key = config.get_api_key(api_key)
        if not key:
            raise ValueError("GEMINI_API_KEY is missing. Add it to .env or Render Environment Variables.")

        history = chat_history or []
        prep = self._prepare_context(user_query, history, key, enable_rerank)
        candidate_models = _model_candidates(model_name)

        gen_config_fast = types.GenerateContentConfig(
            system_instruction=prep["system_instruction"],
            temperature=0.2,
            thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
        )
        gen_config_plain = types.GenerateContentConfig(
            system_instruction=prep["system_instruction"],
            temperature=0.2,
        )

        raw_answer = ""
        model_used = candidate_models[0]
        last_exc: Exception | None = None

        for cand_model in candidate_models:
            for active_cfg in (gen_config_fast, gen_config_plain):
                try:
                    client = _make_client(key)
                    if on_token is not None:
                        pieces: list[str] = []
                        stream = client.models.generate_content_stream(
                            model=cand_model,
                            contents=prep["user_prompt"],
                            config=active_cfg,
                        )
                        for chunk in stream:
                            delta = chunk.text or ""
                            if delta:
                                pieces.append(delta)
                                clean_delta = delta.replace(UNANSWERED_TAG, "").replace("[[UNANSWERED", "").replace("]]", "")
                                if clean_delta:
                                    on_token(clean_delta)
                        raw_answer = "".join(pieces).strip()
                    else:
                        resp = client.models.generate_content(
                            model=cand_model,
                            contents=prep["user_prompt"],
                            config=active_cfg,
                        )
                        raw_answer = (resp.text or "").strip()

                    model_used = cand_model
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    err_s = str(exc)
                    if "RemoteProtocolError" in f"{type(exc).__name__}: {err_s}" or "Server disconnected" in err_s:
                        _make_client(key, fresh=True)
                    if active_cfg is gen_config_fast and ("400" in err_s or "INVALID_ARGUMENT" in err_s):
                        continue
                    if _is_fallback_error(exc):
                        break
                    raise
            if raw_answer:
                break

        if not raw_answer and last_exc is not None:
            raise last_exc

        answered = UNANSWERED_TAG not in raw_answer
        clean_answer = re.sub(r"\[\[UNANSWERED\]\]", "", raw_answer).strip()
        if not clean_answer:
            clean_answer = (
                f"Sorry, I couldn't generate an answer right now. Please check {config.COLLEGE_WEBSITE} "
                f"or contact JMC office at {config.COLLEGE_PHONE}."
            )
            answered = False

        auto_learned = False
        auto_learned_file = ""
        if not answered and enable_auto_learn:
            ok, web_ans, saved_rel = self._run_auto_learn(
                key=key,
                model_used=model_used,
                user_query=user_query,
                rewritten_query=prep["rewritten_query"],
                detected_lang=prep["detected_lang"],
                sources_map=prep["sources_map"],
                tool_trace=prep["tool_trace"],
            )
            if ok:
                clean_answer = web_ans
                answered = True
                auto_learned = True
                auto_learned_file = saved_rel

        latency_ms = int((time.perf_counter() - t0) * 1000)
        sources = list(prep["sources_map"].values())
        tools_used = [t["tool"] for t in prep["tool_trace"]]

        log_id: int | None = None
        if log_to_db:
            log_id = structured_db.log_query(
                user_query=user_query,
                rewritten_query=prep["rewritten_query"],
                tools_used=tools_used,
                answered=answered,
                sources_count=len(sources),
                latency_ms=latency_ms,
                response_preview=clean_answer,
            )

        return AgentResponse(
            answer=clean_answer,
            rewritten_query=prep["rewritten_query"],
            detected_language=prep["detected_lang"],
            model_used=model_used,
            sources=sources,
            tool_trace=prep["tool_trace"],
            answered=answered,
            auto_learned=auto_learned,
            auto_learned_file=auto_learned_file,
            latency_ms=latency_ms,
            query_log_id=log_id,
        )

    def simplify_answer(self, question: str, answer: str, api_key: str = "") -> str:
        """Create a crisp 3-5 bullet Tanglish summary preserving exact fees, dates, codes, and numbers."""
        key = config.get_api_key(api_key)
        if not key:
            raise ValueError("GEMINI_API_KEY is missing.")
        prompt = (
            "Rewrite the following Jamal Mohamed College assistant reply into a super crisp, friendly "
            "Tanglish (Tamil written in English letters) summary in 3-5 short lines or bullet points.\n"
            "STRICT RULES:\n"
            "- Keep EVERY exact number, ₹ fee amount, course code, intercom number, and date unchanged.\n"
            "- Never invent new facts not present in the original reply.\n\n"
            f"Original Question: {question[:300]}\n\n"
            f"Original Answer:\n{answer[:2400]}\n\n"
            "Short Tanglish Summary:"
        )
        cfg_fast = types.GenerateContentConfig(
            temperature=0.15,
            thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
        )
        cfg_plain = types.GenerateContentConfig(temperature=0.15)
        last_exc: Exception | None = None
        for cand_model in _model_candidates(config.GEMINI_FAST_MODEL):
            for cfg in (cfg_fast, cfg_plain):
                try:
                    client = _make_client(key)
                    resp = client.models.generate_content(
                        model=cand_model,
                        contents=prompt,
                        config=cfg,
                    )
                    out = (resp.text or "").strip()
                    if out:
                        return out
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if cfg is cfg_fast and ("400" in str(exc) or "INVALID_ARGUMENT" in str(exc)):
                        continue
                    if _is_fallback_error(exc):
                        break
                    raise
        if last_exc:
            raise last_exc
        return answer
