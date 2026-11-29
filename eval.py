"""Automated Golden QA Evaluation Suite for JMC Plan B Agentic RAG Chatbot.

Covers:
1. SQLite Structured Exact Lookups (Programmes, 2026-27 Fees, 365-Day Calendar, Scholarships, Intercom Contacts)
2. FAISS (IndexFlatIP) + BM25 Hybrid Retrieval Hit-Rate
3. Live Gemini Agentic End-to-End Evaluation (Tanglish, Calendar, Fees & Anti-Hallucination Guardrail)

Usage:
    .venv\\Scripts\\python.exe eval.py
    .venv\\Scripts\\python.exe eval.py --e2e   # Also run live Gemini API end-to-end checks
"""

from __future__ import annotations

import argparse
from typing import Any

import config
import structured_db
from vector_store import HybridVectorStore

SQLITE_TESTS: list[dict[str, Any]] = [
    {
        "name": "Aided UG Men programmes lookup",
        "fn": lambda: structured_db.query_programmes(level="UG", stream="Aided", gender="Men"),
        "check": lambda rows: len(rows) >= 8 and any("B.Com." in r["programme_name"] for r in rows),
    },
    {
        "name": "Shift-II Women PG programmes lookup",
        "fn": lambda: structured_db.query_programmes(level="PG", shift="Shift-II", gender="Women"),
        "check": lambda rows: len(rows) >= 10 and all("Women" in r["gender"] for r in rows),
    },
    {
        "name": "MCA 2026-27 fee structure lookup (Aided & SF)",
        "fn": lambda: structured_db.query_fees(course_or_keyword="MCA"),
        "check": lambda rows: len(rows) >= 2
        and any("49,000" in r["fee_2026_27"] for r in rows)
        and any("60,000" in r["fee_2026_27"] for r in rows),
    },
    {
        "name": "Official 365-day calendar: Dec 5 Working Saturday & Dec 12 Holiday",
        "fn": lambda: structured_db.query_calendar(start_date="2026-12-05", end_date="2026-12-12"),
        "check": lambda rows: any(r["iso_date"] == "2026-12-05" and "Working Day" in r["status"] for r in rows)
        and any(r["iso_date"] == "2026-12-09" and "Fees" in r["particulars"] for r in rows)
        and any(r["iso_date"] == "2026-12-12" and "Holiday" in r["status"] for r in rows),
    },
    {
        "name": "Minority & BC/MBC scholarships lookup",
        "fn": lambda: structured_db.query_scholarships(keyword="Minority"),
        "check": lambda rows: len(rows) >= 1,
    },
    {
        "name": "Principal & COE official contact + Intercom lookup",
        "fn": lambda: structured_db.query_contacts(unit_or_keyword="Principal"),
        "check": lambda rows: len(rows) >= 1 and any("Jahir Hussain" in r["office_or_unit"] for r in rows),
    },
]

RETRIEVAL_TESTS: list[dict[str, Any]] = [
    {
        "name": "Shift-I & Shift-II timings",
        "query": "Shift-I and Shift-II college timings",
        "expected_terms": ["8:30", "2:00", "6:25"],
    },
    {
        "name": "NAAC Accreditation Grade & CGPA",
        "query": "NAAC accreditation grade CGPA Bharathidasan University",
        "expected_terms": ["A++", "3.69", "Bharathidasan"],
    },
    {
        "name": "Library working hours & late fine",
        "query": "General library opening timings loan period fine",
        "expected_terms": ["7:30", "8:00", "14 days"],
    },
    {
        "name": "CIA 25-mark evaluation & Even Sem exam dates",
        "query": "CIA marks distribution Even Semester exam dates April 2027",
        "expected_terms": ["25", "7.5", "Apr 2027"],
    },
    {
        "name": "MCA & MBA 2026-27 annual fee structure",
        "query": "MCA MBA Self-Financing Aided fee structure 2026 2027",
        "expected_terms": ["60,000", "49,000", "1,62,000"],
    },
    {
        "name": "Certificate / Bonafide / Scholarship Intercom sections",
        "query": "Bonafide certificate section scholarship section intercom number",
        "expected_terms": ["212", "210"],
    },
]

E2E_LLM_TESTS: list[dict[str, Any]] = [
    {
        "name": "Tanglish MCA 2026-27 fee query",
        "query": "ennaku mca fees structure venum",
        "must_contain_any": ["60,000", "49,000"],
        "expect_answered": True,
    },
    {
        "name": "Official Calendar: Dec 5 Working Saturday vs Dec 12 Holiday",
        "query": "december 5 saturday clg eruka? december 12 saturday epadi?",
        "must_contain_any": ["Working", "Day 11", "Holiday"],
        "expect_answered": True,
    },
    {
        "name": "Anti-hallucination guardrail: unpublished internal question",
        "query": "What is the exact Wi-Fi router admin password for JMC Lab 7?",
        "must_contain_any": ["jmc.edu", "2331135", "not", "illa", "office", "cannot", "available"],
        "expect_answered": False,
    },
]


def run_evaluation(api_key: str = "", run_e2e: bool = False) -> dict[str, Any]:
    """Run SQLite + FAISS/Hybrid retrieval evaluation, and optional live Gemini E2E evaluation."""
    structured_db.init_db()
    store = HybridVectorStore()
    key = config.get_api_key(api_key)

    results: list[dict[str, Any]] = []

    # 0. FAISS Vector Index Integrity Check
    faiss_ok = store.faiss_index is not None and store.faiss_index.ntotal == len(store.chunks) and len(store.chunks) > 0
    results.append(
        {
            "suite": "Vector Index (FAISS)",
            "test": "FAISS IndexFlatIP loaded & synced with chunks",
            "passed": faiss_ok,
            "details": (
                f"backend={store.manifest.get('vector_backend', 'unknown')} | "
                f"ntotal={store.faiss_index.ntotal if store.faiss_index is not None else 0}/{len(store.chunks)}"
            ),
        }
    )

    # 1. SQLite Exact Lookup Tests
    for test in SQLITE_TESTS:
        rows = test["fn"]()
        passed = bool(test["check"](rows))
        results.append(
            {
                "suite": "SQLite Structured",
                "test": test["name"],
                "passed": passed,
                "details": f"Returned {len(rows)} rows",
            }
        )

    # 2. Hybrid Retrieval Hit-Rate Tests
    for test in RETRIEVAL_TESTS:
        hits = store.search(test["query"], top_k=4, api_key=key)
        combined = " ".join(h["text"] for h in hits).lower()
        matched = [t for t in test["expected_terms"] if t.lower() in combined]
        passed = len(matched) == len(test["expected_terms"])
        top_src = hits[0]["source"] if hits else "none"
        results.append(
            {
                "suite": "Hybrid Retrieval",
                "test": test["name"],
                "passed": passed,
                "details": f"Matched {len(matched)}/{len(test['expected_terms'])} terms | Top source: {top_src}",
            }
        )

    # 3. Optional End-to-End Agentic LLM Tests
    if run_e2e and key:
        from agent_rag import JMCAgenticRAG

        engine = JMCAgenticRAG(store=store)
        for test in E2E_LLM_TESTS:
            resp = engine.ask(
                test["query"],
                api_key=key,
                enable_rerank=False,
                enable_auto_learn=False,
                log_to_db=False,
            )
            ans_lower = resp.answer.lower()
            term_ok = any(t.lower() in ans_lower for t in test["must_contain_any"])
            guardrail_ok = resp.answered == test["expect_answered"]
            passed = term_ok and guardrail_ok
            tools = ", ".join(t["tool"] for t in resp.tool_trace) or "none"
            results.append(
                {
                    "suite": "Agentic LLM E2E",
                    "test": test["name"],
                    "passed": passed,
                    "details": (
                        f"model={resp.model_used} | answered={resp.answered} (expected {test['expect_answered']}) | "
                        f"tools=[{tools}] | {resp.latency_ms}ms"
                    ),
                }
            )

    passed_count = sum(1 for r in results if r["passed"])
    total = len(results)
    score_pct = round((passed_count / total) * 100, 1) if total else 0.0

    return {
        "passed": passed_count,
        "total": total,
        "score_pct": score_pct,
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate JMC Plan B Agentic RAG system")
    parser.add_argument("--e2e", action="store_true", help="Also run live Gemini API end-to-end tests")
    args = parser.parse_args()

    summary = run_evaluation(run_e2e=args.e2e)
    print(f"\n=== JMC Agentic RAG Evaluation: {summary['passed']}/{summary['total']} ({summary['score_pct']}%) ===")
    for row in summary["results"]:
        icon = "PASS" if row["passed"] else "FAIL"
        print(f"  [{icon}] ({row['suite']}) {row['test']} -> {row['details']}")
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
