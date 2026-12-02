"""Self-Learning Web Fallback module for Jamal Mohamed College (Autonomous), Tiruchirappalli.

When a student asks a question not yet covered in local `data/`:
1. Searches live public web sources (free ddgs lite/yahoo/bing backends) scoped to Jamal Mohamed College.
2. Fetches top matching web pages (or official jmc.edu PDFs) for grounded evidence.
3. Persists verified newly learned knowledge into `data/auto_learned/*.md`, appends chunks directly
   into the live FAISS index (<0.1s), and logs into SQLite `auto_learned` for Admin review.
"""

from __future__ import annotations

import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup

import config
import structured_db
from document_loader import load_file_chunks
from vector_store import HybridVectorStore

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) JMC-Student-RAG-Assistant/1.0"
}
SEARCH_BACKENDS = ["lite", "yahoo", "bing"]


def _slugify(text: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return slug[:max_len] or "jmc_info"


def search_web_for_jmc(query: str, max_results: int = 3) -> list[dict[str, str]]:
    """Fast web search for JMC-specific information using free ddgs backends with tight timeout."""
    from ddgs import DDGS

    clean_q = query.strip()
    low = clean_q.lower()
    if "jamal" not in low and "jmc" not in low:
        scoped_query = f"Jamal Mohamed College Tiruchirappalli {clean_q}"
    else:
        scoped_query = clean_q

    results: list[dict[str, str]] = []
    deadline = time.perf_counter() + 5.5
    for backend in SEARCH_BACKENDS:
        if time.perf_counter() > deadline:
            break
        try:
            raw = list(DDGS(timeout=4).text(scoped_query, max_results=max_results, backend=backend))
            if raw:
                for item in raw:
                    href = str(item.get("href") or "").strip()
                    title = str(item.get("title") or "").strip()
                    body = str(item.get("body") or "").strip()
                    if href and (title or body):
                        results.append({"title": title, "href": href, "body": body})
                if results:
                    break
        except Exception:  # noqa: BLE001
            continue

    # Prioritize official jmc.edu links first
    results.sort(key=lambda r: (0 if "jmc.edu" in r["href"].lower() else 1))
    return results[:max_results]


def _fetch_page_excerpt(url: str, max_chars: int = 2000) -> str:
    """Politely fetch readable text from a web page (or first few pages of a jmc.edu PDF) with fast timeout."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=4.5)
        if resp.status_code != 200:
            return ""
        ctype = resp.headers.get("Content-Type", "").lower()

        if ("pdf" in ctype or url.lower().endswith(".pdf")) and len(resp.content) <= 5 * 1024 * 1024:
            import pymupdf

            doc = pymupdf.open(stream=resp.content, filetype="pdf")
            try:
                parts = [(doc[i].get_text("text") or "").strip() for i in range(min(3, len(doc)))]
                return "\n".join(p for p in parts if p)[:max_chars]
            finally:
                doc.close()

        if "text/html" not in ctype:
            return ""

        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "iframe", "svg", "nav", "footer", "header"]):
            tag.decompose()
        main = soup.find("main") or soup.find("article") or soup.body or soup
        lines = [" ".join(el.get_text(" ", strip=True).split()) for el in main.find_all(["h1", "h2", "h3", "p", "li", "tr"])]
        clean = "\n".join(ln for ln in lines if len(ln) >= 8)
        return clean[:max_chars]
    except Exception:  # noqa: BLE001
        return ""


def gather_web_evidence(query: str, max_results: int = 3, max_fetch: int = 1) -> tuple[str, list[dict[str, str]]]:
    """Search live web & fetch top page within a strict ~7s latency budget."""
    t0 = time.perf_counter()
    hits = search_web_for_jmc(query, max_results=max_results)
    if not hits:
        return "", []

    blocks: list[str] = []
    fetched = 0
    for idx, h in enumerate(hits, start=1):
        extra_text = ""
        if fetched < max_fetch and (time.perf_counter() - t0) < 6.0:
            extra_text = _fetch_page_excerpt(h["href"])
            if extra_text:
                fetched += 1
        block = (
            f"[Web Result {idx}]\n"
            f"Title: {h['title']}\n"
            f"URL: {h['href']}\n"
            f"Snippet: {h['body']}"
        )
        if extra_text:
            block += f"\nPage Excerpt:\n{extra_text}"
        blocks.append(block)

    return "\n\n---\n\n".join(blocks), hits


def save_learned_knowledge(
    user_query: str,
    rewritten_query: str,
    knowledge_note: str,
    source_urls: list[str],
    store: HybridVectorStore,
    api_key: str = "",
) -> str:
    """Write verified auto-learned knowledge to data/auto_learned/*.md, append to FAISS, and log to SQLite."""
    config.AUTO_LEARNED_DIR.mkdir(parents=True, exist_ok=True)
    ist = timezone(timedelta(hours=5, minutes=30))
    now_ist = datetime.now(ist)
    stamp = now_ist.strftime("%Y%m%d_%H%M%S")
    readable_time = now_ist.strftime("%d %b %Y, %I:%M %p IST")

    slug = _slugify(rewritten_query or user_query)
    filename = f"{stamp}_{slug}.md"
    out_path = config.AUTO_LEARNED_DIR / filename

    sources_md = "\n".join(f"- {u}" for u in source_urls) if source_urls else "- Live Web Search"
    content = (
        f"# {rewritten_query or user_query}\n\n"
        f"- **Auto-Learned From Live Web:** {readable_time}\n"
        f"- **Original Student Query:** {user_query}\n"
        f"- **Reference Sources:**\n{sources_md}\n\n"
        f"## Verified Information (Jamal Mohamed College, Tiruchirappalli)\n\n"
        f"{knowledge_note.strip()}\n"
    )
    out_path.write_text(content, encoding="utf-8")

    # Incrementally index into live FAISS + BM25 in <0.1s
    new_chunks = load_file_chunks(out_path, base_dir=config.DATA_DIR, api_key="", enable_vision_ocr=False)
    store.add_chunks_incremental(new_chunks, api_key=api_key)

    rel_path = out_path.relative_to(config.DATA_DIR).as_posix()
    structured_db.record_auto_learned(
        user_query=user_query,
        rewritten_query=rewritten_query,
        saved_file=rel_path,
        source_urls=source_urls,
        summary_preview=knowledge_note,
    )
    return rel_path
