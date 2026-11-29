"""Unified CLI ingestion script for the JMC Plan B Agentic RAG Chatbot.

Usage:
    .venv\\Scripts\\python.exe ingest.py              # Sync SQLite CSVs + build Hybrid index
    .venv\\Scripts\\python.exe ingest.py --scrape     # Also sync public pages from www.jmc.edu
    .venv\\Scripts\\python.exe ingest.py --no-ocr     # Skip Gemini Vision OCR for scanned PDFs
"""

from __future__ import annotations

import argparse
import sys

import config
import calendar_parser
import scraper
import structured_db
import syllabus_parser
from vector_store import HybridVectorStore


def run_ingestion(
    api_key: str = "",
    do_scrape: bool = False,
    enable_vision_ocr: bool = True,
    max_web_pages: int = 12,
    local_vectors: bool = False,
) -> dict:
    """Execute full Plan B ingestion: optional jmc.edu web sync + calendar/syllabus parse + SQLite CSV sync + FAISS index build."""
    key = "" if local_vectors else config.get_api_key(api_key)
    report: dict = {}

    if do_scrape:
        report["web_sync"] = scraper.sync_jmc_website(max_pages=max_web_pages)

    report["calendar_extract"] = calendar_parser.sync_calendar_pdfs_to_csv()
    report["syllabus_extract"] = syllabus_parser.sync_syllabus_pdfs_to_csv()
    report["sqlite_counts"] = structured_db.sync_structured_csvs()

    store = HybridVectorStore()
    report["vector_manifest"] = store.build_from_data_dir(
        api_key=key,
        enable_vision_ocr=enable_vision_ocr,
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build JMC Plan B SQLite + FAISS Hybrid Vector Index")
    parser.add_argument("--scrape", action="store_true", help="Sync public pages & linked PDFs from www.jmc.edu first")
    parser.add_argument("--max-pages", type=int, default=12, help="Max jmc.edu pages to sync")
    parser.add_argument("--no-ocr", action="store_true", help="Disable Gemini Vision OCR fallback")
    parser.add_argument("--local-vectors", action="store_true", help="Build instant local FAISS index without remote embedding API calls")
    args = parser.parse_args()

    key = "" if args.local_vectors else config.get_api_key()
    if not key:
        print(
            "[INFO] Building SQLite + instant local FAISS IndexFlatIP + BM25 Hybrid index "
            "(pass GEMINI_API_KEY without --local-vectors to use Gemini cloud embeddings)."
        )

    report = run_ingestion(
        api_key=key,
        do_scrape=args.scrape,
        enable_vision_ocr=not args.no_ocr,
        max_web_pages=args.max_pages,
        local_vectors=args.local_vectors,
    )

    if "web_sync" in report:
        ws = report["web_sync"]
        print(f"[Web Sync] Saved {len(ws['saved_files'])} pages from jmc.edu ({len(ws['failed'])} failed).")

    print("[SQLite Structured Tables]", report["sqlite_counts"])
    vm = report["vector_manifest"]
    print(
        f"[Hybrid Index] Files: {vm['files_indexed']} | Chunks: {vm['chunks_count']} | "
        f"Vision OCR Chunks: {vm['ocr_chunks']} | Dense Embeddings: {vm['has_embeddings']} ({vm['embed_model']})"
    )
    if vm.get("embedding_error"):
        print(f"[WARN] Embedding error: {vm['embedding_error']}", file=sys.stderr)
    if vm.get("errors"):
        print(f"[WARN] File parsing errors: {vm['errors']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
