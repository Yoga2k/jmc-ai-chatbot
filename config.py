"""Central configuration for the JMC Plan B Advanced Agentic RAG Chatbot."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Directories
DATA_DIR = BASE_DIR / "data"
STRUCTURED_DIR = DATA_DIR / "structured"
WEB_SYNCED_DIR = DATA_DIR / "web_synced"
AUTO_LEARNED_DIR = DATA_DIR / "auto_learned"
UPLOADS_DIR = DATA_DIR / "uploads"
STORAGE_DIR = BASE_DIR / "storage"
STATIC_DIR = BASE_DIR / "static"
ASSETS_DIR = BASE_DIR / "assets"

# Persistence paths
SQLITE_DB_PATH = STORAGE_DIR / "jmc_structured.db"
FAISS_INDEX_PATH = STORAGE_DIR / "faiss.index"
VECTOR_INDEX_PATH = STORAGE_DIR / "vector_index.npz"
CHUNKS_METADATA_PATH = STORAGE_DIR / "chunks.json"
MANIFEST_PATH = STORAGE_DIR / "index_manifest.json"

# Ensure key folders exist
for _dir in (DATA_DIR, STRUCTURED_DIR, AUTO_LEARNED_DIR, UPLOADS_DIR, STORAGE_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Gemini configuration
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
GEMINI_FAST_MODEL = os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")
CHAT_FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
]
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
EMBED_FALLBACK_MODELS = ["gemini-embedding-001", "gemini-embedding-2"]
EMBED_DIMENSIONS = int(os.getenv("EMBED_DIMENSIONS", "768"))
API_TIMEOUT_MS = int(os.getenv("API_TIMEOUT_MS", "45000"))

# Chunking & retrieval parameters
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
HYBRID_CANDIDATES = 10
FINAL_TOP_K = 4
MIN_PDF_TEXT_CHARS_PER_PAGE = 60  # Below this triggers Gemini Vision OCR fallback

# College metadata
COLLEGE_NAME = "Jamal Mohamed College (Autonomous), Tiruchirappalli"
COLLEGE_WEBSITE = "https://www.jmc.edu"
COLLEGE_PHONE = "(0431) 2331135 / +91 8903151035"
COLLEGE_EMAIL = "princi@jmc.edu"

# Admin panel PIN (override via ADMIN_PIN in .env or Render Environment Variables)
ADMIN_PIN = os.getenv("ADMIN_PIN", "1951").strip() or "1951"


def get_api_key(override: str | None = None) -> str:
    """Return Gemini API key from explicit override or environment."""
    if override and override.strip():
        return override.strip()
    return os.getenv("GEMINI_API_KEY", "").strip()
