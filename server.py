"""FastAPI Server for Jamal Mohamed College (Autonomous) AI Assistant — Desktop & Phone v2 UI.

Provides:
- Zero-rerun responsive Glassmorphism HTML/CSS/JS frontend (Desktop + Phone)
- True Server-Sent Events (SSE) live token streaming (`POST /api/chat/stream`)
- 1-tap Tanglish simplify (`POST /api/simplify`)
- Privacy-first per-device Feedback API (`POST /api/feedback`, `GET /api/feedback/mine`)
- PIN-protected Admin API (`X-Admin-Pin`) for All-User Feedback Triage, PDF Upload & Live FAISS Sync
"""

from __future__ import annotations

import asyncio
import hmac
import json
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config
import document_loader
import ingest
import smart_ingestor
import structured_db
from agent_rag import JMCAgenticRAG

ALLOWED_UPLOAD_EXTS = {".pdf", ".docx", ".txt", ".md", ".csv", ".jpg", ".jpeg", ".png", ".webp"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB

rag_engine: JMCAgenticRAG | None = None
_rag_lock = threading.Lock()


def _get_rag() -> JMCAgenticRAG:
    global rag_engine
    if rag_engine is None:
        with _rag_lock:
            if rag_engine is None:
                rag_engine = JMCAgenticRAG()
    return rag_engine


def _sync_unindexed_data_files(rag: JMCAgenticRAG, enable_vision_ocr: bool = True) -> dict[str, int]:
    """Incrementally index any files in data/ (e.g. pushed via GitHub or uploaded) not yet in manifest."""
    known_hashes = dict(rag.store.manifest.get("file_hashes") or {})
    known_digest_set = {v for v in known_hashes.values() if v and v not in ("auto_learned", "incremental")}

    new_chunks: list[document_loader.DocumentChunk] = []
    new_hash_map: dict[str, str] = {}
    new_files_count = 0

    for fpath in document_loader.discover_data_files(config.DATA_DIR):
        rel = fpath.relative_to(config.DATA_DIR).as_posix()
        try:
            fhash = document_loader.compute_file_hash(fpath)
        except Exception:  # noqa: BLE001
            continue
        if known_hashes.get(rel) == fhash or fhash in known_digest_set:
            continue
        try:
            chunks = document_loader.load_file_chunks(
                fpath,
                base_dir=config.DATA_DIR,
                api_key=config.get_api_key(),
                enable_vision_ocr=enable_vision_ocr,
            )
            if chunks:
                new_chunks.extend(chunks)
                new_hash_map[rel] = fhash
                known_digest_set.add(fhash)
                new_files_count += 1
        except Exception:  # noqa: BLE001
            continue

    added = 0
    if new_chunks:
        with _rag_lock:
            added = rag.store.add_chunks_incremental(
                new_chunks,
                api_key=config.get_api_key(),
                file_hash_map=new_hash_map,
            )
    return {"new_files": new_files_count, "chunks_added": added}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    structured_db.init_db()
    rag = _get_rag()
    # Non-blocking background sync so any newly Git-committed files in data/ auto-index on Render boot!
    threading.Thread(target=_sync_unindexed_data_files, args=(rag, True), daemon=True).start()
    yield


app = FastAPI(
    title="JMC AI Assistant — Students & Staff",
    version="2.0.0",
    lifespan=lifespan,
)

# Mount static frontend and lightweight WebP campus assets
config.STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")
if config.ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(config.ASSETS_DIR)), name="assets")


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

class ChatMessageItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = ""


class ChatStreamRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1500)
    history: list[ChatMessageItem] = Field(default_factory=list)
    enable_auto_learn: bool = True
    enable_rerank: bool = False


class SimplifyRequest(BaseModel):
    question: str = Field(default="", max_length=500)
    answer: str = Field(..., min_length=1, max_length=5000)


class FeedbackCreateRequest(BaseModel):
    client_token: str = Field(..., min_length=4, max_length=120)
    user_query: str = Field(..., min_length=1, max_length=500)
    rating: Literal["up", "down"]
    reasons: list[str] = Field(default_factory=list)
    comment: str = Field(default="", max_length=800)
    answer_preview: str = Field(default="", max_length=400)
    query_log_id: int | None = None


class AdminPinVerifyRequest(BaseModel):
    pin: str = Field(..., min_length=1, max_length=64)


class FeedbackStatusPatch(BaseModel):
    status: Literal["open", "resolved"]


# ---------------------------------------------------------------------------
# Security Helper for Admin Endpoints
# ---------------------------------------------------------------------------

def _verify_pin_value(pin: str) -> bool:
    expected = config.ADMIN_PIN
    return hmac.compare_digest((pin or "").strip().encode("utf-8"), expected.encode("utf-8"))


def require_admin(x_admin_pin: str | None = Header(default=None, alias="X-Admin-Pin")) -> None:
    if not x_admin_pin or not _verify_pin_value(x_admin_pin):
        raise HTTPException(status_code=401, detail="Invalid Admin PIN")


# ---------------------------------------------------------------------------
# Frontend & Health Routes
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    index_path = config.STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=503, detail="Frontend assets not built yet.")
    return FileResponse(
        path=str(index_path),
        headers={"Cache-Control": "no-cache, must-revalidate"},
    )


@app.get("/health")
async def health_check() -> dict[str, Any]:
    rag = _get_rag()
    return {
        "status": "ok",
        "chunks": len(rag.store.chunks),
        "backend": getattr(rag.store, "backend", "faiss"),
    }


@app.get("/api/bootstrap")
async def bootstrap_info() -> dict[str, Any]:
    """Return safe public metadata & live JMC campus day-order status."""
    rag = _get_rag()
    summary = structured_db.get_analytics_summary()
    today = structured_db.get_today_campus_status()
    return {
        "college": {
            "name": config.COLLEGE_NAME,
            "short_name": "Jamal Mohamed College",
            "website": config.COLLEGE_WEBSITE,
            "phone": config.COLLEGE_PHONE,
            "email": config.COLLEGE_EMAIL,
        },
        "today": today,
        "stats": {
            "chunks": len(rag.store.chunks),
            "programmes": summary["table_counts"].get("programmes", 0),
            "syllabus_subjects": summary["table_counts"].get("syllabus_subjects", 0),
            "calendar_days": summary["table_counts"].get("academic_calendar", 0),
            "contacts": summary["table_counts"].get("contacts", 0),
        },
        "api_configured": bool(config.get_api_key()),
    }


# ---------------------------------------------------------------------------
# Live Streaming Chat & 1-Tap Tanglish Simplify
# ---------------------------------------------------------------------------

def _sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/api/chat/stream")
async def chat_stream(req: ChatStreamRequest) -> StreamingResponse:
    """Stream grounded RAG tokens live over Server-Sent Events (SSE)."""
    rag = _get_rag()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

    history_dicts = [{"role": m.role, "content": m.content} for m in req.history[-8:]]

    def _worker() -> None:
        def _on_token(delta: str) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, ("token", {"delta": delta}))

        try:
            res = rag.ask(
                user_query=req.query.strip(),
                chat_history=history_dicts,
                enable_rerank=req.enable_rerank,
                enable_auto_learn=req.enable_auto_learn,
                log_to_db=True,
                on_token=_on_token,
            )
            done_payload = {
                "answer": res.answer,
                "rewritten_query": res.rewritten_query,
                "detected_language": res.detected_language,
                "model_used": res.model_used,
                "sources": res.sources,
                "answered": res.answered,
                "auto_learned": res.auto_learned,
                "auto_learned_file": res.auto_learned_file,
                "latency_ms": res.latency_ms,
                "query_log_id": res.query_log_id,
            }
            loop.call_soon_threadsafe(queue.put_nowait, ("done", done_payload))
        except Exception as exc:  # noqa: BLE001
            err_msg = str(exc) or type(exc).__name__
            if "GEMINI_API_KEY" in err_msg:
                friendly = "Gemini API key is not configured on the server yet. Please contact JMC Admin."
            elif any(k in err_msg for k in ("429", "RESOURCE_EXHAUSTED")):
                friendly = "AI server is currently busy (rate limit). Please wait a few seconds and try again."
            else:
                friendly = f"Unable to complete your request right now ({type(exc).__name__}). Please try again."
            loop.call_soon_threadsafe(queue.put_nowait, ("error", {"message": friendly}))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=_worker, daemon=True).start()

    async def event_generator():
        while True:
            item = await queue.get()
            if item is None:
                break
            evt, data = item
            yield _sse_event(evt, data)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/simplify")
async def simplify_reply(req: SimplifyRequest) -> dict[str, str]:
    """Generate a quick Tanglish summary of an assistant answer."""
    rag = _get_rag()
    try:
        short = await asyncio.to_thread(rag.simplify_answer, req.question, req.answer)
        return {"simplified": short}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Could not simplify reply: {type(exc).__name__}") from exc


# ---------------------------------------------------------------------------
# Privacy-First User Feedback API (User Sees ONLY Their Own Feedback!)
# ---------------------------------------------------------------------------

@app.post("/api/feedback")
async def submit_feedback(req: FeedbackCreateRequest) -> dict[str, Any]:
    fb_id = structured_db.record_feedback(
        user_query=req.user_query,
        rating=req.rating,
        query_log_id=req.query_log_id,
        comment=req.comment,
        client_token=req.client_token,
        reasons=req.reasons,
        answer_preview=req.answer_preview,
    )
    return {
        "ok": True,
        "id": fb_id,
        "status": "resolved" if req.rating == "up" else "open",
    }


@app.get("/api/feedback/mine")
async def get_my_feedback(
    client_token: str = Query(..., min_length=4, max_length=120),
) -> dict[str, Any]:
    """Strictly returns ONLY feedback submitted from this browser's anonymous token."""
    items = structured_db.get_user_feedback(client_token=client_token, limit=60)
    return {"items": items}


# ---------------------------------------------------------------------------
# PIN-Protected Admin Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/admin/verify")
async def admin_verify(req: AdminPinVerifyRequest) -> dict[str, bool]:
    if not _verify_pin_value(req.pin):
        raise HTTPException(status_code=401, detail="Invalid Admin PIN")
    return {"ok": True}


@app.get("/api/admin/dashboard", dependencies=[Depends(require_admin)])
async def admin_dashboard() -> dict[str, Any]:
    rag = _get_rag()
    summary = structured_db.get_analytics_summary()
    all_fb = structured_db.get_all_feedback(limit=120)
    auto_learned = structured_db.get_auto_learned_entries()
    uploaded_docs = structured_db.get_uploaded_documents(limit=50)
    return {
        "summary": summary,
        "feedback": all_fb,
        "auto_learned": auto_learned,
        "uploaded_documents": uploaded_docs,
        "chunks_count": len(rag.store.chunks),
    }


@app.patch("/api/admin/feedback/{feedback_id}", dependencies=[Depends(require_admin)])
async def admin_patch_feedback(feedback_id: int, req: FeedbackStatusPatch) -> dict[str, Any]:
    updated = structured_db.update_feedback_status(feedback_id, req.status)
    if not updated:
        raise HTTPException(status_code=404, detail="Feedback entry not found")
    return {"ok": True, "id": feedback_id, "status": req.status}


@app.post("/api/admin/upload", dependencies=[Depends(require_admin)])
async def admin_upload_document(
    file: UploadFile = File(...),
    hint: str = Form(default=""),
) -> dict[str, Any]:
    """Read, AI-classify (using optional 1-2 line Admin hint), route & live-index any uploaded file."""
    raw_name = Path(file.filename or "upload.txt").name
    ext = Path(raw_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_UPLOAD_EXTS))}",
        )

    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(raw_name).stem).strip("._") or "notice"
    temp_dest = config.UPLOADS_DIR / f"{safe_stem}{ext}"
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 15 MB limit.")
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    temp_dest.parent.mkdir(parents=True, exist_ok=True)
    temp_dest.write_bytes(data)

    clean_hint = (hint or "").strip()[:300]
    rag = _get_rag()

    def _run_smart_ingest() -> dict[str, Any]:
        with _rag_lock:
            return smart_ingestor.smart_ingest_uploaded_file(
                temp_file=temp_dest,
                original_filename=raw_name,
                store=rag.store,
                api_key=config.get_api_key(),
                user_hint=clean_hint,
            )

    try:
        report = await asyncio.to_thread(_run_smart_ingest)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500,
            detail=f"Smart upload failed for '{raw_name}': {type(exc).__name__}: {exc}",
        ) from exc

    if not report.get("ok"):
        raise HTTPException(status_code=422, detail=report.get("error", "Could not extract text from file."))

    return report


@app.post("/api/admin/sync", dependencies=[Depends(require_admin)])
async def admin_sync_index() -> dict[str, Any]:
    """Safely sync structured tables & incremental uploads (preserves pre-built index on Render)."""
    rag = _get_rag()

    def _run_sync() -> dict[str, Any]:
        # Count raw PDFs in data/ (present locally, excluded on lightweight Render deploy)
        raw_pdfs = [
            p for p in config.DATA_DIR.rglob("*.pdf")
            if p.parent.resolve() != config.UPLOADS_DIR.resolve()
        ]
        if len(raw_pdfs) >= 100:
            report = ingest.run_ingestion(
                enable_vision_ocr=False,
                local_vectors=True,
            )
            rag.reload_index()
            return {"mode": "full_local_rebuild", "report": report}

        # Cloud/Render safe mode: sync structured CSVs + incrementally index ALL unindexed files in data/
        # (timetables, library PDFs, uploads/, auto_learned/) without wiping pre-built PDF chunks in storage/!
        sqlite_counts = structured_db.sync_structured_csvs()
        inc_report = _sync_unindexed_data_files(rag, enable_vision_ocr=True)
        return {
            "mode": "cloud_incremental_safe_sync",
            "sqlite_counts": sqlite_counts,
            "new_files_indexed": inc_report["new_files"],
            "incremental_chunks_added": inc_report["chunks_added"],
        }

    try:
        stats = await asyncio.to_thread(_run_sync)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500,
            detail=f"Sync failed: {type(exc).__name__}: {exc}",
        ) from exc

    return {"ok": True, "stats": stats, "total_chunks": len(rag.store.chunks)}


@app.delete("/api/admin/auto-learned/{entry_id}", dependencies=[Depends(require_admin)])
async def admin_delete_auto_learned(entry_id: int) -> dict[str, Any]:
    rel_file = structured_db.delete_auto_learned_entry(entry_id)
    if not rel_file:
        raise HTTPException(status_code=404, detail="Auto-learned entry not found")
    target = (config.BASE_DIR / rel_file).resolve()
    allowed_root = config.AUTO_LEARNED_DIR.resolve()
    if target.is_relative_to(allowed_root) and target.exists():
        target.unlink(missing_ok=True)
    return {"ok": True, "deleted": rel_file}


if __name__ == "__main__":
    import os
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
