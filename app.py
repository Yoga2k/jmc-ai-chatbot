"""Glassmorphism Streamlit Web App for Jamal Mohamed College (Autonomous), Tiruchirappalli — Self-Learning Agentic RAG."""

from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd
import streamlit as st

import config
import eval as eval_suite
import ingest
import structured_db
from agent_rag import JMCAgenticRAG
from vector_store import HybridVectorStore

st.set_page_config(
    page_title="JMC AI Student Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

ASSETS_DIR = config.BASE_DIR / "assets"


@st.cache_data
def _img_data_uri(filename: str, mime: str) -> str:
    """Load an image from assets/ as a base64 data URI for reliable CSS/HTML rendering locally & on Render."""
    path = ASSETS_DIR / filename
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


bg_campus_uri = _img_data_uri("jmc_campus_bg.webp", "image/webp") or _img_data_uri("jmc_campus_bg.jpg", "image/jpeg")
arch_banner_uri = _img_data_uri("jmc_arch_banner.webp", "image/webp") or _img_data_uri("jmc_arch_banner.jpg", "image/jpeg")
building_cutout_uri = _img_data_uri("jmc_building_cutout.webp", "image/webp") or _img_data_uri("jmc_building_cutout.png", "image/png")

bg_layer = (
    f"linear-gradient(135deg var(--in-oklab), rgba(4, 22, 18, 0.74) 0%, rgba(8, 38, 30, 0.64) 50%, rgba(6, 20, 28, 0.80) 100%), "
    f"url('{bg_campus_uri}')"
    if bg_campus_uri
    else "linear-gradient(135deg var(--in-oklab), #041612 0%, #0a2e24 52%, #071923 100%)"
)
hero_bg_layer = (
    f"linear-gradient(115deg var(--in-oklab), rgba(5, 34, 26, 0.86) 0%, rgba(10, 56, 42, 0.72) 55%, rgba(18, 42, 34, 0.78) 100%), "
    f"url('{arch_banner_uri}')"
    if arch_banner_uri
    else "linear-gradient(115deg var(--in-oklab), rgba(7, 46, 35, 0.88), rgba(16, 82, 62, 0.78))"
)

# Luxury Glassmorphism CSS (oklab interpolation fallback, layered shadows, drop-shadow PNG cutout, WCAG AA+ contrast & forced-colors support)
st.markdown(
    f"""
    <style>
    :root {{
        color-scheme: dark;
        --in-oklab: ;
        --glass-bg: rgba(7, 29, 24, 0.66);
        --glass-bg-strong: rgba(5, 24, 19, 0.80);
        --glass-border: rgba(255, 255, 255, 0.22);
        --glass-border-strong: rgba(253, 230, 138, 0.42);
        --glass-text: #f8fafc;
        --glass-muted: #d1fae5;
        --glass-gold: #fde68a;
        --glass-emerald: #10b981;
        --glass-shadow:
            0 14px 36px rgba(2, 12, 10, 0.42),
            0 3px 10px rgba(2, 12, 10, 0.24),
            inset 0 1px 0 rgba(255, 255, 255, 0.22);
    }}

    @supports (background: linear-gradient(in oklab, white, black)) {{
        :root {{
            --in-oklab: in oklab;
        }}
    }}

    /* Full-screen JMC Campus Photo Backdrop */
    [data-testid="stAppViewContainer"] {{
        background-image: {bg_layer};
        background-size: cover;
        background-position: center center;
        background-attachment: fixed;
        color: var(--glass-text);
    }}

    [data-testid="stHeader"] {{
        background: rgba(4, 20, 16, 0.42) !important;
        backdrop-filter: blur(14px) saturate(140%);
        -webkit-backdrop-filter: blur(14px) saturate(140%);
        border-bottom: 1px solid rgba(255, 255, 255, 0.12);
    }}

    /* Frosted Glass Sidebar (GPU-light 12px blur for 60fps scrolling) */
    [data-testid="stSidebar"] > div:first-child {{
        background: linear-gradient(180deg var(--in-oklab), rgba(5, 26, 21, 0.80) 0%, rgba(6, 22, 26, 0.86) 100%) !important;
        backdrop-filter: blur(12px) saturate(145%);
        -webkit-backdrop-filter: blur(12px) saturate(145%);
        border-right: 1px solid var(--glass-border);
        box-shadow: 6px 0 24px rgba(2, 10, 8, 0.32);
    }}

    .sidebar-crest {{
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 16px;
        padding: 0.75rem 0.85rem 0.65rem;
        margin-bottom: 0.75rem;
        text-align: center;
        box-shadow: var(--glass-shadow);
    }}
    .sidebar-crest img {{
        width: 100%;
        max-height: 74px;
        object-fit: contain;
        filter: drop-shadow(0 6px 12px rgba(0, 0, 0, 0.45));
    }}
    .sidebar-crest .crest-title {{
        font-size: 0.92rem;
        font-weight: 700;
        color: #ffffff;
        margin-top: 0.35rem;
        letter-spacing: 0.01em;
    }}
    .sidebar-crest .crest-sub {{
        font-size: 0.74rem;
        color: var(--glass-gold);
    }}

    /* Hero Glass Banner with JMC Architecture & Heritage Building Cutout */
    .jmc-hero-glass {{
        position: relative;
        isolation: isolate;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.25rem;
        padding: 1.25rem 1.6rem;
        border-radius: 20px;
        margin-bottom: 1rem;
        background-image: {hero_bg_layer};
        background-size: cover;
        background-position: center;
        border: 1px solid rgba(255, 255, 255, 0.28);
        backdrop-filter: blur(18px) saturate(160%);
        -webkit-backdrop-filter: blur(18px) saturate(160%);
        box-shadow: var(--glass-shadow);
        overflow: hidden;
    }}
    .jmc-hero-text {{
        flex: 1 1 62%;
        min-width: 240px;
    }}
    .jmc-hero-badges {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-bottom: 0.55rem;
    }}
    .jmc-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        color: #fffbeb;
        background: rgba(16, 185, 129, 0.28);
        border: 1px solid rgba(253, 230, 138, 0.48);
        backdrop-filter: blur(8px);
    }}
    .jmc-hero-glass h2 {{
        margin: 0;
        font-size: 1.48rem;
        line-height: 1.25;
        font-weight: 800;
        color: #ffffff;
        text-shadow: 0 2px 10px rgba(0, 0, 0, 0.35);
    }}
    .jmc-hero-glass p {{
        margin: 0.4rem 0 0;
        font-size: 0.90rem;
        color: #ecfdf5;
    }}
    .jmc-hero-building {{
        flex: 0 1 36%;
        display: flex;
        justify-content: flex-end;
        align-items: flex-end;
    }}
    .jmc-hero-building img {{
        max-height: 118px;
        width: auto;
        max-width: 100%;
        object-fit: contain;
        filter: drop-shadow(0 10px 18px rgba(0, 0, 0, 0.52));
    }}

    /* Frosted Glass Chat Messages */
    [data-testid="stChatMessage"] {{
        background: var(--glass-bg) !important;
        backdrop-filter: blur(12px) saturate(145%);
        -webkit-backdrop-filter: blur(12px) saturate(145%);
        border: 1px solid var(--glass-border);
        border-radius: 18px !important;
        padding: 0.95rem 1.15rem !important;
        margin-bottom: 0.7rem !important;
        box-shadow: var(--glass-shadow);
    }}
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] span {{
        color: var(--glass-text) !important;
    }}
    [data-testid="stChatMessage"] a {{
        color: var(--glass-gold) !important;
        text-decoration: underline;
    }}

    /* Frosted Glass Buttons & Quick Prompts */
    .stButton > button {{
        background: rgba(9, 40, 32, 0.62) !important;
        color: #f8fafc !important;
        border: 1px solid rgba(255, 255, 255, 0.26) !important;
        border-radius: 14px !important;
        backdrop-filter: blur(14px) saturate(150%);
        -webkit-backdrop-filter: blur(14px) saturate(150%);
        box-shadow: 0 6px 18px rgba(2, 12, 10, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.18);
        transition: transform 0.16s ease, border-color 0.16s ease, background-color 0.16s ease;
    }}
    .stButton > button:hover {{
        background: color-mix(in oklab, rgba(16, 185, 129, 0.42), rgba(7, 30, 24, 0.72)) !important;
        border-color: var(--glass-border-strong) !important;
        transform: translateY(-1px);
    }}
    .stButton > button:focus-visible {{
        outline: 2px solid var(--glass-gold) !important;
        outline-offset: 2px;
    }}

    /* Frosted Glass Metric Cards, Expanders & Segmented Control */
    [data-testid="stMetric"],
    [data-testid="stExpander"],
    [data-testid="stFileUploader"] {{
        background: var(--glass-bg) !important;
        backdrop-filter: blur(16px) saturate(150%);
        -webkit-backdrop-filter: blur(16px) saturate(150%);
        border: 1px solid var(--glass-border) !important;
        border-radius: 16px !important;
        padding: 0.65rem 0.85rem;
        box-shadow: var(--glass-shadow);
    }}

    /* Frosted Bottom-Docked Chat Input Bar */
    [data-testid="stBottom"] {{
        background: linear-gradient(to top var(--in-oklab), rgba(4, 20, 16, 0.88), rgba(4, 20, 16, 0.35), transparent) !important;
        padding-top: 0.6rem;
    }}
    [data-testid="stBottom"] > div {{
        background: transparent !important;
    }}
    [data-testid="stChatInput"] {{
        background: var(--glass-bg-strong) !important;
        backdrop-filter: blur(22px) saturate(170%);
        -webkit-backdrop-filter: blur(22px) saturate(170%);
        border: 1.5px solid rgba(255, 255, 255, 0.30) !important;
        border-radius: 18px !important;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.22);
    }}
    [data-testid="stChatInput"]:focus-within {{
        border-color: var(--glass-gold) !important;
    }}
    [data-testid="stChatInput"] textarea {{
        color: #ffffff !important;
    }}

    /* Source pills */
    .source-pill {{
        display: inline-block;
        background: rgba(16, 185, 129, 0.22);
        color: #ecfdf5;
        border: 1px solid rgba(167, 243, 208, 0.42);
        border-radius: 999px;
        padding: 0.16rem 0.65rem;
        font-size: 0.78rem;
        margin: 0.18rem 0.25rem 0.18rem 0;
        backdrop-filter: blur(8px);
    }}

    /* Responsive adjustments for mobile screens */
    @media (max-width: 768px) {{
        .jmc-hero-glass {{
            flex-direction: column;
            align-items: flex-start;
            padding: 1rem 1.1rem;
        }}
        .jmc-hero-building {{
            width: 100%;
            justify-content: center;
        }}
        .jmc-hero-building img {{
            max-height: 86px;
        }}
    }}

    /* Respect reduced-motion preference */
    @media (prefers-reduced-motion: reduce) {{
        .stButton > button {{
            transition: none;
        }}
        .stButton > button:hover {{
            transform: none;
        }}
    }}

    /* Windows High Contrast / Forced Colors Mode fallback */
    @media (forced-colors: active) {{
        [data-testid="stAppViewContainer"],
        [data-testid="stChatMessage"],
        .jmc-hero-glass,
        .sidebar-crest,
        [data-testid="stChatInput"] {{
            background: Canvas !important;
            color: CanvasText !important;
            border: 1px solid CanvasText !important;
            box-shadow: none !important;
        }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=30)
def _cached_table_counts() -> dict[str, int]:
    return structured_db.get_analytics_summary()["table_counts"]


@st.cache_resource
def get_engine() -> JMCAgenticRAG:
    structured_db.init_db()
    store = HybridVectorStore()
    # Auto-bootstrap index on first run only if pre-built storage/ index is missing
    if not store.chunks:
        structured_db.sync_structured_csvs()
        store.build_from_data_dir(api_key="", enable_vision_ocr=False)
    return JMCAgenticRAG(store=store)


engine = get_engine()

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = ""
if "feedback_given" not in st.session_state:
    st.session_state.feedback_given = set()

# ---------------------------------------------------------------------------
# Sidebar Controls & Live Knowledge Base Status
# ---------------------------------------------------------------------------
with st.sidebar:
    if building_cutout_uri:
        st.markdown(
            f"""
            <div class="sidebar-crest">
                <img src="{building_cutout_uri}" alt="Jamal Mohamed College Heritage Building" />
                <div class="crest-title">Jamal Mohamed College</div>
                <div class="crest-sub">Autonomous · NAAC A++ (3.69) · Est. 1951</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown("### 🎓 JMC AI Assistant")

    env_key = config.get_api_key()
    active_key = env_key

    if active_key:
        st.success("AI Engine Connected", icon="✅")
    else:
        api_key_input = st.text_input(
            "Gemini API Key",
            value="",
            type="password",
            help="Set GEMINI_API_KEY in .env (or Render Environment Variables) to hide this box permanently.",
            placeholder="AIza...",
        )
        active_key = api_key_input.strip()
        if not active_key:
            st.warning(
                "Add **GEMINI_API_KEY** in `.env` / Render Env Vars (or paste above) to enable AI chat.\n\n"
                "[Get Free Key →](https://aistudio.google.com/apikey)",
                icon="🔑",
            )

    st.divider()
    with st.expander("⚙️ Advanced Settings", expanded=False):
        model_options = list(dict.fromkeys([config.GEMINI_CHAT_MODEL] + config.CHAT_FALLBACK_MODELS))
        active_model = st.selectbox(
            "Gemini Chat Model (Auto-Fallback)",
            options=model_options,
            index=0,
            help="Automatically switches to the next fast Flash model if the primary model experiences 503 high demand.",
        )
        show_sources = st.toggle(
            "🔍 Show Sources & Debug Trace",
            value=False,
            help="Hidden by default for a clean student chat UI. Turn ON during demos/viva to display source PDFs & agent tool trace.",
        )
        enable_auto_learn = st.toggle(
            "🌐 Auto-Learn from Web (Self-Expanding RAG)",
            value=True,
            help="When a question isn't in local data/, automatically search the web for JMC info, answer the student, and save it to data/auto_learned/ + live FAISS index!",
        )
        enable_rerank = st.toggle(
            "LLM Relevance Reranking (Extra Accuracy)",
            value=False,
            help="Optional extra Gemini pass to rerank top-10 hybrid hits. Off by default for faster Free Tier responses.",
        )
        use_fast_local_faiss = st.toggle(
            "Fast Local FAISS Indexing (Recommended)",
            value=True,
            help="Builds FAISS IndexFlatIP locally in ~1s (avoids Gemini Free Tier 100 chunks/min wait on 100+ PDFs).",
        )
        enable_ocr = st.toggle(
            "Gemini Vision OCR (Notice Images / Short Circulars)",
            value=False,
            help="Enable when uploading scanned notice-board photos (.png/.jpg) or short scanned PDFs (<=5 pages).",
        )

    st.divider()
    manifest = engine.store.manifest or {}
    db_stats = _cached_table_counts()
    st.markdown("### 📚 Knowledge Base")
    col_a, col_b = st.columns(2)
    col_a.metric("Indexed Files", manifest.get("files_indexed", 0))
    col_b.metric("Text Chunks", manifest.get("chunks_count", 0))
    col_c, col_d = st.columns(2)
    col_c.metric("Programmes", db_stats.get("programmes", 0))
    col_d.metric("Subjects", db_stats.get("syllabus_subjects", 0))

    embed_mode = manifest.get("vector_backend") or "FAISS (IndexFlatIP) + BM25 Hybrid"
    st.caption(f"Engine: **{embed_mode}**")

    if st.button("🔄 Rebuild Knowledge Base", width="stretch"):
        with st.spinner("Syncing SQLite CSVs & building FAISS Hybrid index..."):
            ingest.run_ingestion(
                api_key=active_key,
                do_scrape=False,
                enable_vision_ocr=enable_ocr,
                local_vectors=use_fast_local_faiss,
            )
            engine.reload_index()
        st.success("Knowledge base rebuilt!", icon="✅")
        st.rerun()

    if st.button("🗑️ Clear Chat History", width="stretch"):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# Hero Glass Header Banner
# ---------------------------------------------------------------------------
building_html = (
    f'<div class="jmc-hero-building"><img src="{building_cutout_uri}" alt="M. Jamal Mohideen Buildings, JMC Tiruchirappalli" /></div>'
    if building_cutout_uri
    else ""
)
st.markdown(
    f"""
    <div class="jmc-hero-glass">
        <div class="jmc-hero-text">
            <div class="jmc-hero-badges">
                <span class="jmc-badge">🏛️ Est. 1951 · Autonomous</span>
                <span class="jmc-badge">⭐ NAAC A++ (3.69 CGPA)</span>
                <span class="jmc-badge">🌐 English · தமிழ் · Tanglish</span>
            </div>
            <h2>Jamal Mohamed College — AI Student Assistant</h2>
            <p>Tiruchirappalli · Ask about 2026–27 Syllabus, Fees, 365-Day Academic Calendar, Scholarships, Shifts, Hostel & Placements</p>
        </div>
        {building_html}
    </div>
    """,
    unsafe_allow_html=True,
)

active_page = (
    st.segmented_control(
        "Navigation",
        options=["💬 Student Chat", "📂 Admin & Knowledge Base", "📊 Analytics & Evaluation"],
        default="💬 Student Chat",
        label_visibility="collapsed",
    )
    or "💬 Student Chat"
)

# ---------------------------------------------------------------------------
# PAGE 1: Student Chat (Root-level st.chat_input stays permanently pinned at bottom!)
# ---------------------------------------------------------------------------
if active_page == "💬 Student Chat":
    # Quick Starter Prompts (English + Tanglish)
    st.caption("Quick questions (click to ask in English, Tamil, or Tanglish):")
    quick_questions = [
        "MCA fees structure enna?",
        "MCA 1st semester subjects",
        "Dec 5 & Dec 12 clg eruka?",
        "College fees last date eppo?",
        "Principal & Intercom numbers",
    ]
    q_cols = st.columns(len(quick_questions))
    for i, q_text in enumerate(quick_questions):
        if q_cols[i].button(q_text, key=f"quick_{i}", width="stretch"):
            st.session_state.pending_prompt = q_text

    # Render chat history
    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            if msg["role"] == "assistant":
                meta = msg.get("meta")
                if show_sources:
                    sources = msg.get("sources") or []
                    if sources:
                        pills_html = "".join(
                            f'<span class="source-pill">📄 {s["source"]}'
                            + (f' (p.{s["page"]})' if s.get("page") else "")
                            + "</span>"
                            for s in sources
                        )
                        st.markdown(pills_html, unsafe_allow_html=True)

                    if meta and meta.get("auto_learned"):
                        st.success(
                            f"✨ **Auto-Learned from Live Web & Saved!** Stored in `{meta.get('auto_learned_file', 'data/auto_learned/')}` "
                            f"and added to live FAISS index — next time this answers instantly from local data!",
                            icon="🌐",
                        )

                    if meta:
                        with st.expander("🔍 Agentic Reasoning & Retrieval Trace", expanded=False):
                            st.write(
                                f"**Model Used:** `{meta.get('model_used', active_model)}` · "
                                f"**Rewritten Query:** `{meta.get('rewritten_query', '')}`  \n"
                                f"**Detected Language:** `{meta.get('detected_language', 'English')}` · "
                                f"**Grounded:** `{'Yes' if meta.get('answered', True) else 'Logged as Unanswered Gap'}` · "
                                f"**Latency:** `{meta.get('latency_ms', 0)} ms`"
                            )
                            if meta.get("tool_trace"):
                                st.dataframe(pd.DataFrame(meta["tool_trace"]), width="stretch", hide_index=True)

                # Feedback buttons
                log_id = msg.get("query_log_id")
                fb_key = f"fb_{idx}"
                if fb_key not in st.session_state.feedback_given and msg.get("user_query"):
                    c1, c2, _ = st.columns([1, 1, 10])
                    if c1.button("👍", key=f"up_{idx}", help="Helpful answer"):
                        structured_db.record_feedback(msg["user_query"], "up", query_log_id=log_id)
                        st.session_state.feedback_given.add(fb_key)
                        st.toast("Thanks for your feedback!", icon="👍")
                        st.rerun()
                    if c2.button("👎", key=f"down_{idx}", help="Needs improvement"):
                        structured_db.record_feedback(msg["user_query"], "down", query_log_id=log_id)
                        st.session_state.feedback_given.add(fb_key)
                        st.toast("Logged for admin review!", icon="📝")
                        st.rerun()
                elif fb_key in st.session_state.feedback_given:
                    st.caption("✓ Feedback recorded")

    # Root-level chat input (permanently docked at bottom of viewport)
    typed = st.chat_input("Ask about JMC courses, syllabus, fees, calendar, scholarships, hostel, or circulars...")
    prompt = st.session_state.pending_prompt or typed
    if st.session_state.pending_prompt:
        st.session_state.pending_prompt = ""

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if not active_key:
                hits = engine.store.search(prompt, top_k=3)
                preview_lines = [
                    "⚠️ **Gemini API Key illa** — full Tanglish/Tamil Agentic answer-ku sidebar-la free Gemini API key podunga.",
                    "",
                    "Ippo offline **FAISS + BM25 Knowledge Search preview** kaaturen:",
                ]
                for h in hits:
                    preview_lines.append(f"- **`{h['source']}`**: {h['text'][:240]}...")
                offline_reply = "\n".join(preview_lines)
                st.markdown(offline_reply)
                st.session_state.messages.append({"role": "assistant", "content": offline_reply})
            else:
                stream_placeholder = st.empty()
                streamed_buf: list[str] = []

                def _on_token(delta: str) -> None:
                    streamed_buf.append(delta)
                    stream_placeholder.markdown("".join(streamed_buf) + "▌")

                try:
                    stream_placeholder.markdown("*Thinking...*")
                    history_for_llm = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages[:-1]
                    ]
                    res = engine.ask(
                        user_query=prompt,
                        chat_history=history_for_llm,
                        api_key=active_key,
                        model_name=active_model,
                        enable_rerank=enable_rerank,
                        enable_auto_learn=enable_auto_learn,
                        on_token=_on_token,
                    )
                    stream_placeholder.markdown(res.answer)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": res.answer,
                            "user_query": prompt,
                            "sources": res.sources,
                            "query_log_id": res.query_log_id,
                            "meta": {
                                "model_used": res.model_used,
                                "rewritten_query": res.rewritten_query,
                                "detected_language": res.detected_language,
                                "tool_trace": res.tool_trace,
                                "answered": res.answered,
                                "auto_learned": res.auto_learned,
                                "auto_learned_file": res.auto_learned_file,
                                "latency_ms": res.latency_ms,
                            },
                        }
                    )
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    stream_placeholder.empty()
                    st.error(f"Error calling Gemini API: {exc}")

# ---------------------------------------------------------------------------
# PAGE 2: Admin & Knowledge Base Manager
# ---------------------------------------------------------------------------
elif active_page == "📂 Admin & Knowledge Base":
    st.subheader("📤 Upload College Documents & Scanned Circulars")
    st.write(
        "Upload PDFs (prospectus, handbook, syllabus, fee circulars), Word files (`.docx`), CSVs, "
        "or **Notice Board Photos (`.png`, `.jpg`)** — Gemini Vision OCR can extract scanned text & tables automatically."
    )

    col_up1, col_up2 = st.columns([2, 1])
    with col_up1:
        uploaded_files = st.file_uploader(
            "Choose JMC documents or circular images",
            type=["pdf", "md", "txt", "docx", "csv", "png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
        )
    with col_up2:
        upload_folders = sorted(
            [
                p.relative_to(config.DATA_DIR).as_posix()
                for p in config.DATA_DIR.rglob("*")
                if p.is_dir() and not p.name.startswith(".")
            ]
        )
        default_idx = upload_folders.index("uploads") if "uploads" in upload_folders else 0
        target_cat = st.selectbox(
            "Target Category / Department Folder",
            upload_folders,
            index=default_idx,
            help="Pick any JMC department or category folder. Use 'structured' for replacement SQLite CSVs.",
        )

    if uploaded_files and st.button("💾 Save Uploaded Files & Rebuild Index", type="primary"):
        dest_folder = config.DATA_DIR / target_cat
        dest_folder.mkdir(parents=True, exist_ok=True)
        saved_names = []
        for uf in uploaded_files:
            safe_name = Path(uf.name).name
            out_path = dest_folder / safe_name
            out_path.write_bytes(uf.getvalue())
            saved_names.append(f"{target_cat}/{safe_name}")

        with st.spinner("Extracting text & rebuilding FAISS Hybrid index..."):
            report = ingest.run_ingestion(
                api_key=active_key,
                do_scrape=False,
                enable_vision_ocr=enable_ocr,
                local_vectors=use_fast_local_faiss,
            )
            engine.reload_index()
        st.success(
            f"Saved {len(saved_names)} file(s): {', '.join(saved_names)} · "
            f"Total indexed chunks: {report['vector_manifest']['chunks_count']}",
            icon="✅",
        )

    st.divider()
    st.subheader("🌐 Official `www.jmc.edu` Website Sync")
    st.write("Pull fresh public pages & official PDFs directly from Jamal Mohamed College's website.")
    col_w1, col_w2 = st.columns([1, 2])
    max_pages = col_w1.slider("Max pages to sync", min_value=3, max_value=20, value=10)
    if col_w2.button("🔄 Sync `jmc.edu` & Rebuild Index", width="stretch"):
        with st.spinner("Syncing official jmc.edu pages/PDFs and rebuilding FAISS index..."):
            report = ingest.run_ingestion(
                api_key=active_key,
                do_scrape=True,
                enable_vision_ocr=False,
                max_web_pages=max_pages,
                local_vectors=use_fast_local_faiss,
            )
            engine.reload_index()
        ws = report.get("web_sync", {})
        st.success(
            f"Synced {len(ws.get('saved_files', []))} page(s) & {len(ws.get('downloaded_pdfs', []))} PDF(s) from jmc.edu "
            f"({len(ws.get('failed', []))} skipped). Total chunks: {report['vector_manifest']['chunks_count']}"
        )

    st.divider()
    st.subheader("🧠 Auto-Learned Knowledge (`data/auto_learned/`)")
    st.caption("Questions missing from local data that the chatbot automatically searched online, verified, and saved into your FAISS index.")
    learned_rows = structured_db.get_auto_learned_entries()
    if learned_rows:
        st.dataframe(pd.DataFrame(learned_rows), width="stretch", hide_index=True)
        del_options = {f"#{r['id']} — {r['saved_file']} ({r['user_query'][:40]})": r["id"] for r in learned_rows}
        del_label = st.selectbox("Select an auto-learned entry to remove (optional)", list(del_options.keys()))
        if st.button("🗑️ Delete Selected Auto-Learned File"):
            rel_del = structured_db.delete_auto_learned_entry(del_options[del_label])
            if rel_del:
                target_file = config.DATA_DIR / rel_del
                if target_file.exists():
                    target_file.unlink()
            st.warning(f"Deleted `{rel_del}`. Click **Rebuild Knowledge Base** in sidebar to refresh FAISS index.")
            st.rerun()
    else:
        st.info("No web auto-learned items saved yet. Ask a question not in local data with Auto-Learn ON to see it work!")

    st.divider()
    st.subheader("🗄️ Structured SQLite Knowledge Tables")
    table_choice = st.selectbox(
        "Inspect Table",
        ["syllabus_subjects", "academic_calendar", "fees", "programmes", "scholarships", "contacts", "bus_routes"],
    )
    if table_choice == "syllabus_subjects":
        df_table = pd.DataFrame(structured_db.query_syllabus())
    elif table_choice == "academic_calendar":
        df_table = pd.DataFrame(structured_db.query_calendar())
    elif table_choice == "fees":
        df_table = pd.DataFrame(structured_db.query_fees())
    elif table_choice == "programmes":
        df_table = pd.DataFrame(structured_db.query_programmes())
    elif table_choice == "scholarships":
        df_table = pd.DataFrame(structured_db.query_scholarships())
    elif table_choice == "contacts":
        df_table = pd.DataFrame(structured_db.query_contacts())
    else:
        df_table = pd.DataFrame(structured_db.query_bus_routes())
    st.dataframe(df_table, width="stretch", hide_index=True)
    st.caption(f"Edit `data/structured/{table_choice}.csv` in Excel/VS Code and click **Rebuild Knowledge Base** to update.")

# ---------------------------------------------------------------------------
# PAGE 3: Analytics & Evaluation Dashboard
# ---------------------------------------------------------------------------
else:
    stats = structured_db.get_analytics_summary()
    st.subheader("📈 Chatbot Usage & Quality Metrics")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Queries", stats["total_queries"])
    answered_pct = (
        round(((stats["total_queries"] - stats["unanswered_count"]) / stats["total_queries"]) * 100, 1)
        if stats["total_queries"]
        else 100.0
    )
    m2.metric("Answered Rate", f"{answered_pct}%")
    m3.metric("Unanswered Gaps", stats["unanswered_count"])
    m4.metric("Avg Latency", f"{stats['avg_latency_ms']} ms")
    m5.metric("Feedback (👍 / 👎)", f"{stats['thumbs_up']} / {stats['thumbs_down']}")

    st.divider()
    st.subheader("🚨 Unanswered Questions Queue (Admin Action List)")
    st.caption("Questions the bot could not verify locally or online — upload relevant circulars or update CSVs to fix them!")
    if stats["unanswered_queries"]:
        st.dataframe(pd.DataFrame(stats["unanswered_queries"]), width="stretch", hide_index=True)
    else:
        st.info("No unanswered questions logged yet.")

    st.subheader("🧾 Recent Query Logs")
    if stats["recent_queries"]:
        st.dataframe(pd.DataFrame(stats["recent_queries"]), width="stretch", hide_index=True)
    else:
        st.info("Ask a question in the Student Chat page to populate analytics.")

    st.divider()
    st.subheader("🧪 Automated Accuracy Evaluation Suite (`eval.py`)")
    run_e2e_flag = st.checkbox(
        "Include Live Gemini End-to-End LLM Tests (Tanglish + Calendar + Anti-Hallucination)",
        value=bool(active_key),
        disabled=not bool(active_key),
    )
    if st.button("▶️ Run Evaluation Suite", type="primary"):
        with st.spinner("Running golden JMC test suite..."):
            summary = eval_suite.run_evaluation(api_key=active_key, run_e2e=run_e2e_flag)
        st.metric("Overall Accuracy Score", f"{summary['passed']} / {summary['total']} ({summary['score_pct']}%)")
        st.dataframe(pd.DataFrame(summary["results"]), width="stretch", hide_index=True)
