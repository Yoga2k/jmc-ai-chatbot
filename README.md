# 🎓 Jamal Mohamed College (Autonomous), Tiruchirappalli — AI Student Assistant (Plan B Advanced Agentic RAG)

An intelligent, multilingual (**English, Tamil & Tanglish**) AI Student Assistant built for **Jamal Mohamed College (Autonomous), Tiruchirappalli** (`www.jmc.edu`).

---

## Architecture (Plan B — Advanced Agentic RAG)

```text
Student Question (English / Tamil / Tanglish)
        │
        ▼
[1] Query Rewriter & Language Detector + Real-Time IST Calendar Clock
        │  Expands college slang ("clg", "shift 2", "sf", "coe") & injects today + next 10 JMC calendar days
        ▼
[2] Dual Retrieval Engine (Hybrid RAG + Agentic SQLite Tools)
        ├──► FAISS Vector DB (IndexFlatIP) + BM25 Hybrid RRF
        │      • Embeddings: Gemini `gemini-embedding-001` (768-dim, incremental cache)
        │      • Parsers: PyMuPDF + pdfplumber (tables) + pypdf + python-docx + Gemini Vision OCR
        │
        └──► Structured SQLite Tools (Exact Lookups — Zero Hallucination)
               • academic_calendar.csv -> 365 days auto-extracted from JMC 2026-27 Handbook PDF
               • fees.csv              -> 2025-26 & 2026-27 MCA / MBA / UG / PG annual fees
               • programmes.csv        -> 63 UG / PG / Ph.D. programmes by Shift, Stream & Gender
               • scholarships.csv      -> BC/MBC, SC/ST/SCC, Minority & Central scholarships
               • contacts.csv          -> Official Office, Principal, COE & Intercom directory
               • bus_routes.csv        -> Transport routes table
        │
        ▼
[3] Strictly Grounded Answer (Gemini Flash with Auto-Fallback) + Source Citations + Analytics
```

---

## Tech Stack Summary (தொழில்நுட்ப அட்டவணை)

| படிநிலை (Step) | Libraries / Technologies | பணி (Role in Project) |
|---|---|---|
| **1. Web Scraping** | `requests`, `BeautifulSoup4` | `www.jmc.edu` HTML pages மற்றும் `.pdf` circular links auto-sync ([scraper.py](scraper.py)) |
| **2. PDF & OCR Parsing** | `PyMuPDF`, `pdfplumber`, `pypdf`, **Gemini Vision OCR** | Text, structured tables, 365-day calendar & scanned circular images extraction ([document_loader.py](document_loader.py), [calendar_parser.py](calendar_parser.py)) |
| **3. Vector & Structured DB** | **`FAISS` (`faiss-cpu`)**, **BM25 RRF**, **`SQLite`** | Fast semantic cosine search + exact SQL lookups for 365-day calendar, fees & courses ([vector_store.py](vector_store.py), [structured_db.py](structured_db.py)) |
| **4. Agentic AI Engine** | `google-genai` (Gemini Flash Auto-Fallback) | Tanglish/Tamil/English query rewriting, tool routing, anti-hallucination guardrails ([agent_rag.py](agent_rag.py)) |
| **5. UI, Admin & Evals** | `Streamlit`, `Pandas`, `eval.py` | 3-Tab Student Chat, Admin PDF Upload / Web Sync, Unanswered Gap Analytics & Automated QA Suite ([app.py](app.py), [eval.py](eval.py)) |

---

## Quick Start (Windows)

### Option A: 1-Click Launcher (Easiest!)
Double-click **`run_chatbot.bat`** in this folder — opens automatically at `http://localhost:8501`.

### Option B: PowerShell Commands
1. **Add Gemini API Key:** Copy `.env.example` to `.env` and set `GEMINI_API_KEY=...` (get a free key at https://aistudio.google.com/apikey), or enter it directly in the app sidebar.
2. **Build / Update Knowledge Base (SQLite + 365-Day Calendar + FAISS Index):**
   ```powershell
   .\.venv\Scripts\python.exe ingest.py
   ```
   *(Add `--scrape` to also pull fresh HTML pages & linked PDFs from `www.jmc.edu`.)*
3. **Launch Streamlit Web App:**
   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py
   ```
4. **Run Automated Accuracy Evaluation (`eval.py`):**
   ```powershell
   .\.venv\Scripts\python.exe eval.py        # Offline FAISS + SQLite + Hybrid Retrieval checks
   .\.venv\Scripts\python.exe eval.py --e2e  # Full Live Gemini Agentic + Anti-Hallucination checks
   ```

---

## Deploy on Render (Free Live Public URL)

This repo is pre-configured for **1-Click Render Blueprint deployment** (`render.yaml` + `requirements-render.txt` + `.streamlit/config.toml` + pre-built `storage/` ~11.9 MB FAISS/SQLite index, excluding the 443 MB raw PDF archive via `.gitignore`).

### Step 1: Push Project to GitHub
```powershell
cd "C:\Users\yogan\OneDrive - ELCOT\RAG"
git init
git add .
git commit -m "JMC AI Student Assistant - Glassmorphism UI & Self-Learning RAG"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```
*(Double-check `.env` is NOT pushed — `.gitignore` automatically blocks `.env` and raw PDFs while keeping `assets/` & `storage/`!)*

### Step 2: Deploy on Render
1. Open **https://dashboard.render.com** and sign in with GitHub.
2. Click **New +** → **Blueprint** (or **Web Service**) and select your GitHub repository.
3. Render automatically reads `render.yaml`:
   - **Build Command:** `pip install --upgrade pip && pip install -r requirements-render.txt`
   - **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
4. Under **Environment Variables**, add:
   - `GEMINI_API_KEY` = `<your Gemini API key>`
5. Click **Apply / Deploy Web Service** — within ~2 minutes your live Glassmorphism JMC Chatbot URL (`https://jmc-ai-student-assistant.onrender.com`) goes live!

---

## Adding New College Circulars / Data
- **PDFs / Circular Photos (`.pdf`, `.png`, `.jpg`, `.docx`, `.csv`):** Upload directly in the **Admin & Knowledge Base** tab and click **Save Uploaded Files & Rebuild Index**.
- **Bus Routes / Updated Fees:** Edit CSV files in `data/structured/` in Excel or VS Code and click **Rebuild Knowledge Base** (unchanged chunk embeddings are cached automatically!).
