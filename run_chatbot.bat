@echo off
title JMC AI Student Assistant (Plan B Agentic RAG)
cd /d "%~dp0"
echo ============================================================
echo   Jamal Mohamed College (Autonomous), Tiruchirappalli
echo   Starting Plan B Agentic RAG Chatbot (FAISS + Gemini + SQLite)
echo ============================================================
echo.
if not exist ".venv\Scripts\streamlit.exe" (
    echo [ERROR] Virtual environment .venv not found!
    pause
    exit /b 1
)
".venv\Scripts\streamlit.exe" run app.py
pause
