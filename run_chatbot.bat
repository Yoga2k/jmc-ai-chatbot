@echo off
title JMC AI Assistant v2 (FastAPI + Glassmorphism Desktop & Phone UI)
cd /d "%~dp0"
echo ============================================================
echo   Jamal Mohamed College (Autonomous), Tiruchirappalli
echo   Starting JMC AI Assistant v2 — Students ^& Staff Portal
echo   Open: http://127.0.0.1:8000
echo ============================================================
echo.
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv not found!
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m uvicorn server:app --host 127.0.0.1 --port 8000
pause
