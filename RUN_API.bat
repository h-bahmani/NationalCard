@echo off
title CardReader Company API
cd /d "%~dp0"
set "PYTHON=%LOCALAPPDATA%\CardReaderRuntime\venv\Scripts\python.exe"

echo ============================================
echo   CardReader Company API
echo ============================================
echo.
echo Project: %CD%
echo API:     http://127.0.0.1:8510
echo Health:  http://127.0.0.1:8510/health
echo.

if not exist "%PYTHON%" (
    echo ERROR: CardReader Runtime Python not found:
    echo %PYTHON%
    echo.
    pause
    exit /b 1
)

echo Starting API...
echo Do not close this window while using CardReader.
echo.
"%PYTHON%" -m uvicorn service_api:app --host 0.0.0.0 --port 8510 --workers 1

echo.
echo API stopped.
pause
