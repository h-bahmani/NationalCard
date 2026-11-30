@echo off
setlocal
title CardReader Swagger Preview
cd /d "%~dp0"
set "PYTHON=%LOCALAPPDATA%\CardReaderRuntimeenv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo CardReader Python runtime not found: "%PYTHON%"
    pause
    exit /b 1
)
set "OCR_CONCURRENCY=2"
echo Open Swagger in your browser: http://127.0.0.1:8511/docs
echo Keep this window open while testing Swagger.
"%PYTHON%" -m uvicorn service_api:app --host 127.0.0.1 --port 8511 --workers 1
pause
