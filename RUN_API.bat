@echo off
setlocal
title CardReader API
cd /d "%~dp0" || exit /b 1

set "PYTHON=%LOCALAPPDATA%\CardReaderRuntime\venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo CardReader Python runtime not found: "%PYTHON%"
    pause
    exit /b 1
)

set "PORT=8510"
set "BIND_HOST=0.0.0.0"
if not "%~1"=="" (
    set "PORT=%~1"
    set "BIND_HOST=127.0.0.1"
)

echo Swagger: http://127.0.0.1:%PORT%/docs
"%PYTHON%" -m uvicorn service_api:app --host "%BIND_HOST%" --port "%PORT%" --workers 1
set "API_EXIT=%ERRORLEVEL%"
if not "%API_EXIT%"=="0" pause
exit /b %API_EXIT%
