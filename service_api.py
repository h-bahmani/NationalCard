from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
import os
import queue
import sys

import cv2
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from cardreader_module import CardReader
from ocr_ensemble import engine_status
from images import MAX_BYTES
from presentation import date_value
from ocr_process import worker

@asynccontextmanager
async def lifespan(app):
    app.state.active_images = {}
    available_cpus = getattr(os, 'process_cpu_count', os.cpu_count)() or 1
    cv2.setNumThreads(min(4, max(1, available_cpus // 2)))
    try:
        await run_in_threadpool(worker.warm, 2 if available_cpus >= 4 else 1)
    except (OSError, RuntimeError, queue.Empty):
        logging.getLogger(__name__).warning('OCR warmup failed; workers will start on demand')
    try:
        yield
    finally:
        if app.state.active_images:
            await asyncio.gather(*app.state.active_images.values(), return_exceptions=True)
        await run_in_threadpool(worker.close)


app = FastAPI(
    lifespan=lifespan,
    swagger_ui_parameters={'displayRequestDuration': True},
    title='CardReader Company Service',
    version='2.0.0',
    description='Iranian national ID card detection + OCR with stable company-facing JSON',
)
reader = CardReader()


def _analyze(data):
    return reader.analyze(data, allow_review_ocr=True)


async def _analyze_once(data, active_images):
    task = active_images.get(data)
    if task is None:
        async def analyze():
            try:
                return await run_in_threadpool(_analyze, data)
            finally:
                active_images.pop(data, None)

        task = asyncio.create_task(analyze())
        active_images[data] = task

        def observe_failure(completed):
            # A disconnected caller may leave this task without a waiter.
            if not completed.cancelled():
                completed.exception()

        task.add_done_callback(observe_failure)
    return await asyncio.shield(task)


@app.get('/health')
def health():
    engines = engine_status()
    important = [r for r in engines if r['engine'].startswith(('Bina','PP-OCRv5'))]
    ready = len(important) >= 2 and all(r.get('ready') and r.get('enabled') for r in important)
    return {
        'status': 'ok' if ready else 'degraded',
        'service_version': '2.0.0',
        'python': sys.version.split()[0],
        'engines': engines,
        'accuracy_ready': ready,
        'message': 'سرویس آماده است.' if ready else 'سرویس اجرا می‌شود، اما موتورهای دقت‌بالا کامل آماده نیستند.',
    }


@app.get('/ready')
def ready():
    body = health()
    return JSONResponse(body, status_code=200 if body['accuracy_ready'] else 503)


async def _read_upload(file: UploadFile) -> bytes:
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, 'حجم فایل باید کمتر از ۳۰ مگابایت باشد.')
    if not data:
        raise HTTPException(400, 'فایل خالی است.')
    return data


@app.post('/v1/extract')
async def extract_v1(request: Request, file: UploadFile = File(...)):
    try:
        data = await _read_upload(file)
        result = await _analyze_once(data, request.app.state.active_images)
        company = result.get('company') or {}
        fields = company.get('fields') or {}
        document = company.get('document') or {}
        quality = company.get('image_quality') or {}

        def val(name):
            row = fields.get(name) or {}
            return row.get('value') or row.get('display_value') or row.get('suggested_value')

        birth = date_value(val('birth_date'))
        expiry = date_value(val('expiry_date'))
        date_conflict = bool(birth and expiry and birth >= expiry)
        payload = {
            "card_detected": "YES" if document.get("detected") else "NO",
            "card_confidence_percent": (document.get("confidence") or {}).get("percent", 0),

            "national_id": val("national_id"),
            "first_name": val("first_name"),
            "last_name": val("last_name"),
            "father_name": val("father_name"),
            "birth_date": None if date_conflict else birth,
            "expiry_date": None if date_conflict else expiry,

            "image_quality_percent": quality.get("percent", 0),
            "status": "REVIEW REQUIRED" if date_conflict or company.get("review_required") else "VERIFIED"
        }

        return JSONResponse(payload)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f'پردازش تصویر انجام نشد: {type(exc).__name__}')
