from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import sys
from time import perf_counter

import cv2
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from cardreader_module import CardReader
from ocr_ensemble import engine_status
from images import MAX_BYTES
from ocr_process import OCR_CONCURRENCY

@asynccontextmanager
async def lifespan(app):
    cv2.setNumThreads(1)
    app.state.ocr_slots = asyncio.Semaphore(OCR_CONCURRENCY)
    app.state.active_extractions = 0
    yield


app = FastAPI(
    lifespan=lifespan,
    title='CardReader Company Service',
    version='2.0.0',
    description='Iranian national ID card detection + OCR with stable company-facing JSON',
)
reader = CardReader()
OCR_QUEUE_WAIT_SECONDS = 10


def _analyze(data):
    return reader.analyze(data, allow_review_ocr=True)


async def _extract_upload(file):
    slots = app.state.ocr_slots
    queued_at = perf_counter()
    try:
        await asyncio.wait_for(slots.acquire(), timeout=OCR_QUEUE_WAIT_SECONDS)
    except TimeoutError:
        raise HTTPException(
            503, 'ظرفیت پردازش کارت تکمیل است. دوباره تلاش کنید.',
            headers={'Retry-After': '3'},
        ) from None
    queue_wait_ms = round((perf_counter() - queued_at) * 1000)
    try:
        data = await _read_upload(file)
        app.state.active_extractions += 1
        active_at_start = app.state.active_extractions
        try:
            result = await run_in_threadpool(_analyze, data)
        finally:
            app.state.active_extractions -= 1
    finally:
        slots.release()
    return result, {
        'X-OCR-Active-At-Start': str(active_at_start),
        'X-OCR-Queue-Wait-Ms': str(queue_wait_ms),
        'X-OCR-Capacity': str(OCR_CONCURRENCY),
    }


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
async def extract_v1(file: UploadFile = File(...)):
    try:
        result, headers = await _extract_upload(file)
        company = result.get('company') or {}
        fields = company.get('fields') or {}
        document = company.get('document') or {}
        quality = company.get('image_quality') or {}

        def val(name):
            row = fields.get(name) or {}
            return row.get('value') or row.get('display_value') or row.get('suggested_value')

        payload = {
            "card_detected": "YES" if document.get("detected") else "NO",
            "card_confidence_percent": (document.get("confidence") or {}).get("percent", 0),

            "national_id": val("national_id"),
            "first_name": val("first_name"),
            "last_name": val("last_name"),
            "father_name": val("father_name"),
            "birth_date": val("birth_date"),
            "expiry_date": val("expiry_date"),

            "image_quality_percent": quality.get("percent", 0),
            "status": "REVIEW REQUIRED" if company.get("review_required") else "VERIFIED"
        }

        return JSONResponse(payload, headers=headers)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f'پردازش تصویر انجام نشد: {type(exc).__name__}')


@app.post('/extract')
async def extract_legacy(file: UploadFile = File(...)):
    """Backward-compatible endpoint returning the full result."""
    try:
        result, headers = await _extract_upload(file)
        return JSONResponse(result, headers=headers)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f'پردازش تصویر انجام نشد: {type(exc).__name__}')
