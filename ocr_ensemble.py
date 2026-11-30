"""Optional high-accuracy Persian OCR engines.

The optional engines are lazy, failure-isolated, and line-recognition only.  They
return raw model evidence; final acceptance is handled by local_worker using
engine-level consensus so multiple preprocessing variants from one model cannot
outvote other models.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

MODELS = Path(__file__).resolve().parent / 'models'
BINA_MODEL = MODELS / 'Bina-0.2-Rizeh'
PADDLE_V5_MODEL = MODELS / 'arabic_PP-OCRv5_mobile_rec'


def normalize_persian(text: object) -> str:
    return str(text or "").strip().translate(
        str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه"})
    )


class BinaReader:
    name = 'bina_rizeh_ppocrv6'

    def __init__(self):
        from static_ctc import StaticCTCReader
        # Use the model's RecResizeImg width (1536), as Paddle's inference
        # preprocessor does. 160 is a supported tensor bound, not its padding
        # width; shortening it causes repeated/missing characters on short names.
        self.model=StaticCTCReader(BINA_MODEL / 'inference', cpu_threads=4)

    def read_scored(self,image):
        text,score=self.model.read_scored(image)
        return normalize_persian(text),score


class PaddleV5Reader:
    name = 'paddleocr_v5_arabic'

    def __init__(self):
        self.use_onednn = True
        try:
            self.model = self._load_model(use_onednn=self.use_onednn)
        except (AttributeError, RuntimeError, ValueError):
            self.use_onednn = False
            self.model = self._load_model(use_onednn=self.use_onednn)

    def _load_model(self, *, use_onednn):
        from static_ctc import StaticCTCReader
        return StaticCTCReader(PADDLE_V5_MODEL, logical_mode='bidi', use_onednn=use_onednn)

    def read_scored(self, image):
        try:
            text, score = self.model.read_scored(image)
        except (RuntimeError, ValueError):
            if not self.use_onednn:
                raise
            self.model = self._load_model(use_onednn=False)
            self.use_onednn = False
            text, score = self.model.read_scored(image)
        return normalize_persian(text), score


def build_optional_readers():
    """Build enabled readers without allowing one broken optional dependency to stop OCR."""
    readers = []
    errors = []
    for name, cls in (("bina", BinaReader), ("paddle_v5", PaddleV5Reader)):
        try:
            readers.append(cls())
        except Exception as exc:  # optional engine failures are evidence, not fatal
            errors.append({"engine": name, "error": type(exc).__name__, "message": str(exc)[:320]})
    return readers, errors


def engine_status():
    """UI preflight with exact package and local model diagnostics."""
    import importlib.util

    rows = []
    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    supported_py = (3, 9) <= sys.version_info[:2] <= (3, 13)
    paddle_pkg = importlib.util.find_spec("paddleocr") is not None and importlib.util.find_spec("paddle") is not None
    marker = {}
    marker_path = Path(__file__).resolve().parent / "ACCURACY_READY.json"
    if marker_path.is_file():
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
        except Exception:
            marker = {}
    same_python = str(marker.get("executable", "")).casefold() == str(sys.executable).casefold()
    bina_verified = bool(same_python and marker.get("bina_inference"))
    paddle_verified = bool(same_python and marker.get("paddle_v5_inference"))

    bina_files = [
        BINA_MODEL / "bina_text_recognition.py",
        BINA_MODEL / "inference" / "inference.json",
        BINA_MODEL / "inference" / "inference.pdiparams",
        BINA_MODEL / "inference" / "inference.yml",
    ]
    bina_model_ready = all(path.is_file() for path in bina_files)
    bina_ready = supported_py and paddle_pkg and bina_model_ready and bina_verified
    if not supported_py:
        bina_detail = f"Python {py} برای این نصب پشتیبانی نمی‌شود؛ START_WINDOWS.bat را اجرا کن"
    elif not paddle_pkg:
        bina_detail = "Paddle نصب نیست؛ INSTALL_ACCURACY_NOW.bat را اجرا کن"
    elif not bina_model_ready:
        bina_detail = "وزن Bina ناقص است؛ INSTALL_ACCURACY_NOW.bat را اجرا کن"
    elif not bina_verified:
        bina_detail = "مدل هنوز در همین محیط با inference واقعی تأیید نشده؛ Setup را اجرا کن"
    else:
        bina_detail = "آماده و تست‌شده · مدل محلی Bina/PP-OCRv6"
    rows.append({"engine":"Bina 0.2 Rizeh / PP-OCRv6","enabled":True,"ready":bina_ready,"detail":bina_detail})

    pp_files = [PADDLE_V5_MODEL / "inference.json", PADDLE_V5_MODEL / "inference.pdiparams", PADDLE_V5_MODEL / "inference.yml"]
    pp_model_ready = all(path.is_file() for path in pp_files)
    pp_ready = supported_py and paddle_pkg and pp_model_ready and paddle_verified
    if not supported_py:
        pp_detail = f"Python {py} برای Paddle مناسب نیست؛ START_WINDOWS.bat را اجرا کن"
    elif not paddle_pkg:
        pp_detail = "paddlepaddle/paddleocr نصب نیست؛ INSTALL_ACCURACY_NOW.bat را اجرا کن"
    elif not pp_model_ready:
        pp_detail = "مدل محلی PP-OCRv5 ناقص است؛ INSTALL_ACCURACY_NOW.bat را اجرا کن"
    elif not paddle_verified:
        pp_detail = "مدل هنوز در همین محیط با inference واقعی تأیید نشده؛ Setup را اجرا کن"
    else:
        pp_detail = "آماده و تست‌شده · مدل فارسی/عربی محلی"
    rows.append({"engine":"PP-OCRv5 Persian/Arabic","enabled":True,"ready":pp_ready,"detail":pp_detail})
    rows.append({"engine":"Persian CRNN (bundled)","enabled":True,"ready":True,"detail":"همراه پروژه · fallback"})
    rows.append({"engine":"Paddle names (bundled)","enabled":True,"ready":True,"detail":"همراه پروژه · fallback نام‌ها"})
    return rows
