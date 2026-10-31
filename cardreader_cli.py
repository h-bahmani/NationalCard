# -*- coding: utf-8 -*-
"""CardReader terminal client. Uses a fixed local config, uploads images, prints a concise English report."""
from __future__ import annotations

import configparser
import getpass
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

try:
    import requests
except ImportError:
    print("ERROR: Python package 'requests' is missing.")
    print("Install it in the Python environment used by this launcher:")
    print("    python -m pip install requests")
    input("Press Enter to exit...")
    raise SystemExit(1)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent
CONFIG_FILE = BASE_DIR / "cardreader_client.ini"
DEFAULT_API_URL = "http://127.0.0.1:8510"

FIELDS = [
    ("national_id", "National ID"),
    ("first_name", "First name"),
    ("last_name", "Last name"),
    ("father_name", "Father's name"),
    ("birth_date", "Date of birth"),
    ("expiry_date", "Expiry date"),
]
COMMON_NAMES = {
    "محمدحسن": "Mohammad Hasan", "محمد حسن": "Mohammad Hasan",
    "محمدرضا": "Mohammad Reza", "محمد رضا": "Mohammad Reza",
    "محمد": "Mohammad", "حسن": "Hasan", "علی": "Ali",
    "آروین فر": "Arvin Far", "آروین": "Arvin", "فر": "Far",
    "میر علی اصغر": "Mir Ali Asghar", "میرعلی اصغر": "Mir Ali Asghar",
    "سیدکاظم": "Seyyed Kazem", "سید کاظم": "Seyyed Kazem",
    "مرتضوی اسکوئی": "Mortazavi Oskouei", "مرتضوی": "Mortazavi",
    "اسکوئی": "Oskouei", "مریم": "Maryam", "زهرا": "Zahra",
    "فاطمه": "Fatemeh", "حسین": "Hossein", "رضا": "Reza",
    "اکبر": "Akbar", "اصغر": "Asghar", "احمد": "Ahmad",
    "ابراهیم": "Ebrahim", "جعفر": "Jafar", "مجید": "Majid",
    "مهدی": "Mehdi", "امیر": "Amir", "امیرحسین": "Amir Hossein",
    "فاطمه زهرا": "Fatemeh Zahra",
}

CHAR_MAP = {
    "ا": "a", "آ": "a", "ب": "b", "پ": "p", "ت": "t", "ث": "s",
    "ج": "j", "چ": "ch", "ح": "h", "خ": "kh", "د": "d", "ذ": "z",
    "ر": "r", "ز": "z", "ژ": "zh", "س": "s", "ش": "sh", "ص": "s",
    "ض": "z", "ط": "t", "ظ": "z", "ع": "", "غ": "gh", "ف": "f",
    "ق": "gh", "ک": "k", "گ": "g", "ل": "l", "م": "m", "ن": "n",
    "و": "v", "ه": "h", "ی": "y", "ئ": "y", "ء": "", "ؤ": "v",
    " ": " ", "-": "-", "_": "_",
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
}

def transliterate(value: Any) -> Any:
    """Presentation-only transliteration. Does not alter API JSON saved to disk."""
    if not isinstance(value, str) or not value:
        return value
    normalized = value.strip().replace("\u200c", " ").replace("ي", "ی").replace("ك", "ک")
    normalized = re.sub(r"\s+", " ", normalized)
    if normalized in COMMON_NAMES:
        return COMMON_NAMES[normalized]
    result = "".join(CHAR_MAP.get(ch, ch if ch.isascii() else "") for ch in normalized)
    return re.sub(r"\s+", " ", result).strip().title() or value

def read_config() -> tuple[str, str]:
    config = configparser.ConfigParser()
    if CONFIG_FILE.exists():
        try:
            config.read(CONFIG_FILE, encoding="utf-8")
        except configparser.Error as exc:
            print(f"WARNING: Could not read {CONFIG_FILE.name}: {exc}")

    api_url = os.getenv("CARDREADER_API_URL", "").strip()
    api_key = os.getenv("CARDREADER_API_KEY", "").strip()
    if not api_url and config.has_option("api", "base_url"):
        api_url = config.get("api", "base_url").strip()
    if not api_key and config.has_option("api", "api_key"):
        api_key = config.get("api", "api_key").strip()

    api_url = api_url or DEFAULT_API_URL
    api_key = api_key.strip('"').strip("'")
    if api_key.upper().startswith("REPLACE_") or api_key.upper() in ("YOUR_API_KEY", "PASTE_API_KEY_HERE"):
        api_key = ""

    parsed = urlparse(api_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        print(f"ERROR: Invalid API URL in {CONFIG_FILE.name}: {api_url}")
        print("Use a full URL, for example http://127.0.0.1:8510")
        raise SystemExit(2)

    if not api_key:
        print("No API key is configured. Enter it once in this run, or save it in cardreader_client.ini.")
        api_key = getpass.getpass("API key (press Enter only if the API does not require one): ").strip()

    return api_url.rstrip("/"), api_key

def percent(conf: Any) -> str:
    if not isinstance(conf, dict):
        return "N/A"
    if conf.get("percent") is not None:
        return f"{conf['percent']}%"
    score = conf.get("score")
    if isinstance(score, (int, float)):
        return f"{round(score * 100)}%"
    return "N/A"

def get_candidate(item: Any) -> Any:
    if not isinstance(item, dict):
        return None
    for key in ("value", "display_value", "suggested_value"):
        value = item.get(key)
        if value not in (None, ""):
            return value
    return None



# def print_report(payload: dict[str, Any], health: dict[str, Any] | None) -> None:
#     """Print a field-aware report without confusing detection failures with OCR failures."""

#     doc = payload.get("document")
#     if not isinstance(doc, dict):
#         doc = {}

#     fields = payload.get("fields")
#     if not isinstance(fields, dict):
#         fields = {}

#     status = str(payload.get("status") or "unknown").strip().lower()
#     detected = doc.get("detected")

#     if detected is True:
#         detected_text = "YES"
#         displayed_status = status.replace("_", " ").upper()
#     elif detected is False:
#         detected_text = "NO"
#         displayed_status = "REJECTED"
#     else:
#         detected_text = "UNKNOWN"
#         displayed_status = status.replace("_", " ").upper()

#     raw_reasons = payload.get("reasons") or []

#     if isinstance(raw_reasons, str):
#         reasons = [raw_reasons]
#     elif isinstance(raw_reasons, (list, tuple, set)):
#         reasons = [str(r) for r in raw_reasons]
#     else:
#         reasons = []

#     reason_set = set(reasons)

#     print("\n" + "=" * 62)
#     print("                 CARDREADER EXTRACTION REPORT")
#     print("=" * 62)
#     print(f"{'Card detected':27}: {detected_text}")
#     print(f"{'Card detection confidence':27}: {percent(doc.get('confidence'))}")
#     print(f"{'Extraction status':27}: {displayed_status}")
#     print("-" * 62)
#     print("EXTRACTED FIELDS")
#     print("-" * 62)

#     review_fields = []
#     warning_lines = []
#     checksum_warning = False

#     def field_confidence(item):
#         if isinstance(item, dict):
#             value = item.get("confidence")
#             if isinstance(value, dict):
#                 return value
#         return {}

#     def count_value(value):
#         try:
#             if value is None:
#                 return None
#             return int(value)
#         except (TypeError, ValueError):
#             return None

#     def explicit_field_reason(item):
#         if not isinstance(item, dict):
#             return None

#         for reason_key in (
#             "not_read_reason",
#             "reason",
#             "error",
#             "message",
#         ):
#             value = item.get(reason_key)
#             if isinstance(value, str) and value.strip():
#                 return value.strip()

#         return None

#     for key, label in FIELDS:

#         item = fields.get(key)
#         candidate = get_candidate(item)

#         field_status = (
#             str(item.get("status") or "").strip().lower()
#             if isinstance(item, dict)
#             else ""
#         )

#         confidence = field_confidence(item)

#         engines_with_candidate = count_value(
#             confidence.get("engines_with_candidate")
#         )

#         engine_agreement = count_value(
#             confidence.get("engine_agreement")
#         )

#         explicit_reason = explicit_field_reason(item)
#         not_read_reason = None

#         # CASE 1: Card was not detected.
#         if detected is False:

#             display = "Not read"

#             not_read_reason = (
#                 "National ID card was not detected; "
#                 "OCR result is not applicable"
#             )

#         # CASE 2: Detection result is unknown.
#         elif detected is not True:

#             display = "Not read"

#             not_read_reason = (
#                 "Card detection result is unknown; "
#                 "field extraction cannot be assessed"
#             )

#         # CASE 3: No field value was returned.
#         elif candidate is None:

#             display = "Not read"

#             if "ocr_processing_failed" in reason_set:

#                 not_read_reason = (
#                     "OCR worker failed before a field result was produced"
#                 )

#             elif explicit_reason:

#                 not_read_reason = explicit_reason

#             elif (
#                 isinstance(item, dict)
#                 and engines_with_candidate == 0
#             ):

#                 not_read_reason = (
#                     "No valid OCR text candidate was returned for this field"
#                 )

#             elif (
#                 isinstance(item, dict)
#                 and key in ("birth_date", "expiry_date")
#                 and engines_with_candidate is not None
#                 and engines_with_candidate > 0
#             ):

#                 not_read_reason = (
#                     "OCR candidates were produced, but no valid "
#                     "complete date was confirmed"
#                 )

#             elif (
#                 isinstance(item, dict)
#                 and engines_with_candidate is not None
#                 and engines_with_candidate > 0
#                 and engine_agreement == 0
#             ):

#                 not_read_reason = (
#                     "OCR engines did not agree on a reliable value"
#                 )

#             elif (
#                 "ocr_engines_unavailable" in reason_set
#                 and not isinstance(item, dict)
#             ):

#                 not_read_reason = (
#                     "API reported that OCR engines were unavailable; "
#                     "no field result was returned"
#                 )

#             elif isinstance(item, dict):

#                 not_read_reason = (
#                     "A field result was returned, but no value "
#                     "passed the acceptance checks"
#                 )

#             else:

#                 not_read_reason = (
#                     "API returned no field-level OCR result"
#                 )

#         # CASE 4: A candidate value exists.
#         else:

#             display = str(candidate)

#             accepted = (
#                 isinstance(item, dict)
#                 and item.get("value") not in (None, "")
#                 and field_status in (
#                     "accepted",
#                     "verified",
#                     "valid",
#                 )
#             )

#             if not accepted:

#                 review_fields.append(label)

#                 if explicit_reason:

#                     not_read_reason = explicit_reason

#                 elif (
#                     key == "national_id"
#                     and isinstance(item, dict)
#                     and item.get("checksum_valid") is False
#                 ):

#                     not_read_reason = (
#                         "National ID checksum validation failed"
#                     )

#                 elif field_status:

#                     not_read_reason = (
#                         f"Value was returned, but field status is "
#                         f"'{field_status}'"
#                     )

#                 else:

#                     not_read_reason = (
#                         "Value was returned but was not marked "
#                         "as accepted by the API"
#                     )

#         # Missing fields on a detected card require review.
#         if detected is True and candidate is None:
#             review_fields.append(label)

#         print(f"{label:27}: {display}")

#         if not_read_reason:
#             print(
#                 f"{'':27}  Reason: {not_read_reason}"
#             )

#         # Checksum only applies to an actual national ID candidate.
#         if (
#             detected is True
#             and key == "national_id"
#             and candidate is not None
#             and isinstance(item, dict)
#             and item.get("checksum_valid") is False
#         ):
#             checksum_warning = True

#     # Warnings are meaningful only when a card was detected.
#     if detected is True:

#         if "ocr_processing_failed" in reason_set:
#             warning_lines.append(
#                 "OCR worker reported a processing failure."
#             )

#         if "ocr_engines_unavailable" in reason_set:
#             warning_lines.append(
#                 "API reported that OCR engines were unavailable."
#             )

#         engine_warnings = []

#         if (
#             isinstance(health, dict)
#             and isinstance(health.get("engines"), list)
#         ):

#             for engine in health["engines"]:

#                 if (
#                     isinstance(engine, dict)
#                     and engine.get("enabled") is True
#                     and engine.get("ready") is False
#                 ):

#                     engine_name = str(
#                         engine.get("engine") or "Unnamed OCR engine"
#                     )

#                     engine_warnings.append(engine_name)

#         if engine_warnings:

#             warning_lines.append(
#                 "Enabled OCR engines not ready: "
#                 + ", ".join(engine_warnings)
#             )

#         if "multiple_cards" in reason_set:

#             warning_lines.append(
#                 "Multiple card candidates were detected."
#             )

#         if checksum_warning:

#             warning_lines.append(
#                 "National ID checksum is INVALID."
#             )

#         ignored_reasons = {
#             "ocr_processing_failed",
#             "ocr_engines_unavailable",
#             "multiple_cards",
#             "card_not_detected",
#             "national_id_checksum_invalid",
#         }

#         for reason in reasons:

#             if reason in ignored_reasons:
#                 continue

#             if reason.startswith("fields_need_review:"):
#                 continue

#             warning_lines.append(
#                 reason.replace("_", " ")
#             )

#         warning_lines = list(dict.fromkeys(warning_lines))

#     if warning_lines:

#         print("-" * 62)
#         print("WARNINGS")
#         print("-" * 62)

#         for warning in warning_lines:
#             print(f"- {warning}")

#     overall = percent(payload.get("confidence"))

#     # Final assessment.
#     if detected is False or status == "rejected":

#         final_status = "REJECTED"

#         review_summary = (
#             "Not applicable — card was not detected"
#         )

#     elif detected is not True:

#         final_status = "UNABLE TO ASSESS"

#         review_summary = (
#             "Not available — card detection is unknown"
#         )

#     else:

#         final_status = (
#             "REVIEW REQUIRED"
#             if status == "review" or review_fields
#             else status.upper()
#         )

#         if final_status in ("", "UNKNOWN"):
#             final_status = "REVIEW REQUIRED"

#         review_summary = (
#             ", ".join(dict.fromkeys(review_fields))
#             if review_fields
#             else "None"
#         )

#     print("-" * 62)
#     print(f"Final assessment: {final_status}")
#     print(f"Fields requiring review: {review_summary}")
#     print(
#         f"Overall confidence: {overall} "
#         "(operational score, not calibrated accuracy)"
#     )
#     print("=" * 62)


def print_report(payload: dict[str, Any], health: dict[str, Any] | None) -> None:
    """Concise English report with Persian OCR values and one final review line."""

    doc = payload.get("document") or {}
    fields = payload.get("fields") or {}
    status = str(payload.get("status") or "unknown").lower()
    detected = doc.get("detected")

    raw_reasons = payload.get("reasons") or []
    if isinstance(raw_reasons, str):
        reasons = [raw_reasons]
    elif isinstance(raw_reasons, (list, tuple, set)):
        reasons = [str(x) for x in raw_reasons]
    else:
        reasons = []

    reason_set = set(reasons)

    print("\n" + "=" * 62)
    print("                 CARDREADER EXTRACTION REPORT")
    print("=" * 62)
    print(f"{'Card detected':27}: {'YES' if detected is True else 'NO' if detected is False else 'UNKNOWN'}")
    print(f"{'Card detection confidence':27}: {percent(doc.get('confidence'))}")
    print(f"{'Extraction status':27}: {status.upper()}")
    print("-" * 62)
    print("EXTRACTED FIELDS")
    print("-" * 62)

    not_read = []
    review_fields = []
    checksum_invalid = False

    for key, label in FIELDS:
        item = fields.get(key)
        candidate = get_candidate(item)

        if candidate is None or candidate == "":
            display = "Not read"
            not_read.append(label)

            if detected is False:
                reason = "Card not detected."
            elif detected is not True:
                reason = "Card detection not confirmed."
            elif "ocr_processing_failed" in reason_set:
                reason = "OCR processing failed."
            elif "ocr_engines_unavailable" in reason_set:
                reason = "OCR engines unavailable."
            elif isinstance(item, dict):
                confidence = item.get("confidence") or {}
                if confidence.get("engines_with_candidate") == 0:
                    reason = "No readable text returned by OCR."
                elif key in ("birth_date", "expiry_date"):
                    reason = "No valid complete date extracted."
                elif confidence.get("engine_agreement") == 0:
                    reason = "OCR candidates disagree."
                else:
                    reason = "Value failed field validation."
            else:
                reason = "No field value returned by API."

            print(f"{label:27}: {display}")
            print(f"{'':27}  Reason: {reason}")
            continue

        # Preserve Persian OCR values. Do not transliterate.
        print(f"{label:27}: {candidate}")

        if isinstance(item, dict):
            field_status = str(item.get("status") or "").lower()

            if field_status not in ("", "accepted", "verified", "valid"):
                review_fields.append(label)

            if key == "national_id" and item.get("checksum_valid") is False:
                checksum_invalid = True
                review_fields.append(label)

    # Collect unavailable engines without printing a separate warning block.
    unavailable = []

    if isinstance(health, dict) and isinstance(health.get("engines"), list):
        for engine in health["engines"]:
            if (
                isinstance(engine, dict)
                and engine.get("enabled") is True
                and engine.get("ready") is False
            ):
                name = str(engine.get("engine") or "").strip()
                if name:
                    unavailable.append(name)

    unavailable = list(dict.fromkeys(unavailable))

    # One concise final assessment.
    if detected is False or status == "rejected":
        final_review = "Review: NOT APPLICABLE — card not detected."

    elif detected is not True:
        final_review = "Review: REQUIRED — card detection not confirmed."

    else:
        notes = []

        if "ocr_processing_failed" in reason_set:
            notes.append("OCR processing failed")

        if "ocr_engines_unavailable" in reason_set or unavailable:
            engine_names = ", ".join(unavailable) if unavailable else "configured OCR engines"
            notes.append(f"OCR engines unavailable: {engine_names}")

        if not_read:
            notes.append(
                f"{len(not_read)} field(s) not read: " + ", ".join(not_read)
            )

        if checksum_invalid:
            notes.append("National ID checksum invalid")

        if "multiple_cards" in reason_set:
            notes.append("Multiple card candidates detected")

        if review_fields and not not_read:
            notes.append(
                "Values requiring verification: "
                + ", ".join(dict.fromkeys(review_fields))
            )

        if status == "review" and not notes:
            notes.append("API requested manual verification")

        final_review = (
            "Review: REQUIRED — " + "; ".join(notes) + "."
            if notes
            else "Review: NOT REQUIRED."
        )

    print("-" * 62)
    print(final_review)



def request_image(api_url: str, api_key: str, image_path: Path) -> tuple[dict[str, Any], dict[str, Any] | None]:
    headers = {"X-API-Key": api_key} if api_key else {}
    health_data = None
    try:
        response = requests.get(f"{api_url}/health", headers=headers, timeout=8)
        if response.ok:
            try:
                health_data = response.json()
            except ValueError:
                pass
    except requests.RequestException:
        pass

    mime = {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        ".webp": "image/webp", ".bmp": "image/bmp", ".tif": "image/tiff",
        ".tiff": "image/tiff",
    }.get(image_path.suffix.lower(), "application/octet-stream")

    with image_path.open("rb") as image:
        response = requests.post(
            f"{api_url}/v1/extract",
            headers=headers,
            files={"file": (image_path.name, image, mime)},
            timeout=(10, 300),
        )
    if response.status_code in (401, 403):
        raise PermissionError("API key rejected or missing. Check cardreader_client.ini.")
    if not response.ok:
        try:
            detail = json.dumps(response.json(), ensure_ascii=False, indent=2)
        except ValueError:
            detail = response.text[:3000]
        raise RuntimeError(f"API returned HTTP {response.status_code}:\n{detail}")
    try:
        return response.json(), health_data
    except ValueError as exc:
        raise RuntimeError("API did not return valid JSON.") from exc

def save_json_if_requested(payload: dict[str, Any], image_path: Path) -> None:
    answer = input("Save full raw API JSON response? [y/N]: ").strip().lower()
    if answer not in ("y", "yes"):
        return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    default_path = image_path.parent / f"cardreader_result_{stamp}.json"
    typed = input(f"JSON output path [Enter = {default_path}]: ").strip().strip('"')
    output_path = Path(typed).expanduser() if typed else default_path
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"JSON saved: {output_path}")
    except OSError as exc:
        print(f"Could not save JSON: {exc}")

def main() -> int:
    api_url, api_key = read_config()
    print("\n" + "=" * 62)
    print("CardReader | Terminal Image Client v2 — concise English report")
    print(f"API service: {api_url}")
    print("Enter an image path. Type exit to quit.")
    print("=" * 62)

    while True:
        raw = input("\nImage path (or exit): ").strip().strip('"').strip("'")
        if raw.lower() in ("exit", "quit", "q"):
            print("Finished.")
            return 0
        image_path = Path(raw).expanduser()
        if not image_path.is_file():
            print("ERROR: File not found. Check the path and try again.")
            continue

        print("Uploading image and processing. Please wait...")
        try:
            payload, health = request_image(api_url, api_key, image_path)
            print_report(payload, health)
            save_json_if_requested(payload, image_path)
        except PermissionError as exc:
            print(f"AUTHENTICATION ERROR: {exc}")
            retry_key = getpass.getpass("Enter a valid API key (blank to skip): ").strip()
            if retry_key:
                api_key = retry_key
                try:
                    payload, health = request_image(api_url, api_key, image_path)
                    print_report(payload, health)
                    save_json_if_requested(payload, image_path)
                except Exception as retry_exc:
                    print(f"ERROR: {retry_exc}")
        except requests.ConnectionError:
            print(f"ERROR: Cannot connect to {api_url}. Make sure the API service is running and the URL is correct.")
        except requests.Timeout:
            print("ERROR: API request timed out. Check whether the service is still processing.")
        except Exception as exc:
            print(f"ERROR: {exc}")

        print("\nEnter the next image path to continue, or type exit to quit.")

if __name__ == "__main__":
    raise SystemExit(main())