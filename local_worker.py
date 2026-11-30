"""Isolated local OCR worker.

Important safety rule for identity data: literal OCR evidence is preserved and a
value is marked confident only when there is stable within-engine evidence and/or
agreement across independent engines.  Checksum validation never invents digits.
"""
from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

NUMERIC_FIELDS = {"national_id", "birth_date", "expiry_date", "document_number"}
TEXT_FIELDS = {"first_name", "last_name", "father_name", "birth_place"}


def _canonical(raw, name):
    from validation import normalize, DIGIT_MAP
    from presentation import date_value

    raw = str(raw or "").strip()
    if name == "national_id":
        return normalize(raw)
    if name in ("birth_date", "expiry_date"):
        return date_value(raw)
    if name == "document_number":
        value = re.sub(r"[\s\u200c-\u200f\-–]", "", raw.translate(DIGIT_MAP))
        return value if value.isdecimal() and 1 <= len(value) <= 12 else None
    value = raw.translate(str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه"}))
    if name in TEXT_FIELDS:
        if sum(c.isalpha() for c in value) < 2:
            return None
        if any(not (c.isalpha() or c.isspace() or c in "\u200c-") for c in value):
            return None
        value = re.sub(r"\s+", " ", value).strip()
    return value or None


def select_reading(readings, name):
    """Legacy flat-view selector retained for API/tests; new worker uses engine consensus."""
    values = [_canonical(v, name) for v in readings]
    counts = Counter(v for v in values if v is not None)
    if counts:
        best, support = counts.most_common(1)[0]
        text = next(raw for raw, value in zip(readings, values) if value == best)
        ambiguous = len(counts) > 1 or (name in NUMERIC_FIELDS and support < 2)
        return text, ambiguous, dict(counts)
    return ("" if name in TEXT_FIELDS else readings[0] if readings else ""), bool(any(readings)), {}


def _engine_candidate(readings, scores, name):
    """Reduce many preprocessing views to one vote from one OCR engine.

    Choose repeated literal observations before validity checks. Checksums
    never replace a repeated reading, repair a digit or invent a character.
    """
    rows = []
    from validation import checksum_valid
    for index, raw in enumerate(readings):
        value = _canonical(raw, name)
        if value is None:
            continue
        score = float(scores[index]) if index < len(scores) else 0.0
        rows.append((value, str(raw or "").strip(), score, checksum_valid(value) if name == "national_id" else None))
    if not rows:
        return {"value": None, "text": "", "support": 0, "variants": 0, "mean_score": 0.0,
                "stable": False, "checksum_valid": False}

    all_counts = Counter(value for value, _, _, _ in rows)
    selection_rows = rows
    # Count literal observations first. A rare, accidentally checksum-valid
    # misread must not replace the number seen consistently by this model.
    counts = Counter(value for value, _, _, _ in selection_rows)
    top_count = max(counts.values())
    winners = [value for value, count in counts.items() if count == top_count]

    def within_score(value):
        vals = [score for v, _, score, _ in selection_rows if v == value]
        return sum(vals) / len(vals) if vals else 0.0
    best_value = max(winners, key=lambda value: (within_score(value), checksum_valid(value) if name == 'national_id' else False))
    best_rows = [(raw, score, valid) for value, raw, score, valid in selection_rows if value == best_value]
    representative = max(best_rows, key=lambda item: item[1])[0] if best_rows else ""
    mean_score = within_score(best_value)
    support = counts[best_value]
    valid_checksum = bool(name == "national_id" and best_rows and best_rows[0][2])
    variants = len(readings) if name == 'national_id' else len(rows)
    stable = support >= 2 and (name != 'national_id' or support / max(1, variants) > .5)
    return {"value": best_value, "text": representative, "support": support,
            "variants": variants, "mean_score": round(mean_score, 6), "stable": stable,
            "checksum_valid": valid_checksum, "alternatives": dict(all_counts),
            "checksum_filtered": bool(name == "national_id" and selection_rows is not rows)}

def _number_consensus(evidence):
    """Rank literal numeric evidence; checksum only controls acceptance.

    Repeated views are one model's stability, never independent votes. Weak
    Arabic-model guesses cannot outvote strong Persian digit observations.
    No input filename, expected identity or digit repair is used here.
    """
    available = {engine: row for engine, row in evidence.items() if row.get('value')}
    if not available:
        return '', True, {}, evidence, None
    votes = Counter(row['value'] for row in available.values())
    strong = {engine: row for engine, row in available.items()
              if row.get('stable') and row.get('mean_score', 0) >= .90}
    partial = {engine: row for engine, row in available.items() if row.get('mean_score', 0) >= .90}
    voting = strong or partial or available
    counts = Counter(row['value'] for row in voting.values())
    preference = {'persian_crnn': 0, 'paddleocr_v5_arabic': 1, 'bina_rizeh_ppocrv6': 2}
    def rank(value):
        rows = [(engine, row) for engine, row in voting.items() if row['value'] == value]
        stability = max(row['support'] / max(1, row['variants']) for _, row in rows)
        return (-counts[value], -stability, min(preference.get(engine, 99) for engine, _ in rows), value)
    best = min(counts, key=rank)
    source = min((engine for engine, row in voting.items() if row['value'] == best),
                 key=lambda engine: preference.get(engine, 99))
    from validation import checksum_valid
    strong_count = sum(row['value'] == best for row in strong.values())
    ambiguous = not (checksum_valid(best) and strong_count >= 2 and len({r['value'] for r in strong.values()}) == 1)
    return available[source]['text'], ambiguous, dict(votes), evidence, source

def select_engine_consensus(engine_readings, engine_scores, name):
    """Choose one literal reading while keeping uncertainty explicit.

    Each engine has one vote. Names/dates retain the tested field-specific
    ranking. National IDs use stable numeric evidence before checksum checks.
    """
    evidence = {}
    for engine, readings in engine_readings.items():
        evidence[engine] = _engine_candidate(readings, engine_scores.get(engine, []), name)

    if name == 'national_id':
        return _number_consensus(evidence)

    available = {engine: row for engine, row in evidence.items() if row["value"] is not None}
    if not available:
        return "", True, {}, evidence, None

    voting = available

    all_votes = Counter(row["value"] for row in available.values())
    votes = Counter(row["value"] for row in voting.values())
    best_votes = max(votes.values())
    tied_values = [value for value, count in votes.items() if count == best_votes]

    if name in ('birth_date','expiry_date'):
        # Break a vote tie using the recognizer trained for Persian glyphs.
        # An Arabic-script model can confuse printed Persian zero with five.
        # This never repairs digits or removes the disagreement flag.
        preference = ["persian_crnn", "bina_rizeh_ppocrv6", "paddleocr_v5_arabic", "paddle_names"]
    elif name in TEXT_FIELDS:
        preference = ["bina_rizeh_ppocrv6", "paddleocr_v5_arabic", "paddle_names", "persian_crnn"]
    else:
        preference = ["bina_rizeh_ppocrv6", "paddleocr_v5_arabic", "persian_crnn", "paddle_names"]
    rank = {engine: index for index, engine in enumerate(preference)}

    def value_rank(value):
        engines = [engine for engine, row in voting.items() if row["value"] == value]
        best_engine_rank = min((rank.get(engine, 999) for engine in engines), default=999)
        support = sum(int(voting[engine].get("support", 0)) for engine in engines)
        # A weak primary reading must not displace a stable, high-scoring
        # reading from the other primary just because of a fixed model order.
        # This only ranks review text; acceptance still requires engine agreement.
        strong_primary = sum(engine in {'bina_rizeh_ppocrv6','paddleocr_v5_arabic'}
                             and voting[engine].get('stable')
                             and voting[engine].get('mean_score',0) >= .90 for engine in engines)
        strong_date = sum(voting[engine].get('stable') and voting[engine].get('mean_score',0)>=.90
                          for engine in engines)
        quality_rank = strong_primary if name in TEXT_FIELDS else strong_date if name in ('birth_date','expiry_date') else 0
        return (-quality_rank,best_engine_rank,-support,str(value))

    best_value = min(tied_values, key=value_rank)
    agreeing = [engine for engine, row in voting.items() if row["value"] == best_value]
    chosen_engine = min(agreeing, key=lambda engine: rank.get(engine, 999))
    text = voting[chosen_engine]["text"]

    if len(voting) >= 2:
        ambiguous = best_votes < 2
    else:
        ambiguous = not next(iter(voting.values()))["stable"]

    return text, ambiguous, dict(all_votes), evidence, chosen_engine

def _numeric_variants(crop):
    import cv2
    import numpy as np
    from PIL import Image, ImageOps, ImageEnhance

    gray = np.asarray(crop.convert("L"))
    # Upscale tiny ID-card text before local contrast operations. This interpolates
    # existing pixels only; it does not synthesize characters.
    scale = max(1.0, 64.0 / max(1, gray.shape[0]))
    if scale > 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    gaussian = cv2.GaussianBlur(clahe, (0, 0), 1.0)
    unsharp = cv2.addWeighted(clahe, 1.8, gaussian, -0.8, 0)
    denoised = cv2.fastNlMeansDenoising(clahe, None, 5, 7, 21)
    denoise_blur = cv2.GaussianBlur(denoised, (0, 0), 0.85)
    denoise_sharp = cv2.addWeighted(denoised, 1.65, denoise_blur, -0.65, 0)
    _, otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 21, 7)
    return [crop, Image.fromarray(gray), Image.fromarray(clahe), Image.fromarray(unsharp),
            Image.fromarray(denoise_sharp), Image.fromarray(otsu), Image.fromarray(adaptive),
            ImageOps.autocontrast(crop.convert("L"), cutoff=1), ImageEnhance.Contrast(crop).enhance(2)]


def _text_variants(crop):
    from PIL import ImageOps, ImageEnhance
    return [crop, ImageOps.autocontrast(crop.convert("L"), cutoff=1), ImageEnhance.Contrast(crop).enhance(2)]

def _numeric_border_recovery(crop, reader, readings, scores):
    """Retry weak digit transcription with context borders, never digit repair.

    Compare two preprocessing families within the SAME model. A replacement
    needs repeated literal observations and a stronger model score. It still
    remains review-only when the two families read different numbers.
    """
    from PIL import ImageOps
    prior = _engine_candidate(readings, scores, 'national_id')
    if prior.get('stable') and prior.get('mean_score', 0) >= .95:
        return readings, scores, None
    pads = sorted({max(2, round(crop.height * ratio)) for ratio in (.09, .18)})
    observations = _safe_views(reader, [ImageOps.expand(crop, border=pad, fill='white') for pad in pads])
    texts, confidence = [v[0] for v in observations], [v[1] for v in observations]
    retry = _engine_candidate(texts, confidence, 'national_id')
    same = retry.get('value') == prior.get('value')
    use_retry = bool(retry.get('stable') and retry.get('mean_score', 0) >= .90
                     and (same or retry['mean_score'] >= prior.get('mean_score', 0) + .015))
    detail = {'original_readings': readings, 'original_scores': scores,
              'border_readings': texts, 'border_scores': confidence,
              'selected_family': 'border' if use_retry else 'original',
              'changed_value': bool(use_retry and not same)}
    return (texts, confidence, detail) if use_retry else (readings, scores, detail)


def _safe_views(reader, views):
    observations = []
    for view in views:
        try:
            observations.append(reader.read_scored(view))
        except Exception:
            observations.append(('', 0.0))
    return observations


class LockedReader:
    def __init__(self, reader):
        from threading import Lock

        self.reader = reader
        self.name = getattr(reader, 'name', None)
        self.lock = Lock()

    def read_scored(self, image):
        with self.lock:
            return self.reader.read_scored(image)


def _surname_crop_consensus(image, pixels, mobile, names_reader, seed):
    if not seed.get('stable') or not seed.get('value'):
        return None
    left, top, right, bottom = pixels
    step = max(1, round(image.height * .008))
    votes = Counter()
    for dy, pad in ((0, step), (0, -step), (-step, step), (step, step)):
        box = (max(0, left - pad), max(0, top + dy),
               min(image.width, right + pad), min(image.height, bottom + dy))
        if box[0] >= box[2] or box[1] >= box[3]:
            continue
        crop = image.crop(box)
        primary, _ = _safe_views(mobile, [crop])[0]
        secondary, _ = _safe_views(names_reader, [crop])[0]
        candidate = _canonical(primary, 'last_name')
        if candidate and candidate == _canonical(secondary, 'last_name'):
            votes[candidate] += 1
    expected = seed['value']
    return expected if len(votes) == 1 and votes[expected] >= 2 else None


def run(path, readers=None, progress=None):
    from PIL import Image
    from persian_reader import PersianReader
    from validation import checksum_valid

    # One recognizer per OCR process; no optional engine is used.
    reader = LockedReader(PersianReader() if readers is None else readers[0])
    with Image.open(path) as source:
        image = source.convert('RGB')
    spec = json.loads(Path(path + '.json').read_text(encoding='utf-8'))
    spec.pop('__kind__', None)
    spec.pop('__fast_dates__', None)
    fields = {}
    for name, box in spec.items():
        start = time.monotonic()
        w, h = image.size
        pixels = tuple(round(v * (w if i % 2 == 0 else h)) for i, v in enumerate(box))
        crop = image.crop(pixels)
        variants = _numeric_variants(crop) if name in NUMERIC_FIELDS else _text_variants(crop)
        observations = [reader.read_scored(v) for v in variants[:3]]
        texts = [v[0] for v in observations]
        scores = [float(v[1] or 0) for v in observations]
        row = _engine_candidate(texts, scores, name)
        strong = (row.get('value') is not None and row.get('support') == len(observations)
                  and min(scores, default=0) >= .95)
        if name == 'national_id':
            strong = strong and checksum_valid(row['value'])
        if not strong and len(variants) > 3:
            extra = [reader.read_scored(v) for v in variants[3:]]
            texts.extend(v[0] for v in extra)
            scores.extend(float(v[1] or 0) for v in extra)
            row = _engine_candidate(texts, scores, name)
        text = row.get('text', '')
        if name == 'national_id' and not checksum_valid(row.get('value') or ''):
            text = ''
        engine = 'persian_crnn'
        field = {'crop_consensus': None, 'text': text, 'raw_selected_text': row.get('text', ''),
                 'accepted_text': None, 'suggested_text': text or None, 'decision': 'review',
                 'correction': None, 'readings': texts, 'ambiguous': True,
                 'candidate_support': {row['value']: 1} if row.get('value') else {},
                 'source': engine, 'engine_readings': {engine: texts}, 'engine_scores': {engine: scores},
                 'engine_evidence': {engine: row}, 'engine_disagreement': False,
                 'ocr_engine_errors': [], 'numeric_recovery': None,
                 'recognition_path': 'single_crnn', 'note': 'Single engine; human verification required.'}
        fields[name] = field
        if progress:
            progress({'field': name, 'seconds': round(time.monotonic() - start, 2)})
    return fields


if __name__ == "__main__":
    try:
        result = {"ok": True, "fields": run(sys.argv[1])}
    except Exception as exc:
        result = {"ok": False, "error": type(exc).__name__, "message": str(exc)[:700]}
    Path(sys.argv[2]).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
