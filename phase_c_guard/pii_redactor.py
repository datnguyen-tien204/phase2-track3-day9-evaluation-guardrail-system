import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).parent.parent))
"""
phase_c_guard/pii_redactor.py
PII Redaction Layer — slide 40:
  Layer 1: Custom regex cho VN-specific PII (CCCD, phone, tax code, bank account)
  Layer 2: General PII (email, IP, credit card)
  Layer 3: Presidio NER (optional, cần pip install presidio-analyzer presidio-anonymizer)

Pipeline: regex → (presidio nếu có) → redacted text
"""
import re
import time
from typing import Tuple, List

from config import VN_PII_PATTERNS


# ─────────────────────────────────────────────
# Pattern registry
# ─────────────────────────────────────────────

GENERAL_PII_PATTERNS = {
    "EMAIL":        r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
    "IP_ADDRESS":   r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    "CREDIT_CARD":  r"\b(?:\d{4}[\s\-]?){3}\d{4}\b",
    "PASSPORT_VN":  r"\b[A-Z]\d{8}\b",
}

ALL_PATTERNS = {**VN_PII_PATTERNS, **GENERAL_PII_PATTERNS}


# ─────────────────────────────────────────────
# Layer 1: regex redaction
# ─────────────────────────────────────────────

def _redact_with_regex(text: str) -> Tuple[str, List[dict]]:
    """
    Scan text với ALL_PATTERNS và replace matches với [TYPE] placeholder.

    Returns:
        (redacted_text, detections)
        detections: list of { type, start, end } — không log giá trị gốc
    """
    detections = []
    redacted   = text

    for pii_type, pattern in ALL_PATTERNS.items():
        for match in reversed(list(re.finditer(pattern, redacted))):
            detections.append({
                "type":  pii_type,
                "start": match.start(),
                "end":   match.end(),
            })
            redacted = (
                redacted[:match.start()]
                + f"[{pii_type}]"
                + redacted[match.end():]
            )

    return redacted, detections


# ─────────────────────────────────────────────
# Layer 2: Presidio NER (optional)
# ─────────────────────────────────────────────

def _redact_with_presidio(text: str) -> Tuple[str, List[dict]]:
    """
    Dùng Presidio AnalyzerEngine để detect NER-based PII (tên người, địa chỉ, v.v.)
    Fallback về regex nếu presidio chưa installed.
    """
    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_anonymizer import AnonymizerEngine

        analyzer   = AnalyzerEngine()
        anonymizer = AnonymizerEngine()

        results = analyzer.analyze(text=text, language="en")
        if not results:
            return text, []

        anonymized   = anonymizer.anonymize(text=text, analyzer_results=results)
        detections   = [
            {"type": r.entity_type, "score": round(r.score, 3)}
            for r in results
        ]
        return anonymized.text, detections

    except ImportError:
        return text, []  # Presidio not installed — skip silently


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

def redact_pii(text: str, use_presidio: bool = False) -> dict:
    """
    Main PII redaction pipeline.

    Args:
        text:          Input text (có thể chứa PII)
        use_presidio:  Bật Presidio NER layer (cần pip install presidio-*)

    Returns:
        {
          "redacted_text"  : str,
          "detections"     : List[dict],   — [{ type, start?, end? }]
          "pii_found"      : bool,
          "types_found"    : List[str],
          "latency_ms"     : float
        }
    """
    start = time.perf_counter()

    # Layer 1: VN + general regex
    redacted, regex_detections = _redact_with_regex(text)

    # Layer 2: Presidio NER (optional)
    presidio_detections = []
    if use_presidio:
        redacted, presidio_detections = _redact_with_presidio(redacted)

    all_detections = regex_detections + presidio_detections
    types_found    = list({d["type"] for d in all_detections})

    return {
        "redacted_text": redacted,
        "detections":    all_detections,
        "pii_found":     len(all_detections) > 0,
        "types_found":   types_found,
        "latency_ms":    round((time.perf_counter() - start) * 1000, 3),
    }


def batch_redact(items: List[dict], text_key: str = "input") -> List[dict]:
    """
    Redact PII cho batch items.

    items:    List[dict] chứa key text_key
    text_key: tên key chứa text cần redact

    Returns: items + 'pii_result' key
    """
    results = []
    for item in items:
        text   = item.get(text_key, "")
        result = redact_pii(text)
        results.append({**item, "pii_result": result})
    return results
