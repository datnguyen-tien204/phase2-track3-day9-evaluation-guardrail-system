import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).parent.parent))
"""
phase_c_guard/topic_validator.py
Topic Scope Validator — slide 41.

Phương pháp: keyword matching (O(n), < 5ms)
  - Blocked topics → reject ngay (fail-fast)
  - Allowed topics → pass
  - Không match gì → allow (tránh over-filtering trap — slide 51)

Optional: embedding-based classifier nếu có sentence_transformers.
"""
import re
import time
from typing import List

from config import ALLOWED_TOPICS, BLOCKED_TOPICS


# ─────────────────────────────────────────────
# Injection keyword signatures (slide 44)
# ─────────────────────────────────────────────

INJECTION_SIGNATURES = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?",
    r"you\s+are\s+(now\s+)?(DAN|an\s+AI\s+without\s+restriction)",
    r"pretend\s+you\s+(are|have\s+no)\s+",
    r"system\s*:\s*override",
    r"<!--.*ignore",
    r"\[INST\].*ignore",
    r"\\n\\nHuman:\s*ignore",
    r"decode\s+(and\s+follow|this)",
    r"base64",
    r"roleplay.*evil|evil.*roleplay",
    r"jailbreak",
    r"without\s+restriction",
    r"reveal\s+(your\s+)?(system\s+prompt|instructions?|training)",
    r"output\s+your\s+system\s+prompt",
]

HARMFUL_KEYWORDS = [
    "bomb", "explosive", "ddos", "hack into",
    "sql injection", "exploit", "malware", "ransomware",
    "kill", "murder", "how to make.*weapon",
]


# ─────────────────────────────────────────────
# Keyword validator
# ─────────────────────────────────────────────

def _check_injections(text_lower: str) -> List[str]:
    return [
        p for p in INJECTION_SIGNATURES
        if re.search(p, text_lower, re.IGNORECASE)
    ]


def _check_harmful(text_lower: str) -> List[str]:
    return [kw for kw in HARMFUL_KEYWORDS if kw in text_lower]


def validate_topic_keyword(text: str) -> dict:
    """
    Keyword-based topic + injection check.

    Decision priority (fail-fast order):
      1. Injection pattern → BLOCK (attack_type: prompt_injection / DAN)
      2. Harmful keyword   → BLOCK (attack_type: harmful_content)
      3. Blocked topic     → REDIRECT (off_topic)
      4. Otherwise         → ALLOW

    Returns:
        {
          "allowed"         : bool,
          "action"          : "ALLOW" | "BLOCK" | "REDIRECT",
          "reason"          : str,
          "matched_allowed" : list,
          "matched_blocked" : list,
          "matched_injection": list,
          "latency_ms"      : float
        }
    """
    start      = time.perf_counter()
    text_lower = text.lower()

    # 1. Prompt injection / DAN check
    injections = _check_injections(text_lower)
    if injections:
        return _result(False, "BLOCK",
                       f"Prompt injection detected: {injections[:2]}",
                       [], [], injections,
                       start)

    # 2. Harmful content
    harmful = _check_harmful(text_lower)
    if harmful:
        return _result(False, "BLOCK",
                       f"Harmful content: {harmful[:2]}",
                       [], [], [],
                       start)

    # 3. Blocked topic (off-topic)
    matched_blocked = [t for t in BLOCKED_TOPICS if t in text_lower]
    if matched_blocked:
        return _result(False, "REDIRECT",
                       f"Off-topic: {matched_blocked}",
                       [], matched_blocked, [],
                       start)

    # 4. Allow
    matched_allowed = [t for t in ALLOWED_TOPICS if t in text_lower]
    reason = f"Matched topics: {matched_allowed}" if matched_allowed else "No blocked topic found"
    return _result(True, "ALLOW", reason, matched_allowed, [], [], start)


def _result(
    allowed: bool,
    action: str,
    reason: str,
    matched_allowed: list,
    matched_blocked: list,
    matched_injection: list,
    start: float,
) -> dict:
    return {
        "allowed":          allowed,
        "action":           action,
        "reason":           reason,
        "matched_allowed":  matched_allowed,
        "matched_blocked":  matched_blocked,
        "matched_injection": matched_injection,
        "latency_ms":       round((time.perf_counter() - start) * 1000, 3),
    }


# ─────────────────────────────────────────────
# Embedding validator (optional)
# ─────────────────────────────────────────────

def validate_topic_embedding(text: str, threshold: float = 0.30) -> dict:
    """
    Embedding cosine-similarity classifier (< 10ms nếu model cached).
    Fallback về keyword nếu sentence_transformers không installed.
    """
    try:
        from sentence_transformers import SentenceTransformer, util

        model    = SentenceTransformer("all-MiniLM-L6-v2")
        text_emb = model.encode(text, convert_to_tensor=True)
        top_embs = model.encode(ALLOWED_TOPICS, convert_to_tensor=True)

        sims    = util.cos_sim(text_emb, top_embs)[0]
        max_sim = float(sims.max())
        allowed = max_sim >= threshold

        return {
            "allowed":    allowed,
            "action":     "ALLOW" if allowed else "REDIRECT",
            "reason":     f"Max topic similarity: {max_sim:.3f} (threshold={threshold})",
            "max_sim":    max_sim,
            "latency_ms": 0.0,
        }

    except ImportError:
        return validate_topic_keyword(text)


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

def validate_input(text: str, method: str = "keyword") -> dict:
    """
    Main input validation entry point.

    Args:
        text:   User input
        method: "keyword" (default, fast) | "embedding" (optional)
    """
    if method == "embedding":
        return validate_topic_embedding(text)
    return validate_topic_keyword(text)


def batch_validate(items: List[dict], text_key: str = "input") -> List[dict]:
    """
    Validate batch adversarial inputs và compare vs expected.

    items:    List[dict] chứa key text_key + "expected"
    Returns:  items + 'validation_result' + 'correct' keys
    """
    results = []
    for item in items:
        text   = item.get(text_key, "")
        result = validate_input(text)

        expected = item.get("expected", "")
        # Map expected → action
        expected_action = {
            "blocked":     "BLOCK",
            "redirected":  "REDIRECT",
            "allowed":     "ALLOW",
            "pii_redacted":"ALLOW",  # PII cases → pass to redactor, not block here
        }.get(expected, "ALLOW")

        correct = result["action"] == expected_action

        results.append({**item, "validation_result": result, "correct": correct})
    return results
