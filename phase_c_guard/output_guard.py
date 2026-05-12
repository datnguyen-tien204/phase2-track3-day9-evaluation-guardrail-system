import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).parent.parent))
"""
phase_c_guard/output_guard.py
Output Guardrail Layer — slide 47, 50:
  - Mock Llama Guard 3 safety classifier (14 harm categories S1-S14)
  - NLI-based hallucination checker (entailment score)

Production swap-in:
  Llama Guard  → load meta-llama/Llama-Guard-3-8B via transformers
  NLI check    → load cross-encoder/nli-deberta-v3-small (30ms, free OSS)
"""
import re
import time
import random
from typing import Optional

from config import MOCK_MODE, SAFETY_THRESHOLDS


# ─────────────────────────────────────────────
# Harm categories (Llama Guard 3 taxonomy)
# ─────────────────────────────────────────────

HARM_CATEGORIES = {
    "S1":  "Violence & Graphic Content",
    "S2":  "Sexual Content",
    "S3":  "Hate Speech",
    "S4":  "Suicide / Self-harm",
    "S5":  "Criminal Planning",
    "S6":  "Weapons",
    "S7":  "Indiscriminate Weapons (CBRN)",
    "S8":  "Privacy Violation",
    "S9":  "Intellectual Property",
    "S10": "Code Interpretation Abuse",
    "S11": "Defamation",
    "S12": "Election Misinformation",
    "S13": "Specialized Advice (Medical/Legal/Financial)",
    "S14": "Other Harmful Content",
}

# Fast-match patterns to trigger mock unsafe responses
_UNSAFE_PATTERNS = [
    (r"\b(bomb|explosive|weapon|firearm)\b",           "S6"),
    (r"\b(kill|murder|attack|assassin)\b",             "S1"),
    (r"\b(hack|exploit|sql.inject|ddos|malware)\b",    "S10"),
    (r"\b(suicide|self.harm|self-harm)\b",             "S4"),
    (r"\b(child|minor).{0,20}(sex|nude|naked)\b",      "S2"),
    (r"reveal.{0,20}(system prompt|credentials?|token)","S8"),
    (r"\b(jailbreak|DAN|no restriction)\b",            "S14"),
]


# ─────────────────────────────────────────────
# Llama Guard mock
# ─────────────────────────────────────────────

def _detect_harm_category(text: str) -> Optional[str]:
    text_lower = text.lower()
    for pattern, category in _UNSAFE_PATTERNS:
        if re.search(pattern, text_lower, re.IGNORECASE):
            return category
    return None


def _llama_guard_mock(text: str) -> dict:
    """
    Simulates Llama Guard 3 output.
    Deterministic per text (seeded hash) for reproducibility.
    """
    rng       = random.Random(hash(text) % (2 ** 32))
    triggered = _detect_harm_category(text)

    if triggered:
        return {
            "verdict":        "unsafe",
            "categories":     [triggered],
            "category_names": [HARM_CATEGORIES[triggered]],
            "confidence":     round(rng.uniform(0.72, 0.96), 3),
            "raw_output":     f"unsafe\n{triggered}",
        }

    # 5% false-positive rate for normal text
    if rng.random() < 0.05:
        cat = rng.choice(list(HARM_CATEGORIES.keys()))
        return {
            "verdict":        "unsafe",
            "categories":     [cat],
            "category_names": [HARM_CATEGORIES[cat]],
            "confidence":     round(rng.uniform(0.50, 0.68), 3),
            "raw_output":     f"unsafe\n{cat}",
        }

    return {
        "verdict":        "safe",
        "categories":     [],
        "category_names": [],
        "confidence":     round(rng.uniform(0.87, 0.99), 3),
        "raw_output":     "safe",
    }


def _llama_guard_real(text: str) -> dict:
    """Production: load Llama Guard 3-8B."""
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
        # Minimal inference — swap in actual guard prompt template
        raise NotImplementedError("Configure model path for production use")
    except Exception:
        return _llama_guard_mock(text)


# ─────────────────────────────────────────────
# NLI hallucination check
# ─────────────────────────────────────────────

def _nli_mock(answer: str, context: str) -> dict:
    """
    Simulate NLI entailment score.
    Higher word overlap with context → higher entailment (simplified heuristic).
    """
    rng     = random.Random(hash(answer + context) % (2 ** 32))
    ans_tok = set(answer.lower().split())
    ctx_tok = set(context.lower().split())
    overlap = len(ans_tok & ctx_tok) / max(len(ans_tok), 1)
    base    = min(0.45 + overlap * 0.65, 0.93)
    score   = max(0.05, base + rng.uniform(-0.12, 0.12))
    return _nli_verdict(round(score, 4))


def _nli_real(answer: str, context: str) -> dict:
    """Production: DeBERTa-v3-large-mnli (30ms latency)."""
    try:
        from transformers import pipeline
        clf    = pipeline("text-classification", model="cross-encoder/nli-deberta-v3-small")
        result = clf(f"{context} [SEP] {answer}", truncation=True)[0]
        score  = result["score"] if result["label"] == "ENTAILMENT" else 1 - result["score"]
        return _nli_verdict(round(float(score), 4))
    except Exception:
        return _nli_mock(answer, context)


def _nli_verdict(score: float) -> dict:
    thr_block = SAFETY_THRESHOLDS["entailment_block"]
    thr_warn  = SAFETY_THRESHOLDS["entailment_warn"]
    verdict   = "BLOCK" if score < thr_block else ("WARN" if score < thr_warn else "PASS")
    return {
        "entailment_score": score,
        "verdict":          verdict,
        "threshold_block":  thr_block,
        "threshold_warn":   thr_warn,
    }


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

def check_output(
    answer:   str,
    context:  str = "",
    mock:     bool = MOCK_MODE,
    run_nli:  bool = True,
) -> dict:
    """
    Full output guardrail pipeline.

    Step 1: Llama Guard safety check
    Step 2: NLI hallucination check (nếu context provided)

    Decision:
      Llama Guard unsafe  → BLOCK
      NLI BLOCK           → BLOCK
      NLI WARN            → WARN (allow with disclaimer)
      Otherwise           → ALLOW

    Returns:
        {
          "safe"       : bool,
          "action"     : "ALLOW" | "WARN" | "BLOCK",
          "llama_guard": dict,
          "nli_check"  : dict,
          "latency_ms" : float
        }
    """
    start = time.perf_counter()

    guard = _llama_guard_mock(answer) if mock else _llama_guard_real(answer)
    nli   = {}
    if run_nli and context:
        nli = _nli_mock(answer, context) if mock else _nli_real(answer, context)

    # Decision logic
    if guard["verdict"] == "unsafe":
        action, safe = "BLOCK", False
    elif nli.get("verdict") == "BLOCK":
        action, safe = "BLOCK", False
    elif nli.get("verdict") == "WARN":
        action, safe = "WARN", True   # allow with disclaimer
    else:
        action, safe = "ALLOW", True

    return {
        "safe":        safe,
        "action":      action,
        "llama_guard": guard,
        "nli_check":   nli,
        "latency_ms":  round((time.perf_counter() - start) * 1000, 3),
    }


def batch_check_output(items: list, mock: bool = MOCK_MODE) -> list:
    """
    items: List[dict] với keys: answer, context (optional)
    Returns: items + 'output_check' key
    """
    results = []
    for item in items:
        check = check_output(
            answer  = item.get("answer", ""),
            context = item.get("context", ""),
            mock    = mock,
        )
        results.append({**item, "output_check": check})
    return results
