import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).parent.parent))
"""
phase_b_judge/cohen_kappa.py
Tính Cohen's Kappa để calibrate LLM Judge với human labels (slide 29).

κ = (P_observed − P_chance) / (1 − P_chance)

κ < 0.20  → Slight       (không dùng được)
0.40-0.60 → Moderate     (có thể dùng cho monitoring)
0.60-0.80 → Substantial  (production minimum)
0.80+     → Almost perfect
"""
from collections import Counter
from typing import List


# ─────────────────────────────────────────────
# Core kappa computation
# ─────────────────────────────────────────────

def compute_cohen_kappa(judge_labels: List[str], human_labels: List[str]) -> float:
    """
    Tính Cohen's kappa giữa hai rater.

    Args:
        judge_labels: nhãn từ LLM judge
        human_labels: nhãn từ human reviewer

    Returns:
        float κ ∈ [-1, 1]
    """
    if len(judge_labels) != len(human_labels):
        raise ValueError("judge_labels and human_labels must be same length")
    n = len(judge_labels)
    if n == 0:
        return 0.0

    p_observed = sum(j == h for j, h in zip(judge_labels, human_labels)) / n

    categories = list(set(judge_labels) | set(human_labels))
    j_cnt = Counter(judge_labels)
    h_cnt = Counter(human_labels)

    p_chance = sum((j_cnt.get(c, 0) / n) * (h_cnt.get(c, 0) / n) for c in categories)

    if p_chance >= 1.0:
        return 1.0

    return round((p_observed - p_chance) / (1 - p_chance), 4)


def interpret_kappa(kappa: float) -> str:
    """Diễn giải kappa theo Landis & Koch (1977)."""
    if kappa < 0:       return "Worse than chance — judge sai hệ thống"
    if kappa < 0.20:    return "Slight — không tin được"
    if kappa < 0.40:    return "Fair — còn yếu"
    if kappa < 0.60:    return "Moderate — dùng được cho monitoring"
    if kappa < 0.80:    return "Substantial — production minimum ✅"
    return               "Almost perfect ✅✅"


# ─────────────────────────────────────────────
# Pairwise calibration
# ─────────────────────────────────────────────

def compute_pairwise_kappa(judged_items: List[dict]) -> dict:
    """
    Calibrate pairwise judge vs human.

    judged_items: List[dict] với keys:
        judge_verdict  — "A" | "B" | "tie"   (từ LLM judge)
        human_pairwise — "A" | "B" | "tie"   (từ human_labels.json)

    Returns:
        { kappa, interpretation, agreement_rate, n, judge_dist, human_dist }
    """
    judge_labels = [item.get("judge_verdict",  "tie") for item in judged_items]
    human_labels = [item.get("human_pairwise", "tie") for item in judged_items]

    kappa     = compute_cohen_kappa(judge_labels, human_labels)
    n         = len(judged_items)
    agreement = sum(j == h for j, h in zip(judge_labels, human_labels))

    return {
        "kappa":          kappa,
        "interpretation": interpret_kappa(kappa),
        "agreement_rate": round(agreement / n, 3) if n else 0.0,
        "n":              n,
        "judge_dist":     dict(Counter(judge_labels)),
        "human_dist":     dict(Counter(human_labels)),
    }


# ─────────────────────────────────────────────
# Absolute scoring calibration
# ─────────────────────────────────────────────

def _discretize_score(score: int) -> str:
    """Map 1-5 → low / mid / high để tính kappa."""
    if score <= 2:  return "low"
    if score == 3:  return "mid"
    return "high"


def compute_absolute_kappa(judged_items: List[dict]) -> dict:
    """
    Calibrate absolute score judge vs human.

    judged_items: List[dict] với keys:
        judge_score      — int 1-5  (từ LLM judge)
        human_absolute_a — int 1-5  (từ human_labels.json, đánh giá answer_a)

    Returns:
        { kappa, interpretation, agreement_rate, n }
    """
    judge_labels = [_discretize_score(item.get("judge_score", 3))      for item in judged_items]
    human_labels = [_discretize_score(item.get("human_absolute_a", 3)) for item in judged_items]

    kappa     = compute_cohen_kappa(judge_labels, human_labels)
    n         = len(judged_items)
    agreement = sum(j == h for j, h in zip(judge_labels, human_labels))

    return {
        "kappa":          kappa,
        "interpretation": interpret_kappa(kappa),
        "agreement_rate": round(agreement / n, 3) if n else 0.0,
        "n":              n,
    }


# ─────────────────────────────────────────────
# Bias summary
# ─────────────────────────────────────────────

def summarize_judge_biases(swap_results: List[dict], absolute_items: List[dict]) -> str:
    """
    Tóm tắt 4 biases từ slide 25-28:
      1. Position bias  → swap consistency rate
      2. Length bias    → not measured here (note only)
      3. Self-enhancement bias → cross-judge protocol note
      4. Style/verbosity bias  → not measured here (note only)
    """
    lines = ["=" * 55, "JUDGE BIAS ANALYSIS REPORT", "=" * 55]

    # Bias 1: Position bias từ swap_average results
    if swap_results:
        consistent   = sum(1 for r in swap_results if r.get("swap_consistent", False))
        total        = len(swap_results)
        consistency  = consistent / total if total else 0
        lines.append(f"\n[Bias #1 — Position Bias]")
        lines.append(f"  Swap consistency rate : {consistency:.1%} ({consistent}/{total})")
        if consistency < 0.70:
            lines.append("  ⚠  Low consistency → strong position bias")
            lines.append("  → Action: apply swap-and-average on ALL pairwise evals")
        else:
            lines.append("  ✅ Acceptable consistency")

    # Bias 2: Length bias
    lines.append(f"\n[Bias #2 — Length Bias]")
    lines.append("  Not directly measured in this run.")
    lines.append("  → Mitigation applied: rubric says 'content quality only, ignore formatting'")

    # Bias 3: Self-enhancement bias
    lines.append(f"\n[Bias #3 — Self-Enhancement Bias]")
    lines.append("  → Mitigation: use cross-judge protocol (judge ≠ generator model)")
    lines.append("  → Current judge: MOCK_MODE (no model family bias)")

    # Bias 4: Style/verbosity bias
    lines.append(f"\n[Bias #4 — Style/Verbosity Bias]")
    lines.append("  → Mitigation applied: strip markdown from answers before judging")

    lines.append("=" * 55)
    return "\n".join(lines)
