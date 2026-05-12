import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).parent.parent))
"""
phase_b_judge/swap_average.py
Swap-and-average: mitigate position bias (Bias #1 từ slide 25)

Pattern:
  1. Eval (A, B) → verdict1
  2. Eval (B, A) → verdict2 (swap)
  3. Aggregate: nếu consistent → dùng verdict; nếu conflicting → 'tie'
"""
from phase_b_judge.llm_judge import judge_pairwise
from config import MOCK_MODE


def swap_and_average_pairwise(
    question: str,
    answer_a: str,
    answer_b: str,
    mock: bool = MOCK_MODE,
) -> dict:
    """
    Chạy pairwise judge 2 lần với thứ tự swap.

    Returns:
        {
          "verdict_ab": "A"|"B"|"tie",   # lần 1: A trước B
          "verdict_ba": "A"|"B"|"tie",   # lần 2: B trước A (normalized về A/B space)
          "final":      "A"|"B"|"tie",   # final decision sau khi aggregate
          "consistent": bool             # True nếu cả hai lần agree
        }
    """
    # Lần 1: (A, B)
    v_ab = judge_pairwise(question, answer_a, answer_b, mock=mock)

    # Lần 2: (B, A) — swap positions
    v_ba_raw = judge_pairwise(question, answer_b, answer_a, mock=mock)

    # Normalize v_ba về A/B space: nếu judge nói "A" (khi B là vị trí đầu)
    # thực ra là chọn B (từ góc nhìn original)
    v_ba_normalized = _flip(v_ba_raw)

    # Aggregate
    if v_ab == v_ba_normalized:
        final = v_ab
        consistent = True
    elif v_ab == "tie" or v_ba_normalized == "tie":
        final = v_ab if v_ba_normalized == "tie" else v_ba_normalized
        consistent = False
    else:
        # Conflicting votes → tie
        final = "tie"
        consistent = False

    return {
        "verdict_ab":       v_ab,
        "verdict_ba_raw":   v_ba_raw,
        "verdict_ba":       v_ba_normalized,
        "final":            final,
        "consistent":       consistent,
    }


def batch_swap_average(items: list, mock: bool = MOCK_MODE) -> list:
    """
    Chạy swap-and-average cho batch items.

    items: List[dict] với keys: id, question, answer_a, answer_b
    Returns: items + swap_result keys
    """
    results = []
    consistent_count = 0

    for item in items:
        swap_result = swap_and_average_pairwise(
            item["question"],
            item["answer_a"],
            item["answer_b"],
            mock=mock,
        )
        if swap_result["consistent"]:
            consistent_count += 1

        results.append({
            **item,
            **{f"swap_{k}": v for k, v in swap_result.items()},
        })

    consistency_rate = consistent_count / len(items) if items else 0
    print(f"[SwapAverage] Consistency rate: {consistency_rate:.1%} ({consistent_count}/{len(items)})")
    print(f"[SwapAverage] Note: low consistency → judge has high position bias")

    return results


def compute_win_rates(swap_results: list) -> dict:
    """
    Tính win rate của A vs B sau swap-and-average.
    """
    verdicts = [r.get("swap_final", r.get("judge_verdict", "tie")) for r in swap_results]
    n = len(verdicts)
    a_wins = verdicts.count("A")
    b_wins = verdicts.count("B")
    ties   = verdicts.count("tie")

    return {
        "total":    n,
        "A_wins":   a_wins,
        "B_wins":   b_wins,
        "ties":     ties,
        "A_rate":   round(a_wins / n, 3) if n else 0,
        "B_rate":   round(b_wins / n, 3) if n else 0,
        "tie_rate": round(ties   / n, 3) if n else 0,
    }


def _flip(verdict: str) -> str:
    """Flip A↔B (vì positions đã swap)."""
    if verdict == "A":
        return "B"
    if verdict == "B":
        return "A"
    return "tie"
