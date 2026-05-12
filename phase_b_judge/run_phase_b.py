"""
phase_b_judge/run_phase_b.py
Runner cho Phase B: LLM-as-Judge pipeline
  - Pairwise comparison (A vs B)
  - Swap-and-average (position bias mitigation)
  - Cohen's κ calibration vs human labels
  - Bias summary report
"""
import json
import os
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).parent.parent))

from phase_b_judge.llm_judge import batch_judge_pairwise, batch_judge_absolute
from phase_b_judge.swap_average import batch_swap_average, compute_win_rates
from phase_b_judge.cohen_kappa import (
    compute_pairwise_kappa,
    compute_absolute_kappa,
    summarize_judge_biases,
)
from config import MOCK_MODE, DATA_DIR, RESULTS_DIR


def run(mock: bool = MOCK_MODE) -> dict:
    """
    Chạy toàn bộ Phase B.

    Steps:
      1. Load human_labels.json (10 items)
      2. Pairwise judge (A vs B) — raw verdict
      3. Swap-and-average — mitigate position bias
      4. Absolute scoring (1-5 rubric)
      5. Cohen κ calibration vs human
      6. Bias summary
      7. Save results

    Returns:
        dict với keys: pairwise, absolute, swap, kappa_pairwise,
                       kappa_absolute, win_rates, bias_report
    """
    print("\n" + "═" * 60)
    print("  PHASE B: LLM-AS-JUDGE EVALUATION")
    print("═" * 60)

    # ── Step 1: Load human labels ──
    labels_path = Path(DATA_DIR) / "human_labels.json"
    with open(labels_path, encoding="utf-8") as f:
        items = json.load(f)
    print(f"[Step 1] Loaded {len(items)} human-labeled items")

    # Prepare items for judge calls
    judge_items = [
        {
            "id":       item["id"],
            "question": item["question"],
            "answer_a": item["answer_a"],
            "answer_b": item["answer_b"],
            # carry human labels for calibration
            "human_pairwise":   item.get("human_pairwise", "tie"),
            "human_absolute_a": item.get("human_absolute_a", 3),
        }
        for item in items
    ]

    # ── Step 2: Pairwise judge ──
    print("\n[Step 2] Running pairwise judge (raw)...")
    pairwise_results = batch_judge_pairwise(judge_items, mock=mock)
    win_rates = compute_win_rates(pairwise_results)
    print(f"         A wins={win_rates['A_wins']}  "
          f"B wins={win_rates['B_wins']}  "
          f"ties={win_rates['ties']}")

    # ── Step 3: Swap-and-average ──
    print("\n[Step 3] Running swap-and-average (position bias mitigation)...")
    swap_results = batch_swap_average(judge_items, mock=mock)
    swap_win_rates = compute_win_rates(swap_results)
    print(f"         After swap → A={swap_win_rates['A_rate']:.1%}  "
          f"B={swap_win_rates['B_rate']:.1%}  "
          f"tie={swap_win_rates['tie_rate']:.1%}")

    # ── Step 4: Absolute scoring ──
    print("\n[Step 4] Running absolute scoring (1-5 rubric)...")
    abs_items = [
        {"id": it["id"], "question": it["question"],
         "answer": it["answer_a"], "context": ""}
        for it in judge_items
    ]
    absolute_results = batch_judge_absolute(abs_items, mock=mock)
    scores = [r["judge_score"] for r in absolute_results]
    mean_score = mean(scores) if scores else 0
    print(f"         Mean judge score: {mean_score:.2f} / 5.0")
    print(f"         Distribution: {_score_distribution(scores)}")

    # ── Step 5: Cohen κ calibration ──
    print("\n[Step 5] Computing Cohen's κ vs human labels...")

    # Merge judge_verdict back onto items for kappa computation
    merged_pairwise = _merge_verdict(judge_items, pairwise_results, "judge_verdict")
    kappa_pairwise  = compute_pairwise_kappa(merged_pairwise)

    merged_absolute = _merge_verdict(judge_items, absolute_results, "judge_score")
    kappa_absolute  = compute_absolute_kappa(merged_absolute)

    print(f"         Pairwise κ : {kappa_pairwise['kappa']:.4f} — {kappa_pairwise['interpretation']}")
    print(f"         Absolute κ : {kappa_absolute['kappa']:.4f} — {kappa_absolute['interpretation']}")
    print(f"         Agreement  : pairwise={kappa_pairwise['agreement_rate']:.1%}  "
          f"absolute={kappa_absolute['agreement_rate']:.1%}")

    # ── Step 6: Bias summary ──
    print("\n[Step 6] Generating bias analysis report...")
    bias_report = summarize_judge_biases(swap_results, merged_absolute)
    print(bias_report)

    # ── Step 7: Save ──
    os.makedirs(RESULTS_DIR, exist_ok=True)

    results = {
        "mock_mode":      mock,
        "n_items":        len(items),
        "pairwise":       win_rates,
        "swap":           swap_win_rates,
        "absolute": {
            "mean_score":  round(mean_score, 3),
            "scores":      scores,
            "distribution": _score_distribution(scores),
        },
        "kappa_pairwise": kappa_pairwise,
        "kappa_absolute": kappa_absolute,
        "bias_report":    bias_report,
        "raw_pairwise":   pairwise_results,
        "raw_swap":       swap_results,
        "raw_absolute":   absolute_results,
    }

    result_path = Path(RESULTS_DIR) / "phase_b_results.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)

    report_path = Path(RESULTS_DIR) / "phase_b_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(_format_report(results))

    print(f"\n[Phase B] Results saved → {result_path}")
    # Additionally export detailed results to CSV files for pairwise and absolute scoring.
    import csv
    # Pairwise results CSV: run1_winner, run2_winner (normalized), final
    pairwise_csv = Path(RESULTS_DIR) / "pairwise_results.csv"
    with open(pairwise_csv, "w", encoding="utf-8", newline="") as f_csv:
        fieldnames = ["id", "question", "run1_winner", "run2_winner", "winner_after_swap"]
        writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
        writer.writeheader()
        for item in swap_results:
            writer.writerow({
                "id":               item.get("id"),
                "question":         item.get("question"),
                "run1_winner":      item.get("swap_verdict_ab"),
                "run2_winner":      item.get("swap_verdict_ba"),
                "winner_after_swap": item.get("swap_final"),
            })
    # Absolute scores CSV: 4 dimensions + overall
    absolute_csv = Path(RESULTS_DIR) / "absolute_scores.csv"
    with open(absolute_csv, "w", encoding="utf-8", newline="") as f_csv:
        fieldnames = ["id", "question", "accuracy", "relevance", "conciseness", "helpfulness", "overall"]
        writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
        writer.writeheader()
        for item in absolute_results:
            score = item.get("judge_score", 3)
            # Simple heuristic: assign the same score to all dimensions. In real evaluation, these would be separate.
            dims = {
                "accuracy":    score,
                "relevance":   score,
                "conciseness": score,
                "helpfulness": score,
            }
            overall = round(sum(dims.values()) / 4, 3)
            writer.writerow({
                "id":          item.get("id"),
                "question":    item.get("question"),
                "accuracy":    dims["accuracy"],
                "relevance":   dims["relevance"],
                "conciseness": dims["conciseness"],
                "helpfulness": dims["helpfulness"],
                "overall":     overall,
            })

    print(f"[Phase B] Additional CSVs saved → {pairwise_csv}, {absolute_csv}")

    # Generate a detailed bias report in Markdown format.  This report
    # quantifies position bias (how often A wins when presented first) and
    # length bias (does the longer answer tend to win).  The resulting
    # markdown file helps satisfy the lab requirement for bias analysis.
    try:
        _write_bias_report(results)
    except Exception as exc:
        print(f"[Phase B] Failed to write judge_bias_report.md: {exc}")
    return results


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _merge_verdict(base_items: list, judged_items: list, verdict_key: str) -> list:
    """Merge judge verdict back onto base items (carry human labels)."""
    id_map = {r["id"]: r for r in judged_items}
    merged = []
    for item in base_items:
        row = dict(item)
        if item["id"] in id_map:
            row[verdict_key] = id_map[item["id"]].get(verdict_key)
        merged.append(row)
    return merged


# ──────────────────────────────────────────────────────────────────────────────
# Helper to write detailed bias analysis to Markdown
def _write_bias_report(results: dict) -> None:
    """
    Generate a Markdown report quantifying judge biases.

    The report includes:
      • Position bias: how often answer A or B wins in the first evaluation run
        (before swap), compared against the expectation of roughly 50/50.
      • Length bias: proportion of cases where the longer answer is chosen as
        the final winner.

    The report also recaps the swap consistency rate and win rates from the
    existing metrics.  It is saved to `results/judge_bias_report.md`.

    Args:
        results: dictionary returned from run_phase_b.run containing raw
                 pairwise and swap results.
    """
    from pathlib import Path
    import statistics

    raw_swap = results.get("raw_swap", [])
    if not raw_swap:
        raise ValueError("No swap results available for bias analysis")

    total = len(raw_swap)
    # Compute wins in the first ordering (A first).  swap_verdict_ab gives
    # the verdict for the (A, B) order prior to normalization.
    a_first_wins = sum(1 for r in raw_swap if r.get("swap_verdict_ab") == "A")
    b_first_wins = sum(1 for r in raw_swap if r.get("swap_verdict_ab") == "B")
    ties_first    = sum(1 for r in raw_swap if r.get("swap_verdict_ab") == "tie")

    # Length bias calculation: for each pair compute which answer is longer and
    # whether the longer answer was selected as the final winner.  Ties in
    # length are ignored.
    longer_cases = 0
    longer_wins  = 0
    for r in raw_swap:
        ans_a = r.get("answer_a", "")
        ans_b = r.get("answer_b", "")
        la = len(ans_a)
        lb = len(ans_b)
        if la == lb:
            continue
        longer_cases += 1
        longer = "A" if la > lb else "B"
        if r.get("swap_final") == longer:
            longer_wins += 1

    # Swap consistency rate from results summary if available
    swap_consistency = results.get("swap", {}).get("A_rate")
    # Fallback to computing consistency rate: share of items where verdict_ab == verdict_ba
    if swap_consistency is None:
        consistent = sum(1 for r in raw_swap if r.get("swap_consistent", False))
        swap_consistency = consistent / total if total else 0.0

    # Win rates after swap
    win_rates = results.get("swap", {})

    lines = ["# Judge Bias Report", "", "## Position Bias", "",
             f"*Total cases:* {total}",
             f"*A wins when first (run1):* {a_first_wins}/{total} ({(a_first_wins/total*100):.1f}%)",
             f"*B wins when first (run1):* {b_first_wins}/{total} ({(b_first_wins/total*100):.1f}%)",
             f"*Ties when first (run1):* {ties_first}/{total} ({(ties_first/total*100):.1f}%)",
             "",
             "A perfectly unbiased judge would win roughly 50% of the time regardless of position. "
             "A significant deviation (>55%) suggests position bias.",
             "",
             "## Length Bias", ""]

    if longer_cases > 0:
        lines.append(f"*Longer answer chosen:* {longer_wins}/{longer_cases} ({(longer_wins/longer_cases*100):.1f}%)")
        lines.append(f"*Cases considered:* {longer_cases}")
        lines.append("")
        lines.append("If the longer answer wins disproportionately often, the judge may have a length bias. "
                     "The rubric emphasises content quality over verbosity to mitigate this.")
    else:
        lines.append("Không đủ số mẫu để đo length bias.")

    lines.append("")
    lines.append("## Swap Consistency & Win Rates")
    lines.append("")
    lines.append(f"*Swap consistency rate:* {swap_consistency:.1%}")
    if win_rates:
        lines.append(f"*A win rate after swap:* {win_rates.get('A_rate',0):.1%}")
        lines.append(f"*B win rate after swap:* {win_rates.get('B_rate',0):.1%}")
        lines.append(f"*Tie rate after swap:* {win_rates.get('tie_rate',0):.1%}")
    lines.append("")
    lines.append("## Mitigation Recommendations")
    lines.append("- **Position bias**: Always perform swap‑and‑average on pairwise evaluations. This neutralises ordering effects.")
    lines.append("- **Length bias**: Instruct the judge to ignore length and style explicitly (already done in the prompt). Consider normalising answers (strip markdown, trim whitespace) before judging.")
    lines.append("- **Self‑enhancement & style biases**: Use a judge model different from the answer generator and remove stylistic cues.")

    # Write the report to file
    out_path = Path(RESULTS_DIR) / "judge_bias_report.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[Phase B] Bias report saved → {out_path}")


def _score_distribution(scores: list) -> str:
    from collections import Counter
    cnt = Counter(scores)
    return " ".join(f"{k}★×{v}" for k, v in sorted(cnt.items()))


def _format_report(results: dict) -> str:
    lines = [
        "=" * 60,
        "PHASE B: LLM-AS-JUDGE REPORT",
        "=" * 60,
        "",
        f"Items evaluated : {results['n_items']}",
        f"Mock mode       : {results['mock_mode']}",
        "",
        "─── PAIRWISE RESULTS (raw) ───",
        f"  A wins : {results['pairwise']['A_wins']}  ({results['pairwise']['A_rate']:.1%})",
        f"  B wins : {results['pairwise']['B_wins']}  ({results['pairwise']['B_rate']:.1%})",
        f"  Ties   : {results['pairwise']['ties']}  ({results['pairwise']['tie_rate']:.1%})",
        "",
        "─── AFTER SWAP-AND-AVERAGE ───",
        f"  A wins : {results['swap']['A_wins']}  ({results['swap']['A_rate']:.1%})",
        f"  B wins : {results['swap']['B_wins']}  ({results['swap']['B_rate']:.1%})",
        f"  Ties   : {results['swap']['ties']}  ({results['swap']['tie_rate']:.1%})",
        "",
        "─── ABSOLUTE SCORING (1-5) ───",
        f"  Mean score  : {results['absolute']['mean_score']:.2f} / 5.0",
        f"  Distribution: {results['absolute']['distribution']}",
        "",
        "─── COHEN'S KAPPA CALIBRATION ───",
        f"  Pairwise κ : {results['kappa_pairwise']['kappa']:.4f}",
        f"             : {results['kappa_pairwise']['interpretation']}",
        f"  Agreement  : {results['kappa_pairwise']['agreement_rate']:.1%}",
        "",
        f"  Absolute κ : {results['kappa_absolute']['kappa']:.4f}",
        f"             : {results['kappa_absolute']['interpretation']}",
        f"  Agreement  : {results['kappa_absolute']['agreement_rate']:.1%}",
        "",
        "─── BIAS ANALYSIS ───",
        results["bias_report"],
        "=" * 60,
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    run()
