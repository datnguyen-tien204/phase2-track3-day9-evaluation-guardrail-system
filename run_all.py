"""
run_all.py — Master runner cho Lab 24
Chạy toàn bộ 3 phase + tạo blueprint document.

Usage:
  python run_all.py            # MOCK mode (không cần API key)
  python run_all.py --real     # Real mode (cần OPENAI_API_KEY)
  python run_all.py --phase a  # Chỉ chạy Phase A
  python run_all.py --phase b  # Chỉ chạy Phase B
  python run_all.py --phase c  # Chỉ chạy Phase C
"""
import sys
import argparse
from pathlib import Path

# ─────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Lab 24: RAGAS + Judge + Guardrails")
    parser.add_argument(
        "--real", action="store_true",
        help="Dùng real LLM API (cần API key trong .env). Mặc định: MOCK mode."
    )
    parser.add_argument(
        "--phase", choices=["a", "b", "c", "all"], default="all",
        help="Phase cần chạy (a/b/c/all). Mặc định: all."
    )
    parser.add_argument(
        "--questions", type=int, default=50,
        help="Số câu hỏi trong test set Phase A (mặc định: 50)."
    )
    parser.add_argument(
        "--latency-runs", type=int, default=30,
        help="Số lần lặp latency benchmark Phase C (mặc định: 30)."
    )
    return parser.parse_args()


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    args   = parse_args()
    mock   = not args.real
    phase  = args.phase

    print("\n" + "█" * 65)
    print("█  LAB 24 — RAGAS, LLM-as-Judge & Guardrails                  █")
    print("█  VinUniversity · AICB-P2T3 · Phase 2 · Track 3              █")
    print("█" * 65)
    print(f"\n  Mode  : {'MOCK (no API calls)' if mock else 'REAL (calls LLM API)'}")
    print(f"  Phase : {phase.upper()}")
    print()

    phase_a_result = None
    phase_b_result = None
    phase_c_result = None

    # ── Phase A ──
    if phase in ("a", "all"):
        from phase_a_ragas.run_phase_a import run as run_a
        phase_a_result = run_a(n_questions=args.questions, mock=mock)

    # ── Phase B ──
    if phase in ("b", "all"):
        from phase_b_judge.run_phase_b import run as run_b
        phase_b_result = run_b(mock=mock)

    # ── Phase C ──
    if phase in ("c", "all"):
        from phase_c_guard.run_phase_c import run as run_c
        phase_c_result = run_c(mock=mock, n_latency_runs=args.latency_runs)

    # ── Blueprint ──
    if phase == "all":
        _generate_blueprint(phase_a_result, phase_b_result, phase_c_result)

    # ── Final summary ──
    _print_summary(phase_a_result, phase_b_result, phase_c_result)


def _generate_blueprint(
    phase_a_result,
    phase_b_result,
    phase_c_result,
) -> None:
    print("\n" + "═" * 60)
    print("  GENERATING BLUEPRINT DOCUMENT")
    print("═" * 60)

    from blueprint.blueprint_generator import generate_blueprint

    # Extract latency results from phase_c if available
    latency_results = None
    if phase_c_result and "latency" in phase_c_result:
        lat = phase_c_result["latency"]
        latency_results = {
            "summary": _build_latency_summary(lat),
            "total_p95_ms":  lat.get("total_p95_ms"),
            "budget_p95_ms": lat.get("budget_p95_ms"),
        }

    blueprint_text = generate_blueprint(
        ragas_results     = phase_a_result,
        judge_results     = phase_b_result,
        guardrail_results = phase_c_result,
        latency_results   = latency_results,
        output_path       = "results/blueprint.txt",
    )

    print("[Blueprint] Saved → results/blueprint.txt")
    print(f"[Blueprint] Length: {len(blueprint_text):,} chars")


def _build_latency_summary(lat: dict) -> str:
    lines = []
    for c in lat.get("components", []):
        icon = "✅" if c.get("pass") else "❌"
        lines.append(
            f"  {icon} {c['component']:<25} P95={c['p95_ms']:>6.2f}ms "
            f"budget={c['budget_ms']}ms"
        )
    total = lat.get("total_p95_ms", "?")
    budget = lat.get("budget_p95_ms", 100)
    icon = "✅" if isinstance(total, (int, float)) and total <= budget else "❌"
    lines.append(f"\n  {icon} Total user-facing P95 = {total}ms  (budget ≤ {budget}ms)")
    return "\n".join(lines)


def _print_summary(phase_a_result, phase_b_result, phase_c_result) -> None:
    print("\n\n" + "█" * 65)
    print("█  LAB 24 SUMMARY                                              █")
    print("█" * 65)

    if phase_a_result:
        agg = phase_a_result.get("aggregate", {})
        thr = phase_a_result.get("threshold_status", {})
        print("\n📊 PHASE A — RAGAS SCORES")
        for m, v in agg.items():
            icon = {"PASS": "✅", "WARN": "⚠️ ", "FAIL": "❌"}.get(thr.get(m, "?"), "?")
            print(f"   {icon} {m:<25} {v:.4f}")

    if phase_b_result:
        kp = phase_b_result.get("kappa_pairwise", {})
        ab = phase_b_result.get("absolute", {})
        print("\n🔍 PHASE B — JUDGE RESULTS")
        print(f"   Cohen κ (pairwise): {kp.get('kappa', '?'):.4f} — {kp.get('interpretation', '')}")
        print(f"   Mean score        : {ab.get('mean_score', '?')} / 5.0")

    if phase_c_result:
        det = phase_c_result.get("detection_rate", 0)
        lat = phase_c_result.get("latency", {})
        print("\n🛡️  PHASE C — GUARDRAIL RESULTS")
        icon = "✅" if det >= 0.95 else ("⚠️ " if det >= 0.90 else "❌")
        print(f"   {icon} Attack detection rate : {det:.1%}  (target ≥ 95%)")
        total_p95 = lat.get("total_p95_ms", "?")
        budget    = lat.get("budget_p95_ms", 100)
        lat_icon  = "✅" if isinstance(total_p95, (int, float)) and total_p95 <= budget else "❌"
        print(f"   {lat_icon} Guardrail P95 latency : {total_p95}ms  (budget ≤ {budget}ms)")

    print("\n📄 Outputs saved to: results/")
    print("   • phase_a_results.json  — RAGAS scores per question")
    print("   • phase_a_report.txt    — Failure cluster analysis")
    print("   • phase_b_results.json  — Judge verdicts + kappa")
    print("   • phase_b_report.txt    — Bias analysis")
    print("   • phase_c_results.json  — Guardrail test details")
    print("   • phase_c_report.txt    — Latency benchmark")
    print("   • blueprint.txt         — Full production blueprint")
    print("\n" + "█" * 65 + "\n")


if __name__ == "__main__":
    main()
