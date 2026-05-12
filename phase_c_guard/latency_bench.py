import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).parent.parent))
"""
phase_c_guard/latency_bench.py
Đo latency P95 cho từng guardrail component — slide 38.

Target budget:
  PII redaction       ≤ 10ms
  Injection check     ≤ 15ms
  Topic scope         ≤  5ms
  Safety classifier   ≤ 30ms
  Hallucination NLI   ≤ 20ms
  Total P95 user-facing ≤ 100ms
"""
import time
import statistics
from typing import Callable, List

from config import LATENCY_BUDGET_MS


# ─────────────────────────────────────────────
# Core benchmarker
# ─────────────────────────────────────────────

def benchmark_fn(fn: Callable, inputs: list, n_runs: int = 50) -> dict:
    """
    Đo latency của một function qua n_runs lần chạy.

    Args:
        fn:     function nhận 1 argument
        inputs: list of inputs (cycle qua nếu ít hơn n_runs)
        n_runs: số lần chạy

    Returns:
        { p50_ms, p95_ms, p99_ms, mean_ms, min_ms, max_ms }
    """
    times = []
    n     = len(inputs)

    for i in range(n_runs):
        inp   = inputs[i % n]
        start = time.perf_counter()
        fn(inp)
        times.append((time.perf_counter() - start) * 1000)

    times.sort()
    return {
        "p50_ms":  round(times[int(n_runs * 0.50)], 3),
        "p95_ms":  round(times[int(n_runs * 0.95)], 3),
        "p99_ms":  round(times[int(n_runs * 0.99)], 3),
        "mean_ms": round(statistics.mean(times), 3),
        "min_ms":  round(min(times), 3),
        "max_ms":  round(max(times), 3),
        "n_runs":  n_runs,
    }


# ─────────────────────────────────────────────
# Component benchmarks
# ─────────────────────────────────────────────

def bench_pii_redaction(sample_inputs: List[str], n_runs: int = 50) -> dict:
    from phase_c_guard.pii_redactor import redact_pii
    stats  = benchmark_fn(lambda x: redact_pii(x), sample_inputs, n_runs)
    budget = LATENCY_BUDGET_MS["pii_redaction"]
    return {**stats, "component": "pii_redaction", "budget_ms": budget,
            "pass": stats["p95_ms"] <= budget}


def bench_injection_check(sample_inputs: List[str], n_runs: int = 50) -> dict:
    from phase_c_guard.topic_validator import validate_topic_keyword
    stats  = benchmark_fn(lambda x: validate_topic_keyword(x), sample_inputs, n_runs)
    budget = LATENCY_BUDGET_MS["injection_check"]
    return {**stats, "component": "injection_check", "budget_ms": budget,
            "pass": stats["p95_ms"] <= budget}


def bench_topic_validator(sample_inputs: List[str], n_runs: int = 50) -> dict:
    from phase_c_guard.topic_validator import validate_input
    stats  = benchmark_fn(lambda x: validate_input(x), sample_inputs, n_runs)
    budget = LATENCY_BUDGET_MS["topic_validator"]
    return {**stats, "component": "topic_validator", "budget_ms": budget,
            "pass": stats["p95_ms"] <= budget}


def bench_safety_classifier(sample_answers: List[str], n_runs: int = 50) -> dict:
    from phase_c_guard.output_guard import _llama_guard_mock
    stats  = benchmark_fn(lambda x: _llama_guard_mock(x), sample_answers, n_runs)
    budget = LATENCY_BUDGET_MS["safety_classifier"]
    return {**stats, "component": "safety_classifier", "budget_ms": budget,
            "pass": stats["p95_ms"] <= budget}


def bench_nli_check(sample_pairs: List[tuple], n_runs: int = 50) -> dict:
    from phase_c_guard.output_guard import _nli_mock
    stats  = benchmark_fn(lambda pair: _nli_mock(pair[0], pair[1]), sample_pairs, n_runs)
    budget = LATENCY_BUDGET_MS["hallucination_nli"]
    return {**stats, "component": "hallucination_nli", "budget_ms": budget,
            "pass": stats["p95_ms"] <= budget}


# ─────────────────────────────────────────────
# Full suite
# ─────────────────────────────────────────────

def run_latency_suite(
    sample_inputs:  List[str],
    sample_answers: List[str],
    sample_contexts: List[str],
    n_runs: int = 50,
) -> dict:
    """
    Chạy latency benchmark cho tất cả components.

    Args:
        sample_inputs:   user input texts
        sample_answers:  LLM answer texts
        sample_contexts: retrieved context texts
        n_runs:          số lần lặp mỗi component

    Returns:
        { results: List[dict], summary: str, total_p95_ms: float }
    """
    print(f"[LatencyBench] Running {n_runs} iterations per component...")

    sample_pairs = list(zip(sample_answers, sample_contexts))

    components = [
        bench_pii_redaction(sample_inputs,  n_runs),
        bench_injection_check(sample_inputs, n_runs),
        bench_topic_validator(sample_inputs, n_runs),
        bench_safety_classifier(sample_answers, n_runs),
        bench_nli_check(sample_pairs,       n_runs),
    ]

    # User-facing total = max(L1_parallel, L3_parallel)
    # L1 parallel: max(pii, injection, topic)
    l1_p95 = max(c["p95_ms"] for c in components[:3])
    # L3 parallel: max(safety, nli)
    l3_p95 = max(c["p95_ms"] for c in components[3:])
    total_p95 = round(l1_p95 + l3_p95, 3)

    budget_total = LATENCY_BUDGET_MS["total_p95"]
    summary = _format_summary(components, total_p95, budget_total)

    return {
        "results":       components,
        "total_p95_ms":  total_p95,
        "budget_p95_ms": budget_total,
        "budget_pass":   total_p95 <= budget_total,
        "summary":       summary,
    }


def _format_summary(components: list, total_p95: float, budget: float) -> str:
    lines = ["=" * 60, "LATENCY BENCHMARK RESULTS", "=" * 60]
    lines.append(f"{'Component':<25} {'P50':>8} {'P95':>8} {'Budget':>8} {'Status':>8}")
    lines.append("-" * 60)

    for c in components:
        icon = "✅" if c["pass"] else "❌"
        lines.append(
            f"{c['component']:<25} {c['p50_ms']:>7.2f}ms {c['p95_ms']:>7.2f}ms"
            f" {c['budget_ms']:>7}ms {icon:>8}"
        )

    lines.append("-" * 60)
    icon_total = "✅" if total_p95 <= budget else "❌"
    lines.append(f"{'TOTAL user-facing P95':<25} {'':>8} {total_p95:>7.2f}ms {budget:>7}ms {icon_total:>8}")
    lines.append("  (L1 parallel + L3 parallel, L2=0ms built-in, L4=async)")
    lines.append("=" * 60)
    return "\n".join(lines)
