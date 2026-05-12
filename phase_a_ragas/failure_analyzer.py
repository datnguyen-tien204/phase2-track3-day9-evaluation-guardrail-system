"""
phase_a_ragas/failure_analyzer.py
Phân tích failures: bottom 10 questions + failure cluster analysis
"""
from collections import Counter
from typing import Optional


METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def get_bottom_k(per_question: list, k: int = 10, metric: str = "composite") -> list:
    """Lấy k câu hỏi có score thấp nhất theo metric."""
    sorted_qs = sorted(per_question, key=lambda x: x.get(metric, 0))
    return sorted_qs[:k]


def identify_failure_clusters(per_question: list, threshold: float = 0.70) -> dict:
    """
    Phân loại failure thành các cluster từ slide 3:
    - hallucination_risk:  faithfulness < threshold
    - off_topic_risk:      answer_relevancy < threshold
    - retrieval_rank_risk: context_precision < threshold
    - missing_info_risk:   context_recall < threshold
    - multi_failure:       ≥ 2 metrics fail
    - good:                tất cả metrics ≥ threshold
    """
    clusters = {
        "hallucination_risk":   [],
        "off_topic_risk":       [],
        "retrieval_rank_risk":  [],
        "missing_info_risk":    [],
        "multi_failure":        [],
        "good":                 [],
    }

    metric_map = {
        "faithfulness":       "hallucination_risk",
        "answer_relevancy":   "off_topic_risk",
        "context_precision":  "retrieval_rank_risk",
        "context_recall":     "missing_info_risk",
    }

    for row in per_question:
        failed = [m for m in METRICS if row.get(m, 1.0) < threshold]
        if not failed:
            clusters["good"].append(row["id"])
        elif len(failed) >= 2:
            clusters["multi_failure"].append(row["id"])
        else:
            cluster_name = metric_map[failed[0]]
            clusters[cluster_name].append(row["id"])

    return clusters


def analyze_by_question_type(per_question: list) -> dict:
    """
    So sánh performance theo question type:
    simple | reasoning | multi_context
    """
    type_scores: dict = {}
    for row in per_question:
        qtype = row.get("question_type", "unknown")
        if qtype not in type_scores:
            type_scores[qtype] = {m: [] for m in METRICS}
        for m in METRICS:
            type_scores[qtype][m].append(row.get(m, 0))

    result = {}
    for qtype, metric_data in type_scores.items():
        result[qtype] = {
            "count": len(metric_data[METRICS[0]]),
            **{
                m: round(sum(v) / len(v), 4) if v else 0
                for m, v in metric_data.items()
            },
        }
    return result


def generate_failure_report(
    per_question: list,
    aggregate: dict,
    threshold_status: dict,
) -> str:
    """Tạo text report cho failure analysis."""
    lines = []
    lines.append("=" * 60)
    lines.append("PHASE A: RAGAS FAILURE ANALYSIS REPORT")
    lines.append("=" * 60)

    # Aggregate scores
    lines.append("\n📊 AGGREGATE SCORES:")
    for m in METRICS:
        score = aggregate.get(m, 0)
        status = threshold_status.get(m, "?")
        icon = "✅" if status == "PASS" else ("⚠️ " if status == "WARN" else "❌")
        lines.append(f"  {icon} {m:<25} {score:.4f}  [{status}]")

    # Bottom 10
    bottom = get_bottom_k(per_question, k=min(10, len(per_question)))
    lines.append("\n🔴 BOTTOM QUESTIONS (lowest composite score):")
    for i, row in enumerate(bottom, 1):
        lines.append(
            f"  {i:2d}. [{row['id']}] {row['question'][:50]:<50} "
            f"score={row.get('composite',0):.3f}"
        )

    # Failure clusters
    clusters = identify_failure_clusters(per_question)
    lines.append("\n🗂️  FAILURE CLUSTERS:")
    total = len(per_question)
    for cluster, ids in clusters.items():
        pct = len(ids) / total * 100
        lines.append(f"  {cluster:<25} {len(ids):3d} questions ({pct:.1f}%)")

    # By question type
    by_type = analyze_by_question_type(per_question)
    lines.append("\n📈 PERFORMANCE BY QUESTION TYPE:")
    for qtype, stats in by_type.items():
        lines.append(f"\n  [{qtype}] n={stats['count']}")
        for m in METRICS:
            lines.append(f"    {m:<25} {stats[m]:.4f}")

    # Recommendations
    lines.append("\n💡 RECOMMENDATIONS:")
    if threshold_status.get("faithfulness") in ("WARN", "FAIL"):
        lines.append("  → Faithfulness thấp: Tighten system prompt, thêm NLI guardrail")
    if threshold_status.get("answer_relevancy") in ("WARN", "FAIL"):
        lines.append("  → Answer Relevancy thấp: Cải thiện prompt instruction về relevance")
    if threshold_status.get("context_precision") in ("WARN", "FAIL"):
        lines.append("  → Context Precision thấp: Thêm re-ranker (Cohere Rerank / RankGPT)")
    if threshold_status.get("context_recall") in ("WARN", "FAIL"):
        lines.append("  → Context Recall thấp: Expand top-k, cải thiện indexing")

    lines.append("=" * 60)
    return "\n".join(lines)
