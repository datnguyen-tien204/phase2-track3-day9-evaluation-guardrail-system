import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).parent.parent))
"""
phase_a_ragas/ragas_runner.py
Chạy 4 RAGAS metrics: Faithfulness, Answer Relevancy,
Context Precision, Context Recall
"""
import json
import time
import random
from pathlib import Path
from typing import Optional

from config import MOCK_MODE, RAGAS_THRESHOLDS


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

def run_ragas(test_data: list, mock: bool = MOCK_MODE) -> dict:
    """
    Chạy RAGAS evaluation.

    Args:
        test_data: List[dict] với keys: question, answer, contexts, ground_truth
        mock: Dùng mock mode thay vì gọi LLM thật

    Returns:
        {
          "per_question": [...],
          "aggregate": {faithfulness, answer_relevancy, ...},
          "elapsed_sec": float
        }
    """
    print(f"[RAGAS] {'MOCK' if mock else 'REAL'} mode | {len(test_data)} questions")
    start = time.perf_counter()

    if mock:
        result = _mock_evaluate(test_data)
    else:
        result = _real_evaluate(test_data)

    result["elapsed_sec"] = round(time.perf_counter() - start, 2)
    return result


def check_thresholds(aggregate: dict) -> dict:
    """
    So sánh aggregate scores với targets từ slide 20.
    Returns dict của {metric: "PASS"|"WARN"|"FAIL"}
    """
    status = {}
    for metric, thresholds in RAGAS_THRESHOLDS.items():
        score = aggregate.get(metric, 0)
        if score >= thresholds["target"]:
            status[metric] = "PASS"
        elif score >= thresholds["min_ok"]:
            status[metric] = "WARN"
        else:
            status[metric] = "FAIL"
    return status


# ─────────────────────────────────────────────
# Mock Evaluation (không cần API)
# ─────────────────────────────────────────────

def _mock_evaluate(test_data: list) -> dict:
    """
    Mock RAGAS evaluation với điểm deterministic.
    Dùng để test pipeline mà không tốn tiền API.
    """
    rng = random.Random(42)
    METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]

    per_question = []
    for i, item in enumerate(test_data):
        # Simulate realistic score distribution
        base = {
            "faithfulness":      0.70 + rng.random() * 0.25,
            "answer_relevancy":  0.65 + rng.random() * 0.30,
            "context_precision": 0.60 + rng.random() * 0.35,
            "context_recall":    0.65 + rng.random() * 0.30,
        }
        # ~20% questions có vấn đề (hallucination hoặc off-topic)
        if rng.random() < 0.20:
            base["faithfulness"]     *= rng.uniform(0.3, 0.6)
            base["answer_relevancy"] *= rng.uniform(0.4, 0.7)

        row = {
            "id":               item.get("id", f"q{i+1:03d}"),
            "question":         item["question"],
            "question_type":    item.get("question_type", "simple"),
            **{m: round(v, 4) for m, v in base.items()},
            "composite":        round(sum(base.values()) / 4, 4),
        }
        per_question.append(row)

    aggregate = {
        m: round(sum(r[m] for r in per_question) / len(per_question), 4)
        for m in METRICS
    }

    return {"per_question": per_question, "aggregate": aggregate}


# ─────────────────────────────────────────────
# Real Evaluation (gọi LLM API)
# ─────────────────────────────────────────────

def _real_evaluate(test_data: list) -> dict:
    """
    Real RAGAS evaluation sử dụng OpenAI API.
    Yêu cầu: pip install ragas datasets langchain-openai
    """
    try:
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )
        from datasets import Dataset
        from langchain_openai import ChatOpenAI
        from config import OPENAI_API_KEY, JUDGE_MODEL
    except ImportError as e:
        print(f"[RAGAS] Import error: {e}")
        print("[RAGAS] Falling back to mock mode")
        return _mock_evaluate(test_data)

    llm = ChatOpenAI(model=JUDGE_MODEL, api_key=OPENAI_API_KEY, temperature=0)

    dataset = Dataset.from_dict({
        "question":    [d["question"]    for d in test_data],
        "answer":      [d["answer"]      for d in test_data],
        "contexts":    [d["contexts"]    for d in test_data],
        "ground_truth":[d["ground_truth"] for d in test_data],
    })

    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm,
    )

    df = result.to_pandas()
    per_question = []
    for i, row in df.iterrows():
        per_question.append({
            "id":               test_data[i].get("id", f"q{i+1:03d}"),
            "question":         row["question"],
            "question_type":    test_data[i].get("question_type", "simple"),
            "faithfulness":     round(float(row.get("faithfulness", 0)), 4),
            "answer_relevancy": round(float(row.get("answer_relevancy", 0)), 4),
            "context_precision":round(float(row.get("context_precision", 0)), 4),
            "context_recall":   round(float(row.get("context_recall", 0)), 4),
        })
        per_question[-1]["composite"] = round(
            sum([per_question[-1][m] for m in
                 ["faithfulness","answer_relevancy","context_precision","context_recall"]]) / 4, 4
        )

    aggregate = {
        "faithfulness":      round(float(result["faithfulness"]),       4),
        "answer_relevancy":  round(float(result["answer_relevancy"]),   4),
        "context_precision": round(float(result["context_precision"]),  4),
        "context_recall":    round(float(result["context_recall"]),     4),
    }

    return {"per_question": per_question, "aggregate": aggregate}
