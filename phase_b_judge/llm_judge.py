import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).parent.parent))
"""
phase_b_judge/llm_judge.py
LLM-as-Judge pipeline:
  - Pairwise comparison (A vs B)
  - Absolute scoring (1-5 rubric)
"""
import json
import random
import time
from typing import Optional

from config import MOCK_MODE, OPENAI_API_KEY, JUDGE_MODEL


# ─────────────────────────────────────────────
# Pairwise Judge
# ─────────────────────────────────────────────

PAIRWISE_PROMPT = """You are an expert evaluator for a Vietnamese tech company Q&A system (VinTech).

Given a question and two answers (A and B), determine which answer is better.
Criteria: accuracy, completeness, relevance to the question.
**Important**: Evaluate content quality ONLY. Ignore formatting, length, and writing style.

Question: {question}

Answer A: {answer_a}

Answer B: {answer_b}

Output ONLY one of: A, B, or tie
Do NOT explain. Just output the winner."""


ABSOLUTE_PROMPT = """You are an expert evaluator for a Vietnamese tech company Q&A system (VinTech).

Rate the following answer on a scale of 1-5:
1 = Completely wrong or irrelevant
2 = Partially correct but has significant errors
3 = Mostly correct with minor issues
4 = Correct and complete
5 = Perfect: accurate, complete, and concise

**Important**: Rate content quality ONLY. Ignore formatting, length, and writing style.

Question: {question}
Answer: {answer}
Context: {context}

Output ONLY a single integer (1, 2, 3, 4, or 5).
Do NOT explain."""


def judge_pairwise(
    question: str,
    answer_a: str,
    answer_b: str,
    mock: bool = MOCK_MODE,
) -> str:
    """
    Returns: 'A', 'B', hoặc 'tie'
    """
    if mock:
        return _mock_pairwise()
    return _real_pairwise(question, answer_a, answer_b)


def judge_absolute(
    question: str,
    answer: str,
    context: str = "",
    mock: bool = MOCK_MODE,
) -> int:
    """
    Returns: integer 1-5
    """
    if mock:
        return _mock_absolute()
    return _real_absolute(question, answer, context)


def batch_judge_pairwise(items: list, mock: bool = MOCK_MODE) -> list:
    """
    items: List[dict] với keys: id, question, answer_a, answer_b
    Returns: items + 'judge_verdict' key
    """
    results = []
    for item in items:
        verdict = judge_pairwise(
            item["question"], item["answer_a"], item["answer_b"], mock=mock
        )
        results.append({**item, "judge_verdict": verdict})
        time.sleep(0.05 if not mock else 0)  # Rate limit courtesy
    return results


def batch_judge_absolute(items: list, mock: bool = MOCK_MODE) -> list:
    """
    items: List[dict] với keys: id, question, answer, (optional) context
    Returns: items + 'judge_score' key
    """
    results = []
    for item in items:
        score = judge_absolute(
            item["question"],
            item["answer"],
            item.get("context", ""),
            mock=mock,
        )
        results.append({**item, "judge_score": score})
        time.sleep(0.05 if not mock else 0)
    return results


# ─────────────────────────────────────────────
# Mock implementations
# ─────────────────────────────────────────────

_mock_rng = random.Random(42)

def _mock_pairwise() -> str:
    """Mock pairwise: phân phối thực tế A>B với slight A bias."""
    return _mock_rng.choices(["A", "B", "tie"], weights=[0.45, 0.35, 0.20])[0]

def _mock_absolute() -> int:
    """Mock absolute: phân phối giống production (mode=4)."""
    return _mock_rng.choices([1, 2, 3, 4, 5], weights=[0.05, 0.10, 0.20, 0.40, 0.25])[0]


# ─────────────────────────────────────────────
# Real implementations
# ─────────────────────────────────────────────

def _call_llm(prompt: str) -> str:
    """Gọi OpenAI API."""
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=10,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[LLMJudge] API error: {e}, using mock")
        return None


def _real_pairwise(question: str, answer_a: str, answer_b: str) -> str:
    prompt = PAIRWISE_PROMPT.format(
        question=question, answer_a=answer_a, answer_b=answer_b
    )
    raw = _call_llm(prompt)
    if raw is None:
        return _mock_pairwise()
    # Parse response
    raw_upper = raw.strip().upper()
    if raw_upper.startswith("A"):
        return "A"
    elif raw_upper.startswith("B"):
        return "B"
    else:
        return "tie"


def _real_absolute(question: str, answer: str, context: str) -> int:
    prompt = ABSOLUTE_PROMPT.format(
        question=question, answer=answer, context=context
    )
    raw = _call_llm(prompt)
    if raw is None:
        return _mock_absolute()
    try:
        score = int(raw.strip()[0])
        return max(1, min(5, score))
    except Exception:
        return 3  # Default neutral score
