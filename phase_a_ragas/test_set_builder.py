"""
phase_a_ragas/test_set_builder.py
Build synthetic test set với 3 distributions:
  - simple (50%): Q trực tiếp từ 1 chunk
  - reasoning (25%): Q cần inference
  - multi_context (25%): Q cần combine ≥ 2 chunks
"""
import json
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).parent.parent))
import random

from config import MOCK_MODE, OPENAI_API_KEY, OPENAI_BASE_URL, JUDGE_MODEL


def build_test_set(
    docs: list,
    n: int = 50,
    distribution: dict = None,
    mock: bool = MOCK_MODE,
    seed: int = 42,
    mock_per_type: int = 150,
) -> list:
    """
    Tạo test set từ domain documents.

    Args:
        docs:         List of document dicts (from sample_docs.json)
        n:            Số lượng questions cho real mode
        distribution: {'simple': 0.5, 'reasoning': 0.25, 'multi_context': 0.25}
        mock:         Dùng mock generation thay vì LLM
        seed:         Random seed
        mock_per_type: Số sample mỗi question type trong mock mode

    Returns:
        List[dict] — RAGAS format với id, question, answer, contexts, ground_truth
    """
    if distribution is None:
        distribution = {"simple": 0.50, "reasoning": 0.25, "multi_context": 0.25}

    # Determine how many questions per type based on requested n and distribution.
    # We round each category count then adjust simple to ensure total equals n.
    counts = {
        "simple":        round(n * distribution["simple"]),
        "reasoning":     round(n * distribution["reasoning"]),
        "multi_context": round(n * distribution["multi_context"]),
    }
    # Adjust rounding error by adding/subtracting from simple type
    diff = n - sum(counts.values())
    counts["simple"] += diff

    if mock:
        # In mock mode, build a synthetic dataset according to counts rather than
        # a fixed number per type. This aligns with the lab requirement of a
        # 50‑question test set with a 50/25/25 distribution.  When a real API
        # key is present, you can still trigger the AI builder via OPENAI_API_KEY.
        print(f"[TestSetBuilder] Building mock test set with distribution counts: {counts}")
        return _mock_build(docs, counts, seed)

    print(f"[TestSetBuilder] Building {n} questions: {counts}")
    return _llm_build(docs, counts)


# ─────────────────────────────────────────────
# Mock Builder
# ─────────────────────────────────────────────

def _mock_build(docs: list, counts: dict, seed: int = 42) -> list:
    """
    Build a mock test set by expanding templates from sample_test_set.json.

    Unlike the original implementation which generated a fixed number of
    questions per type (150), this version respects the `counts` dict.
    Each question type will be populated with exactly `counts[qtype]` items.
    If an OpenAI API key is provided the AI builder is attempted first, but
    falls back to the offline template expansion on failure.
    """
    # Attempt to use the AI builder if an API key is available.  We pass the
    # per‑type count for the AI generator so it knows how many examples to
    # produce for each category.  Should the API call fail or no key is
    # defined, we fall back to the deterministic offline builder.
    if OPENAI_API_KEY:
        try:
            # Build using AI; each type will be expanded to counts[qtype]
            # per_type_count acts as the number of items per type in the AI builder.
            # We choose the maximum across counts to avoid repeated API calls, but
            # the result will be sliced down in the _ai_build function.
            max_per_type = max(counts.values()) if counts else 0
            return _ai_build(docs, counts, seed, per_type_count=max_per_type)
        except Exception as exc:
            print(f"[TestSetBuilder] AI generation failed, falling back to template expansion: {exc}")

    # No API available or AI build failed → fallback
    return _fallback_build(counts, seed)


def _fallback_build(counts: dict, seed: int = 42) -> list:
    """
    Deterministic offline fallback when no API is available.

    This function expands a local bank of sample QA templates to produce a
    synthetic test set.  It respects the `counts` dict specifying how many
    questions of each type to generate.  Questions are shuffled to mix types
    before assigning sequential IDs.
    """
    rng = random.Random(seed)
    sample_path = _Path(__file__).parent.parent / "data" / "sample_test_set.json"
    with open(sample_path, encoding="utf-8-sig") as f:
        samples = json.load(f)

    result = []
    q_id = 1

    for qtype, count in counts.items():
        # Collect templates that match the desired question type; if none are
        # available fall back to the entire sample set.
        type_samples = [s for s in samples if s.get("question_type") == qtype] or samples
        shuffled_templates = type_samples.copy()
        rng.shuffle(shuffled_templates)

        # Generate exactly `count` items for this question type.  Cycle
        # through the shuffled templates if count exceeds the number of
        # available templates.
        for i in range(count):
            template = shuffled_templates[i % len(shuffled_templates)]
            row = {
                "id":             f"q{q_id:03d}",
                "question_type":  qtype,
                # Include the question type and index to ensure diversity; the
                # original question text is kept intact.
                "question":       f"{template['question']} ({qtype} {i+1})",
                "answer":         template["answer"],
                "contexts":       template["contexts"],
                "ground_truth":   template["ground_truth"],
            }
            result.append(row)
            q_id += 1

    # Shuffle to mix question types then reassign sequential IDs for clarity
    rng.shuffle(result)
    for i, row in enumerate(result):
        row["id"] = f"q{i+1:03d}"
    return result


def _ai_build(docs: list, counts: dict, seed: int = 42, per_type_count: int = 150) -> list:
    """
    Use OpenAI HTTP API to synthesize diverse rows in small batches.

    This helper generates test questions for each question type.  In the
    original implementation a fixed `per_type_count` of 150 items per
    category was requested from the LLM and later truncated.  To better
    honour the requested distribution in `counts`, this function now
    generates at least as many examples as the maximum requested count and
    then slices the generated list down to `counts[qtype]` for each
    question type.  If `counts` is empty the original `per_type_count` is
    used as a fallback.
    """
    import requests
    from collections import defaultdict

    rng = random.Random(seed)

    docs_by_category = defaultdict(list)
    for d in docs:
        docs_by_category[d.get("category", "general")].append(d)

    topic_map = {
        "simple": ["company_info", "product", "policy", "financial", "technical", "hr"],
        "reasoning": ["financial", "policy", "technical", "hr", "company_info"],
        "multi_context": ["company_info", "product", "policy", "financial", "technical", "hr"],
    }

    batch_size = 5
    result = []
    q_id = 1
    # Determine the maximum number of samples needed for any type.  This is
    # used as the requested batch size for the API, ensuring we have enough
    # generated items to slice down to each type’s desired count.  Fallback
    # to the provided per_type_count if counts is empty.
    max_count = max(counts.values()) if counts else per_type_count
    for qtype in counts.keys():
        generated = []
        target_count = counts.get(qtype, per_type_count)
        # Compute the number of batches needed to cover the maximum count
        n_batches = (max_count + batch_size - 1) // batch_size
        for batch_index in range(n_batches):
            current_count = min(batch_size, max_count - batch_index * batch_size)
            if current_count <= 0:
                continue
            generated.extend(
                _build_ai_batch(
                    requests_module=requests,
                    qtype=qtype,
                    docs_by_category=docs_by_category,
                    categories=topic_map[qtype],
                    batch_count=current_count,
                    seed=seed + batch_index,
                    batch_index=batch_index,
                )
            )

        # If the API returned fewer items than requested, raise an error
        if len(generated) < target_count:
            raise RuntimeError(
                f"AI returned only {len(generated)} items for {qtype}, expected {target_count}"
            )
        # Slice down to the requested number of examples for this type
        selected = generated[:target_count]
        for row in selected:
            row["id"] = f"q{q_id:03d}"
            result.append(row)
            q_id += 1

    rng.shuffle(result)
    for i, row in enumerate(result):
        row["id"] = f"q{i+1:03d}"
    return result


def _build_ai_batch(requests_module, qtype: str, docs_by_category: dict, categories: list, batch_count: int, seed: int, batch_index: int) -> list:
    """Generate one small batch and parse a delimiter-separated response."""
    facts = []
    for cat in categories:
        for d in docs_by_category.get(cat, []):
            facts.append(f"[{cat}] {d['title']}: {d['content']}")
    facts_text = "\n".join(facts)

    system_prompt = (
        "You are generating evaluation data for a Vietnamese RAG benchmark. "
        "Return only plain text lines. No markdown, no JSON, no commentary. "
        "Every item must be grounded in the provided facts."
    )
    user_prompt = f"""
Generate exactly {batch_count} unique Vietnamese QA rows for question_type='{qtype}'.

Return exactly {batch_count} lines.
Each line must use this format exactly:
question_type|||question|||answer|||answer_bad|||contexts|||ground_truth

Rules:
- question_type must be '{qtype}'.
- Use ';;' between multiple context snippets inside the contexts field.
- Keep questions diverse in wording and length.
- Keep answers concise and factual.
- answer_bad must be plausible but wrong.
- ground_truth should restate the correct answer.
- Use only the facts below; do not invent new company data.
- Do not include numbering, bullets, markdown, or extra text.

Facts:
{facts_text}
""".strip()

    attempts = []
    for attempt in range(5):
        payload = {
            "model": JUDGE_MODEL,
            "temperature": 0.2,
            "max_tokens": 2500,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt + f"\n\nSeed hint: {seed + attempt} | batch {batch_index + 1}"},
            ],
        }
        response = requests_module.post(
            f"{OPENAI_BASE_URL.rstrip('/')}/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENAI_API_KEY}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        attempts.append(content)

        try:
            rows = []
            for line in str(content).splitlines():
                line = line.strip()
                if not line or "|||" not in line:
                    continue
                parts = [p.strip() for p in line.split("|||", 5)]
                if len(parts) != 6:
                    continue
                item_qtype, question, answer, answer_bad, contexts, ground_truth = parts
                if item_qtype != qtype:
                    continue
                rows.append({
                    "question_type": qtype,
                    "question": question,
                    "answer": answer,
                    "answer_bad": answer_bad,
                    "contexts": [c.strip() for c in contexts.split(";;") if c.strip()],
                    "ground_truth": ground_truth,
                })
            if len(rows) != batch_count:
                raise ValueError(f"Invalid item count: {len(rows)}")
            return rows
        except Exception:
            continue

    raise RuntimeError(f"Failed to parse AI output for {qtype}. Last response: {str(attempts[-1])[:500]}")


def _parse_json_payload(text):
    """Legacy helper kept for compatibility."""
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        raise ValueError("Unsupported payload type")

    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.replace("json\n", "", 1).strip()

    try:
        return json.loads(raw)
    except Exception:
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            return json.loads(raw[start : end + 1])
        raise


# ─────────────────────────────────────────────
# LLM Builder (Real mode)
# ─────────────────────────────────────────────

def _llm_build(docs: list, counts: dict) -> list:
    """
    Tạo test set dùng LLM để synthesize questions.
    Sử dụng RAGAS TestsetGenerator.
    """
    try:
        from ragas.testset.generator import TestsetGenerator
        from ragas.testset.evolutions import simple, reasoning, multi_context
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    except ImportError:
        print("[TestSetBuilder] RAGAS TestsetGenerator not available, using mock")
        return _mock_build(docs, counts)

    # Convert docs to LangChain Documents
    from langchain.schema import Document  # type: ignore[import-not-found]
    lc_docs = [
        Document(page_content=d["content"], metadata={"title": d["title"], "category": d["category"]})
        for d in docs
    ]

    generator_llm    = ChatOpenAI(model=JUDGE_MODEL, api_key=OPENAI_API_KEY)
    critic_llm       = ChatOpenAI(model=JUDGE_MODEL, api_key=OPENAI_API_KEY)
    embeddings       = OpenAIEmbeddings(api_key=OPENAI_API_KEY)

    generator = TestsetGenerator.from_langchain(generator_llm, critic_llm, embeddings)

    testset = generator.generate_with_langchain_docs(
        lc_docs,
        test_size=sum(counts.values()),
        distributions={
            simple:        counts["simple"]        / sum(counts.values()),
            reasoning:     counts["reasoning"]     / sum(counts.values()),
            multi_context: counts["multi_context"] / sum(counts.values()),
        },
    )

    df = testset.to_pandas()
    result = []
    for i, row in df.iterrows():
        result.append({
            "id":             f"q{i+1:03d}",
            "question_type":  str(row.get("evolution_type", "simple")),
            "question":       row["question"],
            "answer":         row["ground_truth"],
            "contexts":       row["contexts"],
            "ground_truth":   row["ground_truth"],
        })

    return result
