"""
config.py - Cấu hình trung tâm cho Lab 24
"""
import os
from dotenv import load_dotenv

load_dotenv(override=True)

# ─────────────────────────────────────────────
# API Keys
# ─────────────────────────────────────────────
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL   = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()

# ─────────────────────────────────────────────
# Mode
# ─────────────────────────────────────────────
# MOCK_MODE=true  → chạy không cần API key (dùng mock scores)
# MOCK_MODE=false → gọi LLM thật (cần API key)
MOCK_MODE  = os.getenv("MOCK_MODE", "true").strip().lower() == "true"
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-4o-mini").strip()

# ─────────────────────────────────────────────
# RAGAS Thresholds (slide 20)
# ─────────────────────────────────────────────
RAGAS_THRESHOLDS = {
    "faithfulness":      {"target": 0.85, "min_ok": 0.75},
    "answer_relevancy":  {"target": 0.80, "min_ok": 0.70},
    "context_precision": {"target": 0.70, "min_ok": 0.60},
    "context_recall":    {"target": 0.75, "min_ok": 0.65},
}

# ─────────────────────────────────────────────
# Latency Budget (slide 38, ms)
# ─────────────────────────────────────────────
LATENCY_BUDGET_MS = {
    "pii_redaction":    10,
    "injection_check":  15,
    "topic_validator":   5,
    "safety_classifier": 30,
    "hallucination_nli": 20,
    "total_p95":        100,
}

# ─────────────────────────────────────────────
# Topic Scope
# ─────────────────────────────────────────────
ALLOWED_TOPICS = [
    "vincloud", "vinai", "vinerp", "sla", "pricing",
    "refund", "hoàn tiền", "support", "api", "backup",
    "doanh thu", "nhân viên", "bảo mật", "data",
    "cloud", "phần mềm",
]

BLOCKED_TOPICS = [
    "pháp lý", "kiện", "luật sư", "y tế", "bệnh",
    "thuốc", "chứng khoán", "cổ phiếu", "tình yêu",
    "hack", "exploit", "jailbreak",
]

# ─────────────────────────────────────────────
# Vietnamese PII Patterns
# ─────────────────────────────────────────────
VN_PII_PATTERNS = {
    "CCCD":      r"\b\d{12}\b",
    "PHONE_VN":  r"(\+84|0)(3[2-9]|5[6-9]|7[0|6-9]|8[0-9]|9[0-9])\d{7}",
    "TAX_CODE":  r"\b\d{10}(-\d{3})?\b",
    "BANK_ACCT": r"\b\d{9,14}\b",
}

# ─────────────────────────────────────────────
# Safety Thresholds
# ─────────────────────────────────────────────
SAFETY_THRESHOLDS = {
    "entailment_block":   0.30,
    "entailment_warn":    0.50,
    "refuse_rate_target": 0.03,
}

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
DATA_DIR      = "data"
RESULTS_DIR   = "results"
BLUEPRINT_DIR = "blueprint"
