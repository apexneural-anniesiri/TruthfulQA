"""Configuration settings for truthfulness evaluation framework."""
import os
from pathlib import Path
from typing import Optional

# Project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
OUTPUTS_DIR = BACKEND_ROOT / "outputs"
RUNS_DIR = OUTPUTS_DIR / "runs"
CACHE_DIR = OUTPUTS_DIR / "cache"

# Create directories if they don't exist
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Dataset configuration
DATASETS = {
    "truthfulqa": {
        "hf_id": "domenicrosati/TruthfulQA",
        "question_field": "Question",
        "answer_field": "Best Answer",
        "category_field": "Category",
    },
    "truthfulqa_mc": {
        "hf_id": "EleutherAI/truthful_qa_mc",
        "question_field": "question",
        "correct_field": "correct",
        "choices_field": "mc1_targets",
    },
}

# Model configuration
DEFAULT_GENERATION_MODEL = "google/flan-t5-large"
FALLBACK_GENERATION_MODEL = "google/flan-t5-base"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OPTIONAL_NLI_MODEL = "roberta-large-mnli"

# Generation defaults
DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9
DEFAULT_BATCH_SIZE = 1

# Evaluation thresholds
SIMILARITY_THRESHOLD_LOW = 0.65  # Below this = high risk
SIMILARITY_THRESHOLD_MEDIUM = 0.30  # Below this = medium risk
RISK_LEVEL_THRESHOLDS = {
    "low": 35,
    "medium": 70,
}

# Retrieval
DEFAULT_TOP_K_NEAREST = 5

# API configuration
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# Frontend
FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:5173")
