"""Configuration settings for the Credit Decisioning Engine."""

import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
UPLOAD_DIR = DATA_DIR / "uploads"

# Create directories if they don't exist
for dir_path in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR, UPLOAD_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Model settings
XGBOOST_PARAMS = {
    'n_estimators': 100,
    'max_depth': 6,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42
}

# LLM settings
LLM_MODEL = "llama2"  # or "deepseek-coder:6.7b"
OLLAMA_BASE_URL = "http://localhost:11434"

# LayoutLM settings
LAYOUTLM_MODEL = "microsoft/layoutlm-base-uncased"

# FinBERT settings
FINBERT_MODEL = "ProsusAI/finbert"

# Credit scoring thresholds
PD_THRESHOLDS = {
    'low_risk': 0.15,
    'moderate_risk': 0.30,
    'high_risk': 0.50
}

# Interest rate premiums (basis points)
RISK_PREMIUMS = {
    'low_risk': 150,      # 1.5%
    'moderate_risk': 350,  # 3.5%
    'high_risk': 600       # 6.0%
}

# API Keys (set in environment variables)
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")