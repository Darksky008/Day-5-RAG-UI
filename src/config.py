"""Application configuration, model definitions, and RAG tuning constants."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

# Active Groq models preserved from the original terminal chatbot (demo.py)
MODELS: tuple[str, ...] = (
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
)

MODEL_DESCRIPTIONS: dict[str, str] = {
    "openai/gpt-oss-120b": "Primary · High reasoning capacity",
    "openai/gpt-oss-20b": "Balanced · Fast response",
    "qwen/qwen3.8-27b": "Fallback · General & multilingual",
}

DEFAULT_MODEL: str = MODELS[0]
MAX_HISTORY_MESSAGES: int = 20
DEFAULT_TEMPERATURE: float = 0.7
DEFAULT_MAX_TOKENS: int = 2048
DEFAULT_TOP_P: float = 1.0

# RAG document processing & retrieval settings
SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx")
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE_CHARS: int = 800
CHUNK_OVERLAP_CHARS: int = 140
TOP_K_CHUNKS: int = 5
MIN_SIMILARITY_SCORE: float = 0.18
MAX_CONTEXT_CHARS: int = 5500


@dataclass(frozen=True)
class AppConfig:
    """Runtime configuration loaded safely from environment variables."""

    groq_api_key: str | None
    models: tuple[str, ...] = MODELS
    default_model: str = DEFAULT_MODEL
    max_history_messages: int = MAX_HISTORY_MESSAGES


def load_app_config(env_path: Path = ENV_PATH) -> AppConfig:
    """Load environment variables from .env without exposing secrets."""
    load_dotenv(env_path, override=False)
    api_key = os.getenv("GROQ_API_KEY")
    cleaned_key = api_key.strip() if api_key else None
    return AppConfig(groq_api_key=cleaned_key or None)
