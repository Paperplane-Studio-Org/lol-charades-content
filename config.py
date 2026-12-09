"""Configuration and Gemini client helpers for the LOL Charades content pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

CATEGORY_FILE = BASE_DIR / "category.json"
BACKUP_FILE = BASE_DIR / "category.backup.json"
BACKUP_DIR = BASE_DIR / "backups"
METADATA_FILE = BASE_DIR / "metadata.json"
GENERATED_CANDIDATES_FILE = BASE_DIR / "generated_candidates.json"

REPORTS_DIR = BASE_DIR / "reports"
LATEST_JSON_REPORT = REPORTS_DIR / "latest_validation_report.json"
LATEST_MD_REPORT = REPORTS_DIR / "latest_validation_report.md"

CONTENT_URL = (
    "https://raw.githubusercontent.com/Paperplane-Studio-Org/"
    "lol-charades-content/main/category.json"
)

DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"


def load_env() -> None:
    """Load environment variables from .env if present."""
    load_dotenv(dotenv_path=BASE_DIR / ".env")


def get_gemini_model() -> str:
    """Return the configured Gemini model name."""
    load_env()
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)


def get_gemini_client() -> Any | None:
    """Return an initialized Google GenAI client, or None if unavailable."""
    load_env()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return None
    try:
        from google import genai
    except ImportError:
        return None
    return genai.Client(api_key=api_key)
