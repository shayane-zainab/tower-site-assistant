"""Paths, model names and limits. Secrets come from .env, never from code."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parents[1]          # tower_site_assistant/
PROJECT_ROOT = APP_DIR.parent                          # Phase2_Week4/
DATA_ROOT = APP_DIR / "Tower_Site_Workshop"            # supplied starter pack (read-only)
KB_DIR = DATA_ROOT / "knowledge_base"
IMAGES_DIR = DATA_ROOT / "images"
SITE_REGISTER = DATA_ROOT / "data" / "site_register.csv"
INCIDENT_HISTORY = DATA_ROOT / "data" / "incident_history.csv"
ARTIFACT_CATALOGUE = DATA_ROOT / "data" / "artifact_catalogue.json"
EVAL_DIR = DATA_ROOT / "evaluation"                    # used only by evaluate.py, never at runtime

OUTPUT_DIR = APP_DIR / "outputs"                       # evaluation results
CACHE_DIR = APP_DIR / ".cache"                         # embedding cache (saves API quota)
UPLOAD_DIR = APP_DIR / "uploads"                       # photos uploaded in the Streamlit app

# .env in this folder wins over the project-level .env.
load_dotenv(APP_DIR / ".env")
load_dotenv(PROJECT_ROOT / ".env")


def _load_streamlit_secrets() -> None:
    """On Streamlit Community Cloud the key is set in the app's Secrets, not in a .env file."""
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return
    try:
        import streamlit as st

        for key in ("GOOGLE_API_KEY", "TSA_LLM_MODEL", "TSA_VISION_MODEL", "TSA_REQUESTS_PER_MINUTE"):
            if key in st.secrets:
                os.environ.setdefault(key, str(st.secrets[key]))
    except Exception:  # no secrets file, or not running under Streamlit
        pass


_load_streamlit_secrets()
# Reuse the project-level model cache locally; on a server keep it inside the app folder.
_hf = PROJECT_ROOT / ".hf_cache"
os.environ.setdefault("HF_HOME", str(_hf if _hf.exists() else APP_DIR / ".hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

LLM_MODEL = os.getenv("TSA_LLM_MODEL") or os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
VISION_MODEL = os.getenv("TSA_VISION_MODEL") or LLM_MODEL
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Retrieval
TOP_K = 4                      # chunks returned to the agent and the cutoff used in evaluation
CANDIDATES = 12                # per retriever, before fusion and reranking
HYBRID_WEIGHTS = (0.5, 0.5)    # BM25, semantic
CHUNK_SIZE = 450
CHUNK_OVERLAP = 60

# Agent limits (bounded execution)
MAX_MODEL_CALLS = 8
MAX_TOOL_CALLS = 10
RECURSION_LIMIT = 30
REQUESTS_PER_MINUTE = float(os.getenv("TSA_REQUESTS_PER_MINUTE", "12"))  # Gemini free tier: 15/min

COMMON_TESSERACT_PATHS = [r"C:\Program Files\Tesseract-OCR\tesseract.exe", r"F:\Tesseract-OCR\tesseract.exe"]


def tesseract_cmd() -> str | None:
    found = os.getenv("TESSERACT_CMD") or shutil.which("tesseract")
    if found:
        return found
    return next((p for p in COMMON_TESSERACT_PATHS if Path(p).exists()), None)


def require_api_key() -> None:
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        raise RuntimeError("GOOGLE_API_KEY is missing. Put it in .env (see .env.example); never hardcode it.")
