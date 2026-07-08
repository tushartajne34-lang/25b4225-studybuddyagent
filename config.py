"""Central configuration for the Study Buddy project.

Everything tweakable lives here so you never hunt through the code to change
a model name or a folder path.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env as early as possible — before any module creates the LLM client,
# which needs GOOGLE_API_KEY at construction time. Point at the file next to this
# module so it works no matter which directory you run from.
load_dotenv(Path(__file__).parent / ".env")

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).parent
PDF_DIR = ROOT / "course_pdfs"        # you drop your PDFs here
INDEX_DIR = ROOT / "faiss_index"      # built automatically, gitignored

# --- Models ------------------------------------------------------------------
# Local embedding model: free, no API key, runs on CPU. Do not change unless
# you rebuild the index (the index is tied to the embedding model).
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# LLM provider: "gemini" (default) or "groq". Set LLM_PROVIDER in your .env.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")

# Sensible default model per provider; override with LLM_MODEL in .env if you like.
_DEFAULT_MODELS = {
    "gemini": "gemini-2.0-flash",
    "groq": "openai/gpt-oss-20b",
}
LLM_MODEL = os.getenv("LLM_MODEL", _DEFAULT_MODELS.get(LLM_PROVIDER, "gemini-2.0-flash"))

# --- RAG tuning --------------------------------------------------------------
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
