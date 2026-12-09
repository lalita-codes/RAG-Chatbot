# ============================================
# CONFIG.PY — Central place for all project settings
# Keeping settings here means we never hardcode values
# inside ingest.py or query.py — easy to change later
# ============================================

import os
from dotenv import load_dotenv

# Load environment variables from .env file (like API keys)
load_dotenv()

# ---------- File Paths ----------
PDF_PATH = "data/Artificial_intelligence.pdf"
CHROMA_DB_PATH = "chroma_db"
COLLECTION_NAME = "ai_wikipedia_ollama"

# ---------- Chunking Settings ----------
CHUNK_SIZE = 500      # characters per chunk
CHUNK_OVERLAP = 50    # overlap between chunks

# ---------- Embedding Model ----------
EMBEDDING_MODEL_NAME = "nomic-embed-text"   # free, local, no API key needed

# ---------- Retrieval Settings ----------
TOP_K_RESULTS = 10     # how many chunks to retrieve per query

# ---------- Local LLM Settings ----------
OLLAMA_BASE_URL = "http://localhost:11434/api/generate"
LLM_MODEL_NAME = "llama3.1"

SIMILARITY_THRESHOLD = 0.8