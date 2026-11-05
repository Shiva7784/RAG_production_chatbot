"""Central configuration — loaded from .env or environment variables."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ─────────────────────────────────────────────────────
GROQ_API_KEY:  str = os.getenv("GROQ_API_KEY", "")
JINA_API_KEY:  str = os.getenv("JINA_API_KEY", "")

# ── Model Names ──────────────────────────────────────────────────
GROQ_LLM_MODEL:    str = os.getenv("GROQ_LLM_MODEL",    "llama-3.3-70b-versatile")
GROQ_VISION_MODEL: str = os.getenv("GROQ_VISION_MODEL", "llama-3.2-11b-vision-preview")
GROQ_FAST_MODEL:   str = os.getenv("GROQ_FAST_MODEL",   "llama-3.1-8b-instant")
JINA_EMBED_MODEL:  str = os.getenv("JINA_EMBED_MODEL",  "jina-embeddings-v3")
JINA_RERANK_MODEL: str = os.getenv("JINA_RERANK_MODEL", "jina-reranker-v2-base-multilingual")

# ── Paths ─────────────────────────────────────────────────────────
BASE_DIR:      Path = Path(__file__).parent
DATA_DIR:      Path = BASE_DIR / "data"
CHROMA_DIR:    Path = BASE_DIR / "chroma_db"
MANIFEST_PATH: Path = DATA_DIR / ".manifest.json"
EVAL_LOG_PATH: Path = BASE_DIR / "eval_log.jsonl"

DATA_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)

# ── Ingestion ────────────────────────────────────────────────────
CHUNK_SIZE:            int = int(os.getenv("CHUNK_SIZE",            1000))
CHUNK_OVERLAP:         int = int(os.getenv("CHUNK_OVERLAP",         200))
EMBEDDING_BATCH_SIZE:  int = int(os.getenv("EMBEDDING_BATCH_SIZE",  32))
MIN_IMAGE_PIXELS:      int = 100     # Skip images smaller than this (px per side)
MAX_IMAGE_TOKENS:      int = 1024    # Groq vision response limit per image

# ── Retrieval ────────────────────────────────────────────────────
TOP_K_RETRIEVAL: int   = int(os.getenv("TOP_K_RETRIEVAL", 20))
TOP_K_RERANK:    int   = int(os.getenv("TOP_K_RERANK",    5))
BM25_WEIGHT:     float = 0.3
DENSE_WEIGHT:    float = 0.7

# ── Generation ───────────────────────────────────────────────────
MAX_TOKENS:  int   = int(os.getenv("MAX_TOKENS",  2048))
TEMPERATURE: float = float(os.getenv("TEMPERATURE", 0.1))

# ── ChromaDB ─────────────────────────────────────────────────────
CHROMA_COLLECTION: str = "rag_documents"
EMBED_DIMENSION:   int = 768   # jina-embeddings-v2-base-en output dim

# ── Serving ──────────────────────────────────────────────────────
API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("API_PORT", 8000))

# ── Validation ───────────────────────────────────────────────────
def validate():
    missing = []
    if not GROQ_API_KEY:  missing.append("GROQ_API_KEY")
    if not JINA_API_KEY:  missing.append("JINA_API_KEY")
    if missing:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(missing)}\n"
            "Copy .env.example to .env and fill in your API keys."
        )
