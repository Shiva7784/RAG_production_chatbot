"""
Embedder — Jina AI API (no local models)
========================================
• Implements LangChain `Embeddings` interface → usable in LangChain chains
• Implements ChromaDB `EmbeddingFunction`     → usable in Chroma collections
• Batches requests (max 32 texts at a time) with retry + back-off
"""
from __future__ import annotations

import logging
import time
from typing import List

import requests
from chromadb import EmbeddingFunction, Documents, Embeddings
from langchain_core.embeddings import Embeddings as LCEmbeddings
from tenacity import retry, stop_after_attempt, wait_exponential

import config as cfg

logger = logging.getLogger(__name__)

_JINA_URL = "https://api.jina.ai/v1/embeddings"


# ── Low-level API call ────────────────────────────────────────────────────────

@retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=20))
def _call_jina(texts: List[str], model: str, api_key: str) -> List[List[float]]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type":  "application/json",
    }
    payload = {"input": texts, "model": model}
    resp = requests.post(_JINA_URL, json=payload, headers=headers, timeout=60)
    resp.raise_for_status()
    data = resp.json()["data"]
    # Jina returns items sorted by index
    return [item["embedding"] for item in sorted(data, key=lambda x: x["index"])]


def _batch_embed(texts: List[str], model: str, api_key: str,
                 batch_size: int = cfg.EMBEDDING_BATCH_SIZE) -> List[List[float]]:
    all_embeddings: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        logger.debug(f"Embedding batch {i//batch_size + 1} ({len(batch)} texts)")
        all_embeddings.extend(_call_jina(batch, model, api_key))
        if i + batch_size < len(texts):
            time.sleep(0.2)   # gentle rate-limit padding
    return all_embeddings


# ── LangChain-compatible Embeddings class ─────────────────────────────────────

class JinaEmbeddings(LCEmbeddings):
    """LangChain Embeddings wrapper for Jina AI API."""

    def __init__(
        self,
        model:   str = cfg.JINA_EMBED_MODEL,
        api_key: str = cfg.JINA_API_KEY,
    ):
        self.model   = model
        self.api_key = api_key

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        clean = [t.replace("\n", " ").strip() for t in texts]
        return _batch_embed(clean, self.model, self.api_key)

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


# ── ChromaDB EmbeddingFunction ────────────────────────────────────────────────

class JinaEmbeddingFunction(EmbeddingFunction):
    """ChromaDB EmbeddingFunction backed by Jina AI API."""

    def __init__(
        self,
        model:   str = cfg.JINA_EMBED_MODEL,
        api_key: str = cfg.JINA_API_KEY,
    ):
        self.model   = model
        self.api_key = api_key

    def __call__(self, input: Documents) -> Embeddings:
        return _batch_embed(list(input), self.model, self.api_key)
