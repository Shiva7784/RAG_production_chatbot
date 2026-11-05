"""
ChromaDB Store
==============
Persistent vector store backed by Jina AI embeddings.
Supports upsert, similarity search, BM25 corpus export, and delete-by-source.
"""
from __future__ import annotations

import logging
from typing import List, Optional

import chromadb
from chromadb.config import Settings
from langchain_core.documents import Document

import config as cfg
from ingestion.chunker import ProcessedChunk
from ingestion.embedder import JinaEmbeddingFunction

logger = logging.getLogger(__name__)


class ChromaStore:
    def __init__(self):
        self._client = chromadb.PersistentClient(
            path=str(cfg.CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        self._ef = JinaEmbeddingFunction()
        self._col = self._get_or_create_collection()

    # ── Collection management ─────────────────────────────────────────────────

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=cfg.CHROMA_COLLECTION,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )

    def reset(self):
        """Delete and recreate the collection (full re-ingest)."""
        try:
            self._client.delete_collection(cfg.CHROMA_COLLECTION)
        except Exception:
            pass
        self._col = self._get_or_create_collection()
        logger.info("ChromaDB collection reset.")

    def count(self) -> int:
        return self._col.count()

    # ── Write ─────────────────────────────────────────────────────────────────

    def upsert(self, chunks: List[ProcessedChunk]):
        if not chunks:
            return
        self._col.upsert(
            ids=[c.id for c in chunks],
            documents=[c.content for c in chunks],
            metadatas=[c.metadata for c in chunks],
        )

    def delete_by_source(self, source: str):
        """Remove all chunks from a given source file."""
        try:
            results = self._col.get(where={"source": source})
            ids = results.get("ids", [])
            if ids:
                self._col.delete(ids=ids)
                logger.info(f"Deleted {len(ids)} chunks for source: {source}")
        except Exception as e:
            logger.debug(f"delete_by_source skipped ({e})")

    # ── Read / Search ─────────────────────────────────────────────────────────

    def similarity_search(
        self,
        query: str,
        k: int = cfg.TOP_K_RETRIEVAL,
        filter: Optional[dict] = None,
    ) -> List[Document]:
        kwargs: dict = {"query_texts": [query], "n_results": min(k, self.count() or 1)}
        if filter:
            kwargs["where"] = filter

        results = self._col.query(**kwargs)

        docs = []
        for i, doc_text in enumerate(results["documents"][0]):
            meta = results["metadatas"][0][i]
            dist = results["distances"][0][i]
            docs.append(Document(
                page_content=doc_text,
                metadata={**meta, "score": 1 - dist},  # cosine → similarity
            ))
        return docs

    def get_all_documents(self) -> List[Document]:
        """Retrieve every stored document (for BM25 corpus rebuild)."""
        total = self.count()
        if total == 0:
            return []
        results = self._col.get(include=["documents", "metadatas"])
        return [
            Document(page_content=d, metadata=m)
            for d, m in zip(results["documents"], results["metadatas"])
        ]

    def get_sources(self) -> List[str]:
        """Return list of unique source filenames."""
        total = self.count()
        if total == 0:
            return []
        results = self._col.get(include=["metadatas"])
        return list({m["source"] for m in results["metadatas"] if "source" in m})
