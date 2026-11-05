"""
Hybrid Retriever
================
Combines:
  • Dense  — ChromaDB cosine similarity (Jina embeddings)
  • Sparse — BM25 (rank-bm25, rebuilt from ChromaDB corpus at startup)

Merged via Reciprocal Rank Fusion (RRF).
BM25 corpus is refreshed lazily whenever a new source is added.
"""
from __future__ import annotations

import logging
from typing import List, Optional

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

import config as cfg
from vectordb.chroma_store import ChromaStore

logger = logging.getLogger(__name__)

_RRF_K = 60   # standard RRF constant


def _rrf_merge(
    dense_docs: List[Document],
    sparse_docs: List[Document],
    dense_weight: float = cfg.DENSE_WEIGHT,
    sparse_weight: float = cfg.BM25_WEIGHT,
    top_k: int = cfg.TOP_K_RETRIEVAL,
) -> List[Document]:
    """Reciprocal Rank Fusion of two ranked lists."""
    scores: dict[str, float] = {}
    index:  dict[str, Document] = {}

    def _key(doc: Document) -> str:
        return doc.page_content[:120]   # stable key from content prefix

    for rank, doc in enumerate(dense_docs):
        k = _key(doc)
        scores[k] = scores.get(k, 0.0) + dense_weight / (_RRF_K + rank + 1)
        index[k]  = doc

    for rank, doc in enumerate(sparse_docs):
        k = _key(doc)
        scores[k] = scores.get(k, 0.0) + sparse_weight / (_RRF_K + rank + 1)
        index.setdefault(k, doc)

    ranked = sorted(scores, key=lambda k: scores[k], reverse=True)
    merged = []
    for k in ranked[:top_k]:
        doc = index[k]
        doc.metadata["rrf_score"] = round(scores[k], 6)
        merged.append(doc)
    return merged


class HybridRetriever:
    def __init__(self, store: ChromaStore):
        self._store  = store
        self._bm25:  Optional[BM25Retriever] = None
        self._corpus_size = 0
        self._rebuild_bm25()

    # ── BM25 ──────────────────────────────────────────────────────────────────

    def _rebuild_bm25(self):
        docs = self._store.get_all_documents()
        if not docs:
            self._bm25 = None
            self._corpus_size = 0
            logger.info("BM25: no documents yet.")
            return
        self._bm25 = BM25Retriever.from_documents(docs, k=cfg.TOP_K_RETRIEVAL)
        self._corpus_size = len(docs)
        logger.info(f"BM25 corpus built: {len(docs)} docs.")

    def refresh_bm25_if_needed(self):
        current = self._store.count()
        if current != self._corpus_size:
            logger.info("ChromaDB grew — rebuilding BM25 corpus.")
            self._rebuild_bm25()

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        k: int = cfg.TOP_K_RETRIEVAL,
        source_filter: Optional[str] = None,
    ) -> List[Document]:
        self.refresh_bm25_if_needed()

        chroma_filter = {"source": source_filter} if source_filter else None

        # Dense retrieval
        dense_docs = self._store.similarity_search(query, k=k, filter=chroma_filter)

        # Sparse / BM25
        if self._bm25:
            self._bm25.k = k
            sparse_docs = self._bm25.invoke(query)
            # If source filter active, apply post-filter on BM25 results
            if source_filter:
                sparse_docs = [
                    d for d in sparse_docs
                    if d.metadata.get("source") == source_filter
                ]
        else:
            sparse_docs = []

        merged = _rrf_merge(dense_docs, sparse_docs, top_k=k)
        logger.debug(
            f"Hybrid retrieve '{query[:60]}': "
            f"dense={len(dense_docs)}, sparse={len(sparse_docs)}, merged={len(merged)}"
        )
        return merged

    def retrieve_multi_query(
        self,
        queries: List[str],
        k: int = cfg.TOP_K_RETRIEVAL,
    ) -> List[Document]:
        """Retrieve for multiple query variants, deduplicate by content hash."""
        seen: set[str] = set()
        all_docs: List[Document] = []
        for q in queries:
            for doc in self.retrieve(q, k=k):
                key = doc.page_content[:120]
                if key not in seen:
                    seen.add(key)
                    all_docs.append(doc)
        # Re-sort by RRF score (take max across queries per doc)
        all_docs.sort(key=lambda d: d.metadata.get("rrf_score", 0), reverse=True)
        return all_docs[:k]
