"""
Reranker — Jina AI Reranker API
================================
Takes up to TOP_K_RETRIEVAL docs, returns TOP_K_RERANK most relevant.
No local model — pure API call.
"""
from __future__ import annotations

import logging
from typing import List

import requests
from langchain_core.documents import Document
from tenacity import retry, stop_after_attempt, wait_exponential

import config as cfg

logger = logging.getLogger(__name__)

_RERANK_URL = "https://api.jina.ai/v1/rerank"


class JinaReranker:
    def __init__(
        self,
        model:   str = cfg.JINA_RERANK_MODEL,
        api_key: str = cfg.JINA_API_KEY,
        top_n:   int = cfg.TOP_K_RERANK,
    ):
        self.model   = model
        self.api_key = api_key
        self.top_n   = top_n

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def rerank(self, query: str, docs: List[Document]) -> List[Document]:
        if not docs:
            return []

        passages = [d.page_content for d in docs]
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type":  "application/json",
        }
        payload = {
            "model":       self.model,
            "query":       query,
            "documents":   passages,
            "top_n":       min(self.top_n, len(docs)),
            "return_documents": False,
        }

        resp = requests.post(_RERANK_URL, json=payload, headers=headers, timeout=30)
        resp.raise_for_status()
        results = resp.json()["results"]

        reranked = []
        for item in results:
            doc = docs[item["index"]]
            doc.metadata["rerank_score"] = round(item["relevance_score"], 4)
            reranked.append(doc)

        logger.debug(
            f"Reranked {len(docs)} → {len(reranked)} docs "
            f"(top score: {reranked[0].metadata['rerank_score'] if reranked else 'N/A'})"
        )
        return reranked
