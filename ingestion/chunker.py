"""
Chunker
=======
• Text chunks  → RecursiveCharacterTextSplitter (1 000 chars / 200 overlap)
• Table chunks → kept whole if ≤ 2 000 chars; split otherwise
• Image chunks → already a single description; kept as-is
"""
from __future__ import annotations

import logging
import uuid
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

import config as cfg
from ingestion.loader import RawChunk

logger = logging.getLogger(__name__)


# ── Output model ──────────────────────────────────────────────────────────────

class ProcessedChunk:
    __slots__ = ("id", "content", "chunk_type", "source", "page", "metadata")

    def __init__(self, content: str, raw: RawChunk, chunk_index: int = 0):
        self.id         = str(uuid.uuid4())
        self.content    = content
        self.chunk_type = raw.chunk_type
        self.source     = raw.source
        self.page       = raw.page
        self.metadata   = {
            **raw.metadata,
            "source":      raw.source,
            "page":        raw.page,
            "chunk_type":  raw.chunk_type,
            "chunk_index": chunk_index,
        }

    def to_dict(self) -> dict:
        return {
            "id":       self.id,
            "content":  self.content,
            **self.metadata,
        }


# ── Chunker ───────────────────────────────────────────────────────────────────

class Chunker:
    _MAX_TABLE_CHARS = 2_000

    def __init__(
        self,
        chunk_size:    int = cfg.CHUNK_SIZE,
        chunk_overlap: int = cfg.CHUNK_OVERLAP,
    ):
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk(self, raw: RawChunk) -> List[ProcessedChunk]:
        if raw.chunk_type == "image":
            return [ProcessedChunk(raw.content, raw)]

        if raw.chunk_type == "table":
            return self._chunk_table(raw)

        # Default: text
        return self._chunk_text(raw)

    def _chunk_text(self, raw: RawChunk) -> List[ProcessedChunk]:
        parts = self._splitter.split_text(raw.content)
        return [ProcessedChunk(p, raw, i) for i, p in enumerate(parts) if p.strip()]

    def _chunk_table(self, raw: RawChunk) -> List[ProcessedChunk]:
        if len(raw.content) <= self._MAX_TABLE_CHARS:
            return [ProcessedChunk(raw.content, raw)]
        # Large table → split by rows (keep header on every split)
        lines = raw.content.split("\n")
        header = "\n".join(lines[:2]) + "\n" if len(lines) >= 2 else ""
        body   = lines[2:] if len(lines) > 2 else lines
        results, buf = [], []
        idx = 0
        for line in body:
            buf.append(line)
            candidate = header + "\n".join(buf)
            if len(candidate) > self._MAX_TABLE_CHARS:
                results.append(ProcessedChunk(header + "\n".join(buf[:-1]), raw, idx))
                idx += 1
                buf = [line]
        if buf:
            results.append(ProcessedChunk(header + "\n".join(buf), raw, idx))
        return results
