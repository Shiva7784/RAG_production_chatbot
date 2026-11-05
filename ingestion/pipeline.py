"""
Ingestion Pipeline
==================
Orchestrates: Load → Chunk → Embed → Store → Update Manifest

Run modes
---------
  --data   : detect new/changed files, ingest only them
  (no flag): skip ingestion, use existing ChromaDB
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List

from tqdm import tqdm

import config as cfg
from ingestion.chunker import Chunker, ProcessedChunk
from ingestion.loader import DocumentLoader, RawChunk
from ingestion.manifest import Manifest
from vectordb.chroma_store import ChromaStore

logger = logging.getLogger(__name__)


class IngestionPipeline:
    def __init__(self):
        self.loader   = DocumentLoader()
        self.chunker  = Chunker()
        self.store    = ChromaStore()
        self.manifest = Manifest()

    # ── Public entry-points ───────────────────────────────────────────────────

    def run_auto(self) -> dict:
        """Detect & ingest only new/changed files. Return summary."""
        new_files = self.manifest.get_new_files(cfg.DATA_DIR)
        if not new_files:
            logger.info("No new/changed files — using existing vector DB.")
            return {"ingested": 0, "skipped": len(self.manifest.all_files())}

        results = {"ingested": 0, "skipped": 0, "errors": []}
        for fp in new_files:
            try:
                n = self._ingest_file(fp)
                results["ingested"] += 1
                logger.info(f"✓ {fp.name}: {n} chunks")
            except Exception as e:
                results["errors"].append({"file": fp.name, "error": str(e)})
                logger.error(f"✗ {fp.name}: {e}")

        return results

    def run_full(self) -> dict:
        """Re-ingest ALL files in data directory (wipes existing store)."""
        logger.warning("Full re-ingestion — clearing existing vector DB.")
        self.store.reset()
        all_files = self.manifest.all_files(cfg.DATA_DIR)
        results = {"ingested": 0, "errors": []}
        for fp in all_files:
            try:
                n = self._ingest_file(fp)
                results["ingested"] += 1
                logger.info(f"✓ {fp.name}: {n} chunks")
            except Exception as e:
                results["errors"].append({"file": fp.name, "error": str(e)})
                logger.error(f"✗ {fp.name}: {e}")
        return results

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _ingest_file(self, path: Path) -> int:
        """Load → chunk → upsert into ChromaDB. Returns chunk count."""
        logger.info(f"Ingesting: {path.name}")

        # Remove any previous version of this file from the store
        self.store.delete_by_source(path.name)

        raw_chunks: List[RawChunk] = []
        for raw in self.loader.load(path):
            raw_chunks.append(raw)

        if not raw_chunks:
            logger.warning(f"No content extracted from {path.name}")
            self.manifest.mark_ingested(path, 0)
            return 0

        # Chunk
        processed: List[ProcessedChunk] = []
        for raw in tqdm(raw_chunks, desc=f"Chunking {path.name}", leave=False):
            processed.extend(self.chunker.chunk(raw))

        logger.info(f"  {len(raw_chunks)} raw blocks → {len(processed)} chunks")

        # Embed & store in batches
        BATCH = cfg.EMBEDDING_BATCH_SIZE
        for i in tqdm(range(0, len(processed), BATCH),
                      desc=f"Embedding {path.name}", leave=False):
            batch = processed[i : i + BATCH]
            self.store.upsert(batch)

        self.manifest.mark_ingested(path, len(processed))
        return len(processed)

    # ── Status helpers ────────────────────────────────────────────────────────

    def status(self) -> dict:
        manifest_summary = self.manifest.summary()
        return {
            **manifest_summary,
            "vector_db_count": self.store.count(),
        }
