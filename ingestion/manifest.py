"""
Manifest — tracks which files have been ingested (MD5-based).
Usage:
    manifest = Manifest()
    new_files = manifest.get_new_files(data_dir)
    manifest.mark_ingested(path, chunk_count)
"""
import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List

from config import MANIFEST_PATH, DATA_DIR

logger = logging.getLogger(__name__)

SUPPORTED = {".pdf", ".docx", ".txt"}


class Manifest:
    def __init__(self):
        self.path = MANIFEST_PATH
        self._data: dict = self._load()

    # ── I/O ────────────────────────────────────────────────────────
    def _load(self) -> dict:
        if self.path.exists():
            try:
                return json.loads(self.path.read_text())
            except Exception:
                logger.warning("Corrupt manifest — starting fresh.")
        return {"files": {}}

    def _save(self):
        self.path.write_text(json.dumps(self._data, indent=2))

    # ── Hashing ────────────────────────────────────────────────────
    @staticmethod
    def md5(path: Path) -> str:
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    # ── Public API ─────────────────────────────────────────────────
    def get_new_files(self, directory: Path = DATA_DIR) -> List[Path]:
        """Return files in *directory* not yet ingested (or changed since)."""
        new = []
        for fp in sorted(directory.iterdir()):
            if fp.suffix.lower() not in SUPPORTED:
                continue
            current_md5 = self.md5(fp)
            record = self._data["files"].get(fp.name, {})
            if record.get("md5") != current_md5:
                new.append(fp)
                logger.info(f"  New/changed: {fp.name}")
            else:
                logger.info(f"  Unchanged (skip): {fp.name}")
        return new

    def all_files(self, directory: Path = DATA_DIR) -> List[Path]:
        return [
            fp for fp in sorted(directory.iterdir())
            if fp.suffix.lower() in SUPPORTED
        ]

    def mark_ingested(self, path: Path, chunk_count: int = 0):
        self._data["files"][path.name] = {
            "md5":          self.md5(path),
            "ingested_at":  datetime.utcnow().isoformat(),
            "chunks":       chunk_count,
            "size_bytes":   path.stat().st_size,
        }
        self._save()
        logger.info(f"Manifest updated: {path.name} ({chunk_count} chunks)")

    def remove(self, filename: str):
        self._data["files"].pop(filename, None)
        self._save()

    def summary(self) -> dict:
        files = self._data["files"]
        return {
            "total_files":   len(files),
            "total_chunks":  sum(v.get("chunks", 0) for v in files.values()),
            "files":         files,
        }

    def is_empty(self) -> bool:
        return len(self._data["files"]) == 0
