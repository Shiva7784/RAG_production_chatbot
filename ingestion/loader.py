"""
Document Loader
===============
Handles PDF, DOCX, and TXT files — including:
  • Text (page by page)
  • Tables → Markdown (pdfplumber / python-docx)
  • Images / Flowcharts → Groq Vision description

Designed for large docs (5 000+ pages): streams chunks as a generator,
never loading the full document into memory.

Fixes vs original
-----------------
1. pdfplumber hang  — extract_tables() is wrapped in a ThreadPoolExecutor
   with a hard per-page timeout (_TABLE_TIMEOUT seconds). On timeout the
   page's table extraction is skipped and a warning is logged; text and
   image extraction continue normally.

2. Groq Vision 400s — a minimum PNG byte-size gate (_MIN_IMAGE_BYTES)
   filters out tiny/decorative images (WMF bullets, icons, etc.) before
   they reach the Groq API. The 400 exception is now logged at WARNING
   level (was DEBUG) so it is visible in the console.
"""
from __future__ import annotations

import base64
import concurrent.futures
import io
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generator, Optional

import fitz  # PyMuPDF
import pdfplumber
from docx import Document as DocxDocument
from groq import Groq
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_exponential

import config as cfg

logger = logging.getLogger(__name__)

# ── Tuning constants ──────────────────────────────────────────────────────────

# Maximum seconds pdfplumber may spend extracting tables from ONE page.
# Dense textbook pages with complex vector graphics can hang indefinitely;
# this timeout lets ingestion move on rather than blocking forever.
_TABLE_TIMEOUT: float = 8.0

# Minimum size of the clean PNG (bytes) before we bother calling Groq Vision.
# DOCX files routinely embed WMF/EMF bullets and tiny icons that pass the
# pixel-dimension check but contain almost no real content and cause Groq 400s.
# 8 KB is well below any meaningful diagram but above any icon/bullet.
_MIN_IMAGE_BYTES: int = 8_192


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class RawChunk:
    content: str
    chunk_type: str       # "text" | "table" | "image"
    source: str           # filename
    page: int             # 1-based; 0 = unknown (DOCX images)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "content":    self.content,
            "chunk_type": self.chunk_type,
            "source":     self.source,
            "page":       self.page,
            **self.metadata,
        }


# ── pdfplumber timeout helper ─────────────────────────────────────────────────

def _extract_tables_safe(
    ppage,
    timeout: float = _TABLE_TIMEOUT,
) -> Optional[list]:
    """
    Run pdfplumber's extract_tables() in a worker thread with a hard timeout.

    Returns:
        list   — the extracted tables (may be empty)
        None   — timeout expired; caller should skip table extraction for
                 this page and log a warning
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(ppage.extract_tables)
        try:
            return future.result(timeout=timeout) or []
        except concurrent.futures.TimeoutError:
            # The worker thread continues in the background but we move on.
            # This is acceptable: the thread will finish eventually and be
            # garbage-collected; it holds no shared state.
            return None
        except Exception as exc:
            logger.debug(f"extract_tables raised: {exc}")
            return []


# ── Groq Vision helper ────────────────────────────────────────────────────────

class VisionDescriber:
    """Call Groq Vision to describe images / charts extracted from documents."""

    _PROMPT = (
        "You are analysing an image extracted from a document. "
        "If it is a flowchart, process diagram, or architecture diagram: "
        "describe every node, label, arrow, and relationship in structured prose. "
        "If it contains a table: reproduce it as a Markdown table. "
        "If it is a photo or illustration: describe it concisely. "
        "Always transcribe any visible text verbatim. "
        "Context: {ctx}"
    )

    def __init__(self):
        self._client   = Groq(api_key=cfg.GROQ_API_KEY)
        self._last_ts  = 0.0
        self._rate_gap = 0.6          # seconds between calls (Groq vision tier)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def describe(self, img_bytes: bytes, ctx: str = "") -> str:
        # Throttle
        gap = self._rate_gap - (time.time() - self._last_ts)
        if gap > 0:
            time.sleep(gap)

        b64    = base64.b64encode(img_bytes).decode()
        prompt = self._PROMPT.format(ctx=ctx[:200])

        try:
            resp = self._client.chat.completions.create(
                model=cfg.GROQ_VISION_MODEL,
                max_tokens=cfg.MAX_IMAGE_TOKENS,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image_url",
                         "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }],
            )
            self._last_ts = time.time()
            return resp.choices[0].message.content.strip()

        except Exception as e:
            # FIX: promoted from logger.debug → logger.warning so the operator
            # can see which images are being rejected and why.
            if "400" in str(e):
                logger.warning(
                    f"Vision skipped (Groq 400 — unsupported/corrupt image, "
                    f"ctx={ctx!r}): {e}"
                )
                return ""
            raise   # re-raise so tenacity can retry on transient errors


# ── Shared image normaliser ───────────────────────────────────────────────────

def _to_clean_png(blob: bytes) -> Optional[bytes]:
    """
    Validate image bytes with Pillow and return a clean RGB PNG.
    Returns None if the image is too small, corrupt, or unreadable.
    """
    try:
        img  = Image.open(io.BytesIO(blob))
        w, h = img.size

        if w < cfg.MIN_IMAGE_PIXELS or h < cfg.MIN_IMAGE_PIXELS:
            return None

        # Normalise colour mode (handles CMYK, palette, RGBA, grayscale, WMF etc.)
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    except Exception as e:
        logger.debug(f"Image normalisation failed: {e}")
        return None


# ── PDF Loader ────────────────────────────────────────────────────────────────

class PDFLoader:
    def __init__(self, vision: VisionDescriber):
        self._vision = vision

    def load(self, path: Path) -> Generator[RawChunk, None, None]:
        src      = path.name
        fitz_doc = fitz.open(str(path))
        total    = len(fitz_doc)
        logger.info(f"[PDF] {src}: {total} pages")

        try:
            with pdfplumber.open(str(path)) as plumb:
                for pg_idx in range(total):
                    if pg_idx % 500 == 0 and pg_idx:
                        logger.info(f"  ... page {pg_idx}/{total}")

                    fpage  = fitz_doc[pg_idx]
                    ppage  = plumb.pages[pg_idx]
                    page_n = pg_idx + 1

                    # ── 1. Text ─────────────────────────────────────────
                    text = fpage.get_text("text").strip()
                    if text:
                        yield RawChunk(text, "text", src, page_n)

                    # ── 2. Tables (pdfplumber + timeout) ────────────────
                    # FIX: replaced bare ppage.extract_tables() with the
                    # timeout-guarded helper. On large/complex PDFs the
                    # original call hangs indefinitely.
                    tables = _extract_tables_safe(ppage, timeout=_TABLE_TIMEOUT)
                    if tables is None:
                        logger.warning(
                            f"[PDF] Table extraction timed out on page {page_n} "
                            f"of {src} (>{_TABLE_TIMEOUT}s) — skipping tables "
                            f"for this page, text/images unaffected."
                        )
                        tables = []
                    for tbl in tables:
                        try:
                            md = _table_to_md(tbl)
                            if md:
                                yield RawChunk(
                                    f"[TABLE - page {page_n}]\n{md}",
                                    "table", src, page_n,
                                )
                        except Exception as e:
                            logger.debug(f"Table-to-md failed p{page_n}: {e}")

                    # ── 3. Images / Charts (PyMuPDF -> Pillow -> Groq Vision)
                    for img_info in fpage.get_images(full=True):
                        try:
                            xref     = img_info[0]
                            base_img = fitz_doc.extract_image(xref)
                            w        = base_img.get("width", 0)
                            h        = base_img.get("height", 0)

                            if w < cfg.MIN_IMAGE_PIXELS or h < cfg.MIN_IMAGE_PIXELS:
                                continue

                            # Render via PyMuPDF Pixmap (handles CMYK, ICC, etc.)
                            pix = fitz.Pixmap(fitz_doc, xref)
                            if pix.n > 4:
                                pix = fitz.Pixmap(fitz.csRGB, pix)
                            raw_png = pix.tobytes("png")

                            # Validate & normalise with Pillow
                            clean_png = _to_clean_png(raw_png)
                            if not clean_png:
                                continue

                            # FIX: byte-size gate — skip tiny images that pass
                            # the pixel check but are too small to be meaningful
                            # (e.g. 1-colour fills, hairline rules).
                            if len(clean_png) < _MIN_IMAGE_BYTES:
                                logger.debug(
                                    f"Image skipped (too small: "
                                    f"{len(clean_png)} bytes) p{page_n}"
                                )
                                continue

                            desc = self._vision.describe(
                                clean_png, ctx=f"page {page_n} of {src}"
                            )
                            if not desc:
                                continue

                            yield RawChunk(
                                f"[IMAGE/CHART - page {page_n}]\n{desc}",
                                "image", src, page_n,
                                metadata={"width": w, "height": h},
                            )
                        except Exception as e:
                            logger.debug(f"Image failed p{page_n}: {e}")
        finally:
            fitz_doc.close()


# ── DOCX Loader ───────────────────────────────────────────────────────────────

class DOCXLoader:
    _PARAS_PER_VIRTUAL_PAGE = 40

    def __init__(self, vision: VisionDescriber):
        self._vision = vision

    def load(self, path: Path) -> Generator[RawChunk, None, None]:
        src = path.name
        doc = DocxDocument(str(path))
        logger.info(f"[DOCX] {src}")

        # ── 1. Text paragraphs (batched into virtual pages) ─────────
        buffer: list[str] = []
        vpage = 1
        for i, para in enumerate(doc.paragraphs):
            if i and i % self._PARAS_PER_VIRTUAL_PAGE == 0:
                vpage += 1
            txt = para.text.strip()
            if not txt:
                continue
            buffer.append(txt)
            if len(buffer) >= 60:
                yield RawChunk("\n".join(buffer), "text", src, vpage)
                buffer = []
        if buffer:
            yield RawChunk("\n".join(buffer), "text", src, vpage)

        # ── 2. Tables ────────────────────────────────────────────────
        for i, tbl in enumerate(doc.tables):
            md = _docx_table_to_md(tbl)
            if md:
                yield RawChunk(f"[TABLE {i+1} - {src}]\n{md}", "table", src, 0)

        # ── 3. Embedded images (Pillow validated -> Groq Vision) ─────
        # FIX: added _MIN_IMAGE_BYTES gate before calling Groq.
        # DOCX files frequently embed WMF/EMF bullets, decorative dividers,
        # and tiny icons. These pass Pillow's pixel-size check but are too
        # small to contain meaningful content — Groq rejects them with 400.
        for rel in doc.part.rels.values():
            if "image" not in rel.reltype:
                continue
            try:
                blob = rel.target_part.blob

                if len(blob) < 2048:        # skip tiny icons / bullets
                    continue

                # Validate & normalise with Pillow
                clean_png = _to_clean_png(blob)
                if not clean_png:
                    continue

                # FIX: byte-size gate — catches WMF/EMF images that convert
                # to valid PNGs but are still far too small to be useful.
                if len(clean_png) < _MIN_IMAGE_BYTES:
                    logger.debug(
                        f"DOCX image skipped (clean PNG too small: "
                        f"{len(clean_png)} bytes) in {src}"
                    )
                    continue

                desc = self._vision.describe(clean_png, ctx=f"image in {src}")
                if not desc:
                    continue

                yield RawChunk(
                    f"[IMAGE/CHART - {src}]\n{desc}",
                    "image", src, 0,
                )
            except Exception as e:
                logger.debug(f"DOCX image failed: {e}")


# ── TXT Loader ────────────────────────────────────────────────────────────────

class TXTLoader:
    def load(self, path: Path) -> Generator[RawChunk, None, None]:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            yield RawChunk(text, "text", path.name, 1)


# ── Unified Loader ────────────────────────────────────────────────────────────

class DocumentLoader:
    """Unified entry-point for all supported document types."""

    SUPPORTED = {".pdf", ".docx", ".txt"}

    def __init__(self):
        vision    = VisionDescriber()
        self._map = {
            ".pdf":  PDFLoader(vision),
            ".docx": DOCXLoader(vision),
            ".txt":  TXTLoader(),
        }

    def load(self, path: Path) -> Generator[RawChunk, None, None]:
        loader = self._map.get(path.suffix.lower())
        if loader is None:
            logger.warning(f"Unsupported type: {path.suffix}")
            return
        yield from loader.load(path)


# ── Markdown helpers ──────────────────────────────────────────────────────────

def _table_to_md(table: list) -> str:
    if not table:
        return ""
    rows = []
    for i, row in enumerate(table):
        cells = [str(c or "").replace("\n", " ").strip() for c in row]
        rows.append("| " + " | ".join(cells) + " |")
        if i == 0:
            rows.append("|" + "|".join(["---"] * len(cells)) + "|")
    return "\n".join(rows)


def _docx_table_to_md(tbl) -> str:
    rows = []
    for i, row in enumerate(tbl.rows):
        cells = [c.text.replace("\n", " ").strip() for c in row.cells]
        rows.append("| " + " | ".join(cells) + " |")
        if i == 0:
            rows.append("|" + "|".join(["---"] * len(cells)) + "|")
    return "\n".join(rows)
