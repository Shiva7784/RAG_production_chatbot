"""
main.py — Entry point
=====================

Usage
-----
  # First run (or when new data added):
  python main.py --data

  # Subsequent runs (use existing vector DB):
  python main.py

  # Force full re-ingestion (wipes ChromaDB):
  python main.py --data --force

  # Start FastAPI backend only:
  python main.py --api

  # Start Streamlit UI only (default):
  python main.py --ui
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

# Ensure project root is on path
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# ── FIX: Force UTF-8 on Windows BEFORE any logging is configured ─────────────
# Without this, StreamHandler uses the console's default encoding (cp1252 on
# Windows), which crashes on Unicode characters like ✓ (\u2713) and → (\u2192).
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
# ─────────────────────────────────────────────────────────────────────────────

import config as cfg

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        # stream= must be set explicitly so it picks up the reconfigured stdout
        logging.StreamHandler(stream=sys.stdout),
        # encoding="utf-8" ensures the log FILE never hits cp1252 either
        logging.FileHandler(ROOT / "app.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


def run_ingestion(force: bool = False):
    """Run the ingestion pipeline."""
    from ingestion.pipeline import IngestionPipeline

    pipeline = IngestionPipeline()
    if force:
        logger.info("Force mode: full re-ingestion.")
        result = pipeline.run_full()
    else:
        result = pipeline.run_auto()

    logger.info(f"Ingestion complete: {result}")
    return result


def start_api():
    """Launch FastAPI backend."""
    import uvicorn
    logger.info(f"Starting FastAPI on {cfg.API_HOST}:{cfg.API_PORT}")
    uvicorn.run(
        "serving.api:app",
        host=cfg.API_HOST,
        port=cfg.API_PORT,
        reload=False,
        log_level="info",
    )


def start_ui():
    """Launch Streamlit UI."""
    ui_path = ROOT / "ui" / "streamlit_app.py"
    logger.info(f"Starting Streamlit UI: {ui_path}")
    cmd = [
        sys.executable, "-m", "streamlit", "run",
        str(ui_path),
        "--server.port", "8501",
        "--server.address", "0.0.0.0",
        "--theme.primaryColor", "#667eea",
        "--theme.backgroundColor", "#ffffff",
        "--theme.secondaryBackgroundColor", "#f8f9fa",
    ]
    subprocess.run(cmd, check=True)


def start_both():
    """Launch FastAPI + Streamlit in parallel processes."""
    import multiprocessing

    logger.info("Starting FastAPI + Streamlit in parallel…")
    api_proc = multiprocessing.Process(target=start_api,  daemon=True)
    ui_proc  = multiprocessing.Process(target=start_ui,   daemon=False)

    api_proc.start()
    logger.info(f"FastAPI PID: {api_proc.pid}")
    ui_proc.start()
    logger.info(f"Streamlit PID: {ui_proc.pid}")

    try:
        ui_proc.join()
    except KeyboardInterrupt:
        logger.info("Shutting down…")
    finally:
        api_proc.terminate()


def main():
    parser = argparse.ArgumentParser(description="Production RAG Chatbot")
    parser.add_argument(
        "--data",   action="store_true",
        help="Run ingestion pipeline (detect new/changed files)"
    )
    parser.add_argument(
        "--force",  action="store_true",
        help="Force full re-ingestion (wipes existing ChromaDB)"
    )
    parser.add_argument(
        "--api",    action="store_true",
        help="Start FastAPI backend only"
    )
    parser.add_argument(
        "--ui",     action="store_true",
        help="Start Streamlit UI only (default)"
    )
    args = parser.parse_args()

    # ── Validate environment ─────────────────────────────────────────────────
    try:
        cfg.validate()
    except EnvironmentError as e:
        logger.error(str(e))
        sys.exit(1)

    # ── Ingestion phase ──────────────────────────────────────────────────────
    if args.data or args.force:
        logger.info("=" * 60)
        logger.info("INGESTION PHASE")
        logger.info("=" * 60)
        result = run_ingestion(force=args.force)
        if result.get("errors"):
            for err in result["errors"]:
                logger.error(f"  x {err['file']}: {err['error']}")
        ingested = result.get("ingested", 0)
        skipped  = result.get("skipped", 0)
        logger.info(f"Ingested: {ingested} files | Skipped (unchanged): {skipped} files")
        logger.info("=" * 60)
    else:
        # No --data flag → check if DB is empty
        from vectordb.chroma_store import ChromaStore
        store = ChromaStore()
        if store.count() == 0:
            logger.warning(
                "Vector DB is empty and --data flag not provided. "
                "Run: python main.py --data   to ingest your documents."
            )

    # ── Serving phase ────────────────────────────────────────────────────────
    if args.api:
        start_api()
    elif args.ui:
        start_ui()
    else:
        # Default: start both
        start_both()


if __name__ == "__main__":
    main()
