"""
FastAPI Serving Layer
=====================
Endpoints:
  POST /chat            — sync Q&A (JSON response)
  WS   /ws/chat         — streaming Q&A (token-by-token via WebSocket)
  GET  /health          — liveness check
  GET  /status          — ingestion & vector-DB status
  GET  /sources         — list indexed source files
  GET  /eval/history    — last N evaluation records
  POST /eval/run        — trigger evaluation on a question/answer pair
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import config as cfg
from ingestion.manifest import Manifest
from orchestration.graph import RAGGraph
from evaluation.evaluator import Evaluator
from vectordb.chroma_store import ChromaStore

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# ── Shared singletons ─────────────────────────────────────────────────────────
_graph:     RAGGraph | None   = None
_evaluator: Evaluator | None  = None
_store:     ChromaStore | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _graph, _evaluator, _store
    cfg.validate()
    logger.info("Initialising RAG components…")
    _store     = ChromaStore()
    _graph     = RAGGraph()
    _evaluator = Evaluator()
    logger.info(f"Vector DB: {_store.count()} chunks ready.")
    yield
    logger.info("Shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="Production RAG Chatbot API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


# ── Pydantic models ───────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str
    evaluate: bool = False


class EvalRequest(BaseModel):
    question:  str
    answer:    str
    sources:   list = []
    latency_s: float = 0.0


# ── REST endpoints ────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "chunks": _store.count() if _store else 0}


@app.get("/status")
async def status():
    m = Manifest()
    return {
        **m.summary(),
        "vector_db_chunks": _store.count() if _store else 0,
    }


@app.get("/sources")
async def sources():
    return {"sources": _store.get_sources() if _store else []}


@app.post("/chat")
async def chat(req: ChatRequest):
    if not _graph:
        raise HTTPException(503, "Graph not initialised")
    t0    = time.time()
    state = _graph.invoke(req.question)
    lat   = time.time() - t0

    result = {
        "question": req.question,
        "answer":   state["answer"],
        "sources":  state.get("sources", []),
        "latency_s": round(lat, 2),
    }

    if req.evaluate and _evaluator:
        contexts = [d.page_content for d in state.get("reranked_docs", [])]
        eval_res = _evaluator.evaluate(
            req.question, state["answer"],
            state.get("sources", []), contexts, lat,
        )
        result["evaluation"] = eval_res

    return result


@app.get("/eval/history")
async def eval_history(n: int = 50):
    if not _evaluator:
        raise HTTPException(503, "Evaluator not initialised")
    records = _evaluator.load_history(n)
    return {"records": records, "aggregate": _evaluator.aggregate(records)}


@app.post("/eval/run")
async def eval_run(req: EvalRequest):
    if not _evaluator:
        raise HTTPException(503, "Evaluator not initialised")
    result = _evaluator.evaluate(
        req.question, req.answer, req.sources, latency_s=req.latency_s
    )
    return result


# ── WebSocket streaming ───────────────────────────────────────────────────────

@app.websocket("/ws/chat")
async def ws_chat(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            raw  = await websocket.receive_text()
            data = json.loads(raw)
            question = data.get("question", "")
            if not question:
                await websocket.send_json({"type": "error", "content": "Empty question"})
                continue

            # Stream tokens
            await websocket.send_json({"type": "start", "question": question})
            full_answer = []
            async for token in _graph.astream_answer(question):
                await websocket.send_json({"type": "token", "content": token})
                full_answer.append(token)

            # Final state for sources
            state = _graph.get_full_state(question)
            await websocket.send_json({
                "type":    "done",
                "sources": state.get("sources", []),
                "answer":  "".join(full_answer),
            })
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected.")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        await websocket.send_json({"type": "error", "content": str(e)})


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("serving.api:app", host=cfg.API_HOST, port=cfg.API_PORT, reload=False)
