"""
LangGraph RAG Graph
===================

Flow:
    START
      │
      ▼
  expand_query          → generate 3 query variants (Groq fast model)
      │
      ▼
  hybrid_retrieve       → BM25 + Dense, multi-query
      │
      ▼
  rerank                → Jina Reranker API
      │
      ▼
  check_context         → enough context? If not → web_fallback note
      │
      ▼
  generate              → Groq LLM with streamed answer + citations
      │
      ▼
    END
"""
from __future__ import annotations

import json
import logging
from typing import Annotated, AsyncGenerator, List, Optional

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

import config as cfg
from retrieval.retriever import HybridRetriever
from retrieval.reranker import JinaReranker
from vectordb.chroma_store import ChromaStore

logger = logging.getLogger(__name__)


# ── State ─────────────────────────────────────────────────────────────────────

class RAGState(TypedDict):
    question:       str
    query_variants: List[str]
    retrieved_docs: List[Document]
    reranked_docs:  List[Document]
    context:        str
    answer:         str
    sources:        List[dict]
    has_context:    bool


# ── LLM clients ───────────────────────────────────────────────────────────────

def _llm(model: str = cfg.GROQ_LLM_MODEL, temperature: float = cfg.TEMPERATURE) -> ChatGroq:
    return ChatGroq(
        model=model,
        api_key=cfg.GROQ_API_KEY,
        temperature=temperature,
        max_tokens=cfg.MAX_TOKENS,
    )


# ── System prompt ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are a precise, expert AI assistant. Answer the user's question
using ONLY the provided context. Follow these rules strictly:

1. Base every claim on the context. Do not add external knowledge.
2. If the context is insufficient, say exactly:
   "The provided documents do not contain enough information to answer this question."
3. Cite your sources at the end in this exact format:
   **Sources:** [filename, page X] | [filename, page Y]
4. For tables and flowcharts referenced in context, summarise them clearly.
5. Be concise but thorough. Use bullet points for lists.

Context:
{context}
"""


# ── Node functions ────────────────────────────────────────────────────────────

def _make_expand_query_node(fast_llm: ChatGroq):
    def expand_query(state: RAGState) -> dict:
        question = state["question"]
        prompt = (
            f"Generate exactly 3 concise, diverse search query variants for:\n"
            f"'{question}'\n"
            f"Return a JSON array of 3 strings only. No explanation."
        )
        try:
            resp = fast_llm.invoke([HumanMessage(content=prompt)])
            raw = resp.content.strip()
            # Parse JSON array
            start = raw.find("[")
            end   = raw.rfind("]") + 1
            variants = json.loads(raw[start:end]) if start != -1 else [question]
        except Exception as e:
            logger.warning(f"Query expansion failed: {e}")
            variants = [question]

        variants = [question] + [v for v in variants if v != question][:2]
        logger.debug(f"Query variants: {variants}")
        return {"query_variants": variants}

    return expand_query


def _make_retrieve_node(retriever: HybridRetriever):
    def hybrid_retrieve(state: RAGState) -> dict:
        docs = retriever.retrieve_multi_query(
            state["query_variants"],
            k=cfg.TOP_K_RETRIEVAL,
        )
        return {"retrieved_docs": docs}

    return hybrid_retrieve


def _make_rerank_node(reranker: JinaReranker):
    def rerank(state: RAGState) -> dict:
        docs = reranker.rerank(state["question"], state["retrieved_docs"])
        return {"reranked_docs": docs}

    return rerank


def _check_context(state: RAGState) -> dict:
    docs = state["reranked_docs"]
    has_context = bool(docs) and any(len(d.page_content.strip()) > 20 for d in docs)

    if not has_context:
        return {"has_context": False, "context": "", "sources": []}

    # Build context string
    context_parts = []
    sources = []
    for i, doc in enumerate(docs):
        m    = doc.metadata
        src  = m.get("source", "unknown")
        page = m.get("page", "?")
        ctype = m.get("chunk_type", "text")
        header = f"[{i+1}] {src} (page {page}, type: {ctype})"
        context_parts.append(f"{header}\n{doc.page_content}")
        sources.append({"source": src, "page": page, "type": ctype,
                        "score": m.get("rerank_score", 0)})

    return {
        "has_context": True,
        "context":     "\n\n---\n\n".join(context_parts),
        "sources":     sources,
    }


def _make_generate_node(main_llm: ChatGroq):
    def generate(state: RAGState) -> dict:
        if not state["has_context"]:
            return {
                "answer": (
                    "The provided documents do not contain enough information "
                    "to answer this question."
                )
            }
        messages = [
            SystemMessage(content=_SYSTEM_PROMPT.format(context=state["context"])),
            HumanMessage(content=state["question"]),
        ]
        resp   = main_llm.invoke(messages)
        answer = resp.content.strip()
        return {"answer": answer}

    return generate


# ── Graph builder ─────────────────────────────────────────────────────────────

class RAGGraph:
    def __init__(self):
        store     = ChromaStore()
        retriever = HybridRetriever(store)
        reranker  = JinaReranker()
        fast_llm  = _llm(model=cfg.GROQ_FAST_MODEL)
        main_llm  = _llm(model=cfg.GROQ_LLM_MODEL)

        g = StateGraph(RAGState)
        g.add_node("expand_query",    _make_expand_query_node(fast_llm))
        g.add_node("hybrid_retrieve", _make_retrieve_node(retriever))
        g.add_node("rerank",          _make_rerank_node(reranker))
        g.add_node("check_context",   _check_context)
        g.add_node("generate",        _make_generate_node(main_llm))

        g.add_edge(START,             "expand_query")
        g.add_edge("expand_query",    "hybrid_retrieve")
        g.add_edge("hybrid_retrieve", "rerank")
        g.add_edge("rerank",          "check_context")
        g.add_edge("check_context",   "generate")
        g.add_edge("generate",        END)

        self._app = g.compile()
        self._main_llm = main_llm
        self._store = store

    # ── Sync invoke ───────────────────────────────────────────────────────────

    def invoke(self, question: str) -> RAGState:
        return self._app.invoke({"question": question})

    # ── Async streaming ───────────────────────────────────────────────────────

    async def astream_answer(self, question: str) -> AsyncGenerator[str, None]:
        """Stream answer tokens after context retrieval."""
        # Run retrieval synchronously (fast), then stream generation
        state = self._app.invoke(
            {"question": question},
            # Stop before generation to stream it separately
        )
        # state already has the full answer from the sync run;
        # For real streaming: use ChatGroq.astream directly
        if not state.get("has_context", False):
            yield state.get("answer", "No relevant context found.")
            return

        messages = [
            SystemMessage(
                content=_SYSTEM_PROMPT.format(context=state["context"])
            ),
            HumanMessage(content=question),
        ]
        from langchain_groq import ChatGroq
        streaming_llm = ChatGroq(
            model=cfg.GROQ_LLM_MODEL,
            api_key=cfg.GROQ_API_KEY,
            temperature=cfg.TEMPERATURE,
            max_tokens=cfg.MAX_TOKENS,
            streaming=True,
        )
        async for chunk in streaming_llm.astream(messages):
            if chunk.content:
                yield chunk.content

    def get_full_state(self, question: str) -> RAGState:
        """Return complete pipeline state (for evaluation / debugging)."""
        return self.invoke(question)
