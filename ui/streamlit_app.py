"""
Streamlit RAG Chatbot UI
========================
Tabs:
  💬 Chat          — streaming Q&A with source citations
  📊 Evaluation    — real-time metrics dashboard (Plotly charts)
  📁 Documents     — ingestion status, file management
  ⚙️ Settings      — model config, thresholds
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import config as cfg
from ingestion.manifest import Manifest
from orchestration.graph import RAGGraph
from evaluation.evaluator import Evaluator
from vectordb.chroma_store import ChromaStore

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Production RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main .block-container { padding-top: 1.5rem; }
  .stChatMessage { border-radius: 10px; }
  .source-card {
    background: #f8f9fa; border-left: 4px solid #4CAF50;
    padding: 8px 12px; margin: 4px 0; border-radius: 4px;
    font-size: 0.85rem;
  }
  .metric-card {
    background: linear-gradient(135deg,#667eea,#764ba2);
    color:white; padding:12px; border-radius:10px; text-align:center;
  }
  .eval-good  { color: #28a745; font-weight:bold; }
  .eval-warn  { color: #ffc107; font-weight:bold; }
  .eval-bad   { color: #dc3545; font-weight:bold; }
  .chunk-badge {
    display:inline-block; padding:2px 8px; border-radius:12px;
    font-size:0.75rem; font-weight:600;
  }
  .badge-text  { background:#e3f2fd; color:#1565c0; }
  .badge-table { background:#e8f5e9; color:#2e7d32; }
  .badge-image { background:#fce4ec; color:#880e4f; }
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
def _init_session():
    defaults = {
        "messages":      [],
        "eval_history":  [],
        "graph":         None,
        "evaluator":     None,
        "store":         None,
        "auto_evaluate": True,
        "show_sources":  True,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_session()


# ── Cached singletons ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading RAG components…")
def _get_components():
    cfg.validate()
    store     = ChromaStore()
    graph     = RAGGraph()
    evaluator = Evaluator()
    return graph, evaluator, store

try:
    graph, evaluator, store = _get_components()
except EnvironmentError as e:
    st.error(f"⚠️ Configuration error: {e}")
    st.stop()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/robot.png", width=60)
    st.title("RAG Chatbot")
    st.caption("Powered by Groq + Jina AI")

    st.divider()
    n_chunks = store.count()
    st.metric("📦 Indexed chunks", f"{n_chunks:,}")

    manifest = Manifest()
    msummary = manifest.summary()
    st.metric("📄 Indexed files", msummary["total_files"])

    st.divider()
    st.subheader("⚙️ Settings")
    st.session_state.auto_evaluate = st.toggle(
        "Auto-evaluate responses", value=st.session_state.auto_evaluate
    )
    st.session_state.show_sources = st.toggle(
        "Show source citations", value=True
    )

    st.divider()
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(f"LLM: `{cfg.GROQ_LLM_MODEL}`")
    st.caption(f"Vision: `{cfg.GROQ_VISION_MODEL}`")
    st.caption(f"Embed: `{cfg.JINA_EMBED_MODEL}`")
    st.caption(f"Rerank: `{cfg.JINA_RERANK_MODEL}`")


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_chat, tab_eval, tab_docs, tab_settings = st.tabs([
    "💬 Chat", "📊 Evaluation", "📁 Documents", "⚙️ Settings"
])


# ═══════════════════════════════════════════════════════════
# TAB 1: CHAT
# ═══════════════════════════════════════════════════════════
with tab_chat:
    st.subheader("Chat with your documents")

    if n_chunks == 0:
        st.warning(
            "⚠️ No documents indexed yet. "
            "Add files to the `data/` folder and run:\n"
            "```bash\npython main.py --data\n```"
        )

    # Render history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources") and st.session_state.show_sources:
                with st.expander(f"📚 Sources ({len(msg['sources'])})", expanded=False):
                    for s in msg["sources"]:
                        badge_cls = f"badge-{s.get('type','text')}"
                        st.markdown(
                            f"<div class='source-card'>"
                            f"📄 <b>{s['source']}</b> · Page {s.get('page','?')} "
                            f"<span class='chunk-badge {badge_cls}'>{s.get('type','text')}</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
            if msg.get("eval"):
                ev = msg["eval"]
                with st.expander("📊 Quality Scores", expanded=False):
                    c1, c2, c3, c4 = st.columns(4)
                    _score_cols = [
                        (c1, "Faithfulness",     ev.get("faithfulness",{}).get("score",0)),
                        (c2, "Relevancy",         ev.get("answer_relevancy",{}).get("score",0)),
                        (c3, "Context Precision", ev.get("context_precision",{}).get("score",0)),
                        (c4, "Composite",         ev.get("composite_score",0)),
                    ]
                    for col, label, val in _score_cols:
                        color = "eval-good" if val>=0.7 else "eval-warn" if val>=0.4 else "eval-bad"
                        col.markdown(
                            f"**{label}**<br>"
                            f"<span class='{color}'>{val:.2f}</span>",
                            unsafe_allow_html=True,
                        )

    # Input
    if prompt := st.chat_input("Ask a question about your documents…", disabled=(n_chunks == 0)):
        # Append user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            status_bar  = st.status("🔍 Retrieving context…", expanded=False)
            streamed    = []
            t0          = time.time()

            try:
                # Streaming generation
                status_bar.update(label="✍️ Generating answer…")
                async def _stream():
                    async for tok in graph.astream_answer(prompt):
                        streamed.append(tok)
                        placeholder.markdown("".join(streamed) + "▌")

                import asyncio
                asyncio.run(_stream())
            except Exception:
                # Fallback: non-streaming
                state = graph.invoke(prompt)
                streamed = [state["answer"]]

            latency = time.time() - t0
            full_answer = "".join(streamed)
            placeholder.markdown(full_answer)
            status_bar.update(label=f"✅ Done in {latency:.1f}s", state="complete")

            # Full state for sources + eval
            full_state = graph.get_full_state(prompt)
            sources    = full_state.get("sources", [])
            contexts   = [d.page_content for d in full_state.get("reranked_docs", [])]

            eval_result = None
            if st.session_state.auto_evaluate and full_answer:
                with st.spinner("Evaluating response quality…"):
                    eval_result = evaluator.evaluate(
                        prompt, full_answer, sources, contexts, latency
                    )
                    st.session_state.eval_history.append(eval_result)

            # Save to history
            st.session_state.messages.append({
                "role":    "assistant",
                "content": full_answer,
                "sources": sources,
                "eval":    eval_result,
            })

            # Show sources inline
            if sources and st.session_state.show_sources:
                with st.expander(f"📚 Sources ({len(sources)})", expanded=True):
                    for s in sources:
                        badge_cls = f"badge-{s.get('type','text')}"
                        st.markdown(
                            f"<div class='source-card'>"
                            f"📄 <b>{s['source']}</b> · Page {s.get('page','?')} "
                            f"<span class='chunk-badge {badge_cls}'>{s.get('type','text')}</span>"
                            f"· score {s.get('score',0):.3f}"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

            st.rerun()


# ═══════════════════════════════════════════════════════════
# TAB 2: EVALUATION DASHBOARD
# ═══════════════════════════════════════════════════════════
with tab_eval:
    st.subheader("📊 Evaluation Dashboard")

    records = evaluator.load_history(100)
    if not records:
        st.info("No evaluation records yet. Enable **Auto-evaluate** in the chat tab and ask some questions.")
    else:
        agg = evaluator.aggregate(records)
        # KPI row
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Queries",       agg["total_queries"])
        c2.metric("Faithfulness",        f"{agg['avg_faithfulness']:.0%}")
        c3.metric("Answer Relevancy",    f"{agg['avg_answer_relevancy']:.0%}")
        c4.metric("Context Precision",   f"{agg['avg_context_precision']:.0%}")
        c5.metric("Avg Latency",         f"{agg['avg_latency_s']:.1f}s")

        st.divider()

        # Trend chart
        timestamps = [r["timestamp"][:16] for r in records]
        fig_trend = go.Figure()
        for metric, label, color in [
            ("faithfulness",      "Faithfulness",      "#2196F3"),
            ("answer_relevancy",  "Answer Relevancy",  "#4CAF50"),
            ("context_precision", "Context Precision", "#FF9800"),
        ]:
            scores = [r[metric]["score"] for r in records]
            fig_trend.add_trace(go.Scatter(
                x=timestamps, y=scores, name=label,
                mode="lines+markers",
                line=dict(color=color, width=2),
            ))
        fig_trend.update_layout(
            title="Metric Trends Over Time",
            yaxis=dict(range=[0, 1], title="Score"),
            xaxis_title="Query",
            height=350,
            template="plotly_white",
            legend=dict(orientation="h"),
        )
        st.plotly_chart(fig_trend, use_container_width=True)

        # Distribution chart
        composite = [r.get("composite_score", 0) for r in records]
        fig_dist = go.Figure(go.Histogram(
            x=composite, nbinsx=20,
            marker_color="#667eea", opacity=0.8,
        ))
        fig_dist.update_layout(
            title="Composite Score Distribution",
            xaxis_title="Score", yaxis_title="Count",
            height=280, template="plotly_white",
        )
        st.plotly_chart(fig_dist, use_container_width=True)

        # Recent records table
        st.subheader("Recent Evaluations")
        table_data = []
        for r in reversed(records[-20:]):
            table_data.append({
                "Timestamp":    r["timestamp"][:16],
                "Question":     r["question"][:60] + ("…" if len(r["question"]) > 60 else ""),
                "Faithfulness": f"{r['faithfulness']['score']:.2f}",
                "Relevancy":    f"{r['answer_relevancy']['score']:.2f}",
                "Precision":    f"{r['context_precision']['score']:.2f}",
                "Composite":    f"{r.get('composite_score',0):.2f}",
                "Latency (s)":  r.get("latency_s", 0),
            })
        st.dataframe(table_data, use_container_width=True, hide_index=True)

        if st.button("📥 Export Evaluation Log"):
            st.download_button(
                "Download eval_log.jsonl",
                data="\n".join(json.dumps(r) for r in records),
                file_name="eval_log.jsonl",
                mime="application/jsonl",
            )


# ═══════════════════════════════════════════════════════════
# TAB 3: DOCUMENTS
# ═══════════════════════════════════════════════════════════
with tab_docs:
    st.subheader("📁 Document Management")

    manifest = Manifest()
    summary  = manifest.summary()

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Files",  summary["total_files"])
    c2.metric("Total Chunks", f"{summary['total_chunks']:,}")
    c3.metric("Vector DB",    f"{store.count():,} chunks")

    st.divider()
    st.subheader("Ingested Files")

    files_data = summary.get("files", {})
    if not files_data:
        st.info("No files ingested yet.")
    else:
        rows = []
        for fname, info in files_data.items():
            rows.append({
                "File":         fname,
                "Chunks":       info.get("chunks", 0),
                "Size (KB)":    round(info.get("size_bytes", 0) / 1024, 1),
                "Ingested At":  info.get("ingested_at", "")[:16],
                "MD5 (short)":  info.get("md5", "")[:8],
            })
        st.dataframe(rows, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Add New Documents")
    st.markdown("""
1. Copy your **PDF / DOCX / TXT** files to the `data/` folder.
2. Stop the app (Ctrl+C) and re-run:
```bash
python main.py --data
```
The pipeline will detect new/changed files automatically, ingest them, and start the app.
    """)

    # Show data folder contents
    data_files = list(cfg.DATA_DIR.iterdir()) if cfg.DATA_DIR.exists() else []
    supported_exts = {".pdf", ".docx", ".txt"}
    doc_files = [f for f in data_files if f.suffix.lower() in supported_exts]
    all_tracked = set(files_data.keys())

    if doc_files:
        st.subheader("Files in `data/` folder")
        for f in doc_files:
            status = "✅ Ingested" if f.name in all_tracked else "⚠️ Not yet ingested"
            st.text(f"  {status}  {f.name}  ({f.stat().st_size // 1024} KB)")


# ═══════════════════════════════════════════════════════════
# TAB 4: SETTINGS
# ═══════════════════════════════════════════════════════════
with tab_settings:
    st.subheader("⚙️ Configuration")

    with st.expander("🤖 Model Settings", expanded=True):
        st.text_input("LLM Model (Groq)",       value=cfg.GROQ_LLM_MODEL,    disabled=True)
        st.text_input("Vision Model (Groq)",    value=cfg.GROQ_VISION_MODEL,  disabled=True)
        st.text_input("Fast Model (Groq)",      value=cfg.GROQ_FAST_MODEL,    disabled=True)
        st.text_input("Embedding (Jina AI)",    value=cfg.JINA_EMBED_MODEL,   disabled=True)
        st.text_input("Reranker (Jina AI)",     value=cfg.JINA_RERANK_MODEL,  disabled=True)
        st.caption("To change models, update your `.env` file and restart.")

    with st.expander("📐 Chunking & Retrieval"):
        st.metric("Chunk Size",         cfg.CHUNK_SIZE)
        st.metric("Chunk Overlap",      cfg.CHUNK_OVERLAP)
        st.metric("Top-K Retrieval",    cfg.TOP_K_RETRIEVAL)
        st.metric("Top-K Rerank",       cfg.TOP_K_RERANK)
        st.metric("BM25 Weight",        cfg.BM25_WEIGHT)
        st.metric("Dense Weight",       cfg.DENSE_WEIGHT)

    with st.expander("🌐 API Info"):
        st.markdown(f"""
| Service       | Purpose                  | Endpoint                          |
|---------------|--------------------------|-----------------------------------|
| **Groq**      | LLM inference + Vision   | `api.groq.com`                    |
| **Jina AI**   | Embeddings + Reranking   | `api.jina.ai`                     |
| **ChromaDB**  | Vector store (local)     | `{cfg.CHROMA_DIR}`                |
| **FastAPI**   | REST + WebSocket serving | `http://{cfg.API_HOST}:{cfg.API_PORT}` |
        """)

    with st.expander("📋 System Status"):
        st.json({
            "chroma_chunks":  store.count(),
            "manifest_files": summary["total_files"],
            "eval_records":   len(evaluator.load_history(1000)),
            "groq_model":     cfg.GROQ_LLM_MODEL,
            "jina_model":     cfg.JINA_EMBED_MODEL,
        })
