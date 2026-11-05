# 🤖 Production RAG Chatbot

A production-grade Retrieval-Augmented Generation chatbot with **auto-ingestion**, **Groq LLM**, **Jina AI embeddings/reranking**, and full **evaluation** — covering all 7 architecture layers.

---

## Architecture (7 Layers)

```
① Ingestion    PDF/DOCX/TXT → text + tables (pdfplumber) + images (Groq Vision)
                    ↓
               Recursive chunking (1 000 chars / 200 overlap)
                    ↓
② Vector DB    Jina embeddings → ChromaDB (persistent, cosine similarity)
                    ↓
③ Retrieval    BM25 (sparse) + ChromaDB (dense) → RRF merge → Jina Reranker
                    ↓
④ Generation   LangGraph graph → Groq llama-3.3-70b-versatile (streaming)
                    ↓
⑤ Evaluation   Faithfulness · Answer Relevancy · Context Precision (Groq judge)
                    ↓
⑥ Serving      FastAPI (REST + WebSocket)
                    ↓
⑦ UI           Streamlit (Chat · Evaluation dashboard · Document manager)
```

---

## Tech Stack

| Component         | Technology                              |
|-------------------|-----------------------------------------|
| LLM               | Groq `llama-3.3-70b-versatile`          |
| Vision (charts)   | Groq `llama-3.2-11b-vision-preview`     |
| Fast tasks        | Groq `llama3-8b-8192`                   |
| Embeddings        | Jina AI `jina-embeddings-v2-base-en`    |
| Reranking         | Jina AI `jina-reranker-v2-base-multilingual` |
| Vector DB         | ChromaDB (local persistent)             |
| Sparse retrieval  | BM25 (rank-bm25)                        |
| Orchestration     | LangGraph                               |
| Backend           | FastAPI + WebSocket                     |
| UI                | Streamlit                               |
| PDF parsing       | PyMuPDF + pdfplumber                    |
| DOCX parsing      | python-docx                             |

> **No HuggingFace models. No local model downloads. All inference via API.**

---

## Quick Start

### 1. Install dependencies
```bash
uv pip install -r requirements.txt
```

### 2. Configure API keys
```bash
cp .env.example .env
# Edit .env — add GROQ_API_KEY and JINA_API_KEY
```

Get your keys:
- Groq: https://console.groq.com
- Jina AI: https://jina.ai (free 1M token tier)

### 3. Add your documents
```bash
cp your_documents/*.pdf data/
cp your_documents/*.docx data/
```

### 4. First run (with ingestion)
```bash
python main.py --data
```

### 5. Subsequent runs (skip ingestion if no new files)
```bash
python main.py
```

### 6. Force full re-ingestion
```bash
python main.py --data --force
```

---

## Auto-Ingestion Logic

```
python main.py --data
       │
       ▼
  Scan data/ folder
       │
       ├─ File not in manifest? → INGEST
       ├─ File MD5 changed?     → RE-INGEST (delete old chunks + re-index)
       └─ File unchanged?       → SKIP

python main.py   (no --data)
       │
       ▼
  Use existing ChromaDB directly
```

---

## Document Processing

For each PDF page / DOCX section:

| Content Type | Extraction Tool       | Result                               |
|--------------|-----------------------|--------------------------------------|
| Text         | PyMuPDF               | Raw text chunks                      |
| Tables       | pdfplumber / python-docx | Markdown table chunks              |
| Flowcharts   | PyMuPDF → Groq Vision | Natural language description chunk  |
| Images       | PyMuPDF → Groq Vision | Detailed description chunk          |
| DOCX images  | python-docx → Groq Vision | Description chunk                |

Images/flowcharts are described using `llama-3.2-11b-vision-preview` via Groq API.

---

## Running Components Separately

```bash
# UI only (Streamlit on :8501)
python main.py --ui

# API only (FastAPI on :8000)
python main.py --api

# Both (default)
python main.py
```

---

## API Endpoints

| Method | Endpoint          | Description                         |
|--------|-------------------|-------------------------------------|
| GET    | `/health`         | Liveness check                      |
| GET    | `/status`         | Ingestion + DB status               |
| GET    | `/sources`        | List indexed filenames              |
| POST   | `/chat`           | Sync Q&A with optional evaluation   |
| WS     | `/ws/chat`        | Streaming WebSocket chat            |
| GET    | `/eval/history`   | Last N evaluation records           |
| POST   | `/eval/run`       | Run evaluation on a Q&A pair        |

---

## Evaluation Metrics

All evaluated by Groq LLM-as-judge (no human labels needed):

| Metric             | Weight | Description                                      |
|--------------------|--------|--------------------------------------------------|
| Faithfulness       | 40%    | Every claim in the answer is in the context      |
| Answer Relevancy   | 40%    | Answer directly addresses the question            |
| Context Precision  | 20%    | Retrieved chunks are relevant to the question    |
| **Composite**      | —      | Weighted average of above                        |

Results logged to `eval_log.jsonl` and visualised in the Streamlit dashboard.

---

## Project Structure

```
rag_chatbot/
├── data/                    ← place PDF/DOCX/TXT files here
├── chroma_db/               ← auto-created, persistent vector store
├── ingestion/
│   ├── loader.py            ← PDF/DOCX/TXT with table + image extraction
│   ├── chunker.py           ← recursive chunker
│   ├── embedder.py          ← Jina AI embeddings (LangChain + ChromaDB compatible)
│   ├── manifest.py          ← MD5-based auto-ingestion tracker
│   └── pipeline.py          ← full ingestion orchestrator
├── vectordb/
│   └── chroma_store.py      ← ChromaDB wrapper
├── retrieval/
│   ├── retriever.py         ← hybrid BM25 + dense + RRF
│   └── reranker.py          ← Jina AI reranker
├── orchestration/
│   └── graph.py             ← LangGraph RAG graph (expand → retrieve → rerank → generate)
├── evaluation/
│   └── evaluator.py         ← Groq LLM-as-judge evaluation
├── serving/
│   └── api.py               ← FastAPI REST + WebSocket
├── ui/
│   └── streamlit_app.py     ← Streamlit chat + eval dashboard + doc manager
├── config.py                ← central config from .env
├── main.py                  ← entry point with --data flag
├── requirements.txt
└── .env.example
```
