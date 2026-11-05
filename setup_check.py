"""
setup_check.py — Run before starting the app to validate environment.

Usage:
    python setup_check.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

PASS = "✅"
FAIL = "❌"
WARN = "⚠️ "

def check(label, fn):
    try:
        result = fn()
        print(f"  {PASS}  {label}" + (f": {result}" if result else ""))
        return True
    except Exception as e:
        print(f"  {FAIL}  {label}: {e}")
        return False

print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("   Production RAG Chatbot — Setup Validator")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")

errors = 0

# ── 1. API Keys ────────────────────────────────────────────────
print("① API Keys")
from dotenv import load_dotenv; load_dotenv()
import config as cfg

ok_groq = check("GROQ_API_KEY set",  lambda: bool(cfg.GROQ_API_KEY)  or (_ for _ in ()).throw(ValueError("Not set")))
ok_jina = check("JINA_API_KEY set",  lambda: bool(cfg.JINA_API_KEY)  or (_ for _ in ()).throw(ValueError("Not set")))
if not ok_groq: errors += 1
if not ok_jina: errors += 1

# ── 2. Python packages ─────────────────────────────────────────
print("\n② Python Packages")
packages = [
    ("groq",            "groq"),
    ("langchain",       "langchain"),
    ("langchain_groq",  "langchain_groq"),
    ("langgraph",       "langgraph"),
    ("chromadb",        "chromadb"),
    ("PyMuPDF",         "fitz"),
    ("pdfplumber",      "pdfplumber"),
    ("python-docx",     "docx"),
    ("rank-bm25",       "rank_bm25"),
    ("fastapi",         "fastapi"),
    ("streamlit",       "streamlit"),
    ("plotly",          "plotly"),
    ("tenacity",        "tenacity"),
]
for pkg, imp in packages:
    ok = check(pkg, lambda i=imp: __import__(i))
    if not ok: errors += 1

# ── 3. Groq API connectivity ──────────────────────────────────
print("\n③ Groq API Connectivity")
if ok_groq:
    def test_groq():
        from groq import Groq
        client = Groq(api_key=cfg.GROQ_API_KEY)
        resp = client.chat.completions.create(
            model=cfg.GROQ_FAST_MODEL,
            messages=[{"role":"user","content":"Reply with the single word: OK"}],
            max_tokens=5,
        )
        return resp.choices[0].message.content.strip()
    ok = check(f"Groq LLM ({cfg.GROQ_FAST_MODEL})", test_groq)
    if not ok: errors += 1
else:
    print(f"  {WARN} Skipped (no API key)")

# ── 4. Jina AI connectivity ───────────────────────────────────
print("\n④ Jina AI Connectivity")
if ok_jina:
    def test_jina_embed():
        import requests
        resp = requests.post(
            "https://api.jina.ai/v1/embeddings",
            json={"input": ["test"], "model": cfg.JINA_EMBED_MODEL},
            headers={"Authorization": f"Bearer {cfg.JINA_API_KEY}"},
            timeout=15,
        )
        resp.raise_for_status()
        dim = len(resp.json()["data"][0]["embedding"])
        return f"dim={dim}"
    ok = check(f"Jina Embeddings ({cfg.JINA_EMBED_MODEL})", test_jina_embed)
    if not ok: errors += 1

    def test_jina_rerank():
        import requests
        resp = requests.post(
            "https://api.jina.ai/v1/rerank",
            json={"model": cfg.JINA_RERANK_MODEL, "query": "test query",
                  "documents": ["doc a", "doc b"], "top_n": 1},
            headers={"Authorization": f"Bearer {cfg.JINA_API_KEY}"},
            timeout=15,
        )
        resp.raise_for_status()
        return f"top score={resp.json()['results'][0]['relevance_score']:.3f}"
    ok = check(f"Jina Reranker ({cfg.JINA_RERANK_MODEL})", test_jina_rerank)
    if not ok: errors += 1
else:
    print(f"  {WARN} Skipped (no API key)")

# ── 5. ChromaDB ────────────────────────────────────────────────
print("\n⑤ ChromaDB")
def test_chroma():
    import chromadb
    client = chromadb.PersistentClient(path=str(cfg.CHROMA_DIR))
    col = client.get_or_create_collection("testcollection")
    col.upsert(ids=["t1"], documents=["hello world"],
               embeddings=[[0.1]*cfg.EMBED_DIMENSION])
    r = col.count()
    client.delete_collection("testcollection")
    return f"{r} doc written & deleted"
ok = check("ChromaDB read/write", test_chroma)
if not ok: errors += 1

# ── 6. Data directory ─────────────────────────────────────────
print("\n⑥ Data Directory")
from ingestion.manifest import SUPPORTED
data_files = [f for f in cfg.DATA_DIR.iterdir() if f.suffix.lower() in SUPPORTED] \
             if cfg.DATA_DIR.exists() else []
check("data/ folder exists", lambda: str(cfg.DATA_DIR))
if data_files:
    check(f"Documents found ({len(data_files)})",
          lambda: ", ".join(f.name for f in data_files[:3]))
else:
    print(f"  {WARN} No documents in data/ — add PDF/DOCX/TXT files before ingesting")

# ── Summary ────────────────────────────────────────────────────
print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
if errors == 0:
    print(f"  {PASS}  All checks passed! Ready to run:\n")
    if data_files:
        print("      python main.py --data   # ingest + start")
    else:
        print("      1. Add documents to data/")
        print("      2. python main.py --data")
else:
    print(f"  {FAIL}  {errors} check(s) failed. Fix errors above before starting.")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")
sys.exit(0 if errors == 0 else 1)
