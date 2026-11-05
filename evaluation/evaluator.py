"""
Evaluation Layer
================
Implements three reference-free RAG metrics, all backed by Groq LLM as judge.
Also supports optional RAGAS integration.

Metrics
-------
  faithfulness      — every answer claim is supported by the retrieved context
  answer_relevancy  — the answer directly addresses the question
  context_precision — retrieved chunks are relevant to the question

Results are appended to eval_log.jsonl for the Streamlit dashboard.
"""
from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

import config as cfg

logger = logging.getLogger(__name__)


# ── Groq judge helper ─────────────────────────────────────────────────────────

class _Judge:
    def __init__(self):
        self._llm = ChatGroq(
            model=cfg.GROQ_FAST_MODEL,
            api_key=cfg.GROQ_API_KEY,
            temperature=0.0,
            max_tokens=512,
        )

    def score(self, system: str, user: str) -> dict:
        """Return JSON dict with 'score' (0-1) and 'reason'."""
        try:
            resp = self._llm.invoke([
                SystemMessage(content=system),
                HumanMessage(content=user),
            ])
            raw = resp.content.strip()
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                return json.loads(m.group())
        except Exception as e:
            logger.warning(f"Judge failed: {e}")
        return {"score": 0.0, "reason": "evaluation error"}


_judge = _Judge()


# ── Individual metrics ────────────────────────────────────────────────────────

def _faithfulness(answer: str, context: str) -> dict:
    system = (
        "You are a strict faithfulness evaluator. "
        "Check whether EVERY factual claim in the Answer is directly supported "
        "by the Context. Respond with JSON only: "
        '{"score": 0.0-1.0, "reason": "one sentence"}'
    )
    user = f"Context:\n{context[:3000]}\n\nAnswer:\n{answer}"
    return _judge.score(system, user)


def _answer_relevancy(question: str, answer: str) -> dict:
    system = (
        "You are an answer relevancy evaluator. "
        "Does the Answer fully and directly address the Question? "
        "Penalise incomplete or off-topic answers. "
        'Respond with JSON only: {"score": 0.0-1.0, "reason": "one sentence"}'
    )
    user = f"Question:\n{question}\n\nAnswer:\n{answer}"
    return _judge.score(system, user)


def _context_precision(question: str, contexts: List[str]) -> dict:
    snippets = "\n---\n".join(c[:500] for c in contexts[:5])
    system = (
        "You are a context precision evaluator. "
        "What fraction of the provided Context snippets are genuinely relevant "
        "to answering the Question? "
        'Respond with JSON only: {"score": 0.0-1.0, "reason": "one sentence"}'
    )
    user = f"Question:\n{question}\n\nContext snippets:\n{snippets}"
    return _judge.score(system, user)


# ── Evaluator ─────────────────────────────────────────────────────────────────

class Evaluator:
    def __init__(self, log_path: Path = cfg.EVAL_LOG_PATH):
        self.log_path = log_path

    def evaluate(
        self,
        question: str,
        answer:   str,
        sources:  List[dict],
        contexts: Optional[List[str]] = None,
        latency_s: float = 0.0,
    ) -> dict:
        """Run all three metrics and log the result."""
        t0 = time.time()

        context_texts = contexts or [s.get("source", "") for s in sources]
        context_joined = "\n\n".join(context_texts[:5])

        faith  = _faithfulness(answer, context_joined)
        rel    = _answer_relevancy(question, answer)
        prec   = _context_precision(question, context_texts)

        result = {
            "timestamp":        datetime.utcnow().isoformat(),
            "question":         question,
            "answer_length":    len(answer),
            "sources_count":    len(sources),
            "latency_s":        round(latency_s, 2),
            "eval_latency_s":   round(time.time() - t0, 2),
            "faithfulness":     {"score": faith.get("score", 0), "reason": faith.get("reason", "")},
            "answer_relevancy": {"score": rel.get("score", 0),   "reason": rel.get("reason", "")},
            "context_precision":{"score": prec.get("score", 0),  "reason": prec.get("reason", "")},
            "composite_score":  round(
                (faith.get("score", 0) * 0.4 +
                 rel.get("score", 0)   * 0.4 +
                 prec.get("score", 0)  * 0.2), 3
            ),
        }

        self._append_log(result)
        return result

    def _append_log(self, record: dict):
        try:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(record) + "\n")
        except Exception as e:
            logger.warning(f"Could not write eval log: {e}")

    def load_history(self, last_n: int = 100) -> List[dict]:
        if not self.log_path.exists():
            return []
        records = []
        with open(self.log_path) as f:
            for line in f:
                try:
                    records.append(json.loads(line.strip()))
                except Exception:
                    pass
        return records[-last_n:]

    def aggregate(self, records: List[dict]) -> dict:
        if not records:
            return {}
        def avg(key):
            vals = [r[key]["score"] for r in records if key in r]
            return round(sum(vals) / len(vals), 3) if vals else 0.0

        return {
            "total_queries":        len(records),
            "avg_faithfulness":     avg("faithfulness"),
            "avg_answer_relevancy": avg("answer_relevancy"),
            "avg_context_precision":avg("context_precision"),
            "avg_composite":        round(sum(r.get("composite_score", 0) for r in records) / len(records), 3),
            "avg_latency_s":        round(sum(r.get("latency_s", 0) for r in records) / len(records), 2),
        }
