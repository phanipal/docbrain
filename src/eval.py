"""Retrieval and RAG evaluation."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.qa import QAEngine
from src.retriever import Retriever, SearchHit

log = logging.getLogger(__name__)


@dataclass
class QueryResult:
    query_id: str
    query: str
    doc_type: str
    hits: list[SearchHit]
    latency_ms: float
    correct_rank: int | None = None
    answer: str | None = None
    citations: list[str] = field(default_factory=list)
    faithfulness: float | None = None


def chunk_matches_query(hit: SearchHit, query_spec: dict) -> bool:
    """Check whether a retrieved chunk satisfies the ground truth for a query."""
    text_lower = hit.text.lower()

    if "expected_doc_pattern" in query_spec:
        doc_name = hit.metadata.get("doc_name", "").lower()
        if query_spec["expected_doc_pattern"].lower() not in doc_name:
            return False

    if "expected_page" in query_spec and hit.metadata.get("page_num") != query_spec["expected_page"]:
        return False

    if "keywords" in query_spec:
        kw_hits = sum(1 for kw in query_spec["keywords"] if kw.lower() in text_lower)
        if kw_hits < max(1, len(query_spec["keywords"]) // 2):
            return False

    if hit.metadata.get("doc_type") and query_spec.get("doc_type"):
        if hit.metadata["doc_type"] != query_spec["doc_type"]:
            return False

    return True


def find_correct_rank(hits: list[SearchHit], query_spec: dict) -> int | None:
    """Return 1-indexed rank of first matching hit, or None if not found."""
    for i, hit in enumerate(hits, 1):
        if chunk_matches_query(hit, query_spec):
            return i
    return None


def run_retrieval_eval(
    retriever: Retriever,
    query_specs: list[dict],
    k: int = 10,
    use_doc_type_filter: bool = True,
) -> list[QueryResult]:
    results = []
    for spec in query_specs:
        filters = {"doc_type": spec["doc_type"]} if use_doc_type_filter and spec.get("doc_type") else None

        t0 = time.perf_counter()
        hits = retriever.search(spec["query"], k=k, filters=filters)
        latency_ms = (time.perf_counter() - t0) * 1000

        rank = find_correct_rank(hits, spec)
        results.append(
            QueryResult(
                query_id=spec["id"],
                query=spec["query"],
                doc_type=spec.get("doc_type", "unknown"),
                hits=hits,
                latency_ms=latency_ms,
                correct_rank=rank,
            )
        )
    return results


def recall_at_k(results: list[QueryResult], k: int) -> float:
    if not results:
        return 0.0
    hit_count = sum(1 for r in results if r.correct_rank is not None and r.correct_rank <= k)
    return hit_count / len(results)


def mrr(results: list[QueryResult]) -> float:
    if not results:
        return 0.0
    rr_sum = sum(1.0 / r.correct_rank for r in results if r.correct_rank is not None)
    return rr_sum / len(results)


def latency_percentile(results: list[QueryResult], pct: float) -> float:
    if not results:
        return 0.0
    sorted_lat = sorted(r.latency_ms for r in results)
    idx = int(len(sorted_lat) * pct)
    idx = min(idx, len(sorted_lat) - 1)
    return sorted_lat[idx]


def metrics_summary(results: list[QueryResult]) -> dict:
    return {
        "n_queries": len(results),
        "recall@1": round(recall_at_k(results, 1), 3),
        "recall@5": round(recall_at_k(results, 5), 3),
        "recall@10": round(recall_at_k(results, 10), 3),
        "mrr": round(mrr(results), 3),
        "latency_p50_ms": round(latency_percentile(results, 0.5), 1),
        "latency_p95_ms": round(latency_percentile(results, 0.95), 1),
    }


def per_doc_type_breakdown(results: list[QueryResult]) -> dict:
    by_type: dict[str, list[QueryResult]] = {}
    for r in results:
        by_type.setdefault(r.doc_type, []).append(r)
    return {dt: metrics_summary(rs) for dt, rs in by_type.items()}


JUDGE_PROMPT = """You are evaluating whether an answer is faithful to the source documents.

Question: {question}
Answer: {answer}
Source excerpts:
{sources}

Rate faithfulness from 0 to 1:
- 1.0: every claim in the answer is directly supported by the sources
- 0.5: the answer is partially supported but adds unsupported claims
- 0.0: the answer contradicts or ignores the sources

Output JSON only: {{"faithfulness": <float>, "reason": "<one sentence>"}}"""


def judge_faithfulness(qa: QAEngine, query_result: QueryResult) -> float | None:
    if not query_result.answer or not query_result.hits:
        return None
    sources = "\n\n".join(f"[{i+1}] {h.text}" for i, h in enumerate(query_result.hits[:5]))
    prompt = JUDGE_PROMPT.format(
        question=query_result.query,
        answer=query_result.answer,
        sources=sources,
    )
    try:
        raw = qa.backend.complete("You are a strict evaluator. Output JSON only.", prompt)
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.MULTILINE).strip()
        data = json.loads(cleaned)
        return float(data.get("faithfulness", 0.0))
    except (json.JSONDecodeError, ValueError, KeyError) as e:
        log.warning("judge parse failed: %s", e)
        return None


def run_rag_eval(
    qa: QAEngine,
    results: list[QueryResult],
    k: int = 5,
    use_judge: bool = False,
) -> list[QueryResult]:
    for r in results:
        filters = {"doc_type": r.doc_type} if r.doc_type != "unknown" else None
        ans = qa.ask(r.query, k=k, filters=filters)
        r.answer = ans.text
        r.citations = [c.chunk_id for c in ans.citations]
        if use_judge:
            r.faithfulness = judge_faithfulness(qa, r)
    return results


def save_results(results: list[QueryResult], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": metrics_summary(results),
        "per_doc_type": per_doc_type_breakdown(results),
        "queries": [
            {
                "id": r.query_id,
                "query": r.query,
                "doc_type": r.doc_type,
                "correct_rank": r.correct_rank,
                "latency_ms": round(r.latency_ms, 1),
                "answer": r.answer,
                "citations": r.citations,
                "faithfulness": r.faithfulness,
                "top_hits": [
                    {
                        "doc_name": h.metadata.get("doc_name"),
                        "page": h.metadata.get("page_num"),
                        "score": round(h.score, 3),
                    }
                    for h in r.hits[:3]
                ],
            }
            for r in results
        ],
    }
    path.write_text(json.dumps(payload, indent=2))
    log.info("saved eval to %s", path)


def load_queries(path: Path) -> list[dict]:
    return json.loads(path.read_text())["queries"]
