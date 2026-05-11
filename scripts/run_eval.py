"""Run the full eval as a script. Outputs metrics + saves results JSON."""
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

from src.eval import (
    load_queries,
    metrics_summary,
    per_doc_type_breakdown,
    run_rag_eval,
    run_retrieval_eval,
    save_results,
)
from src.pipeline import Pipeline
from src.qa import QAEngine

USE_LLM_JUDGE = True

print("=" * 60)
print("Step 1: build pipeline + index")
print("=" * 60)

pipeline = Pipeline(
    classifier_path=ROOT / "models" / "classifier.joblib",
    db_path=ROOT / "chroma_db_eval",
    collection="eval",
)
pipeline.retriever.reset()

for path in sorted((ROOT / "data" / "sample_docs").rglob("*")):
    if not path.is_file() or path.suffix.lower() not in {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
        continue
    try:
        pipeline.process(path)
    except Exception as e:
        print(f"  skip {path.name}: {e}")

print(f"\nindexed {pipeline.retriever.count()} chunks")

print()
print("=" * 60)
print("Step 2: retrieval eval")
print("=" * 60)

queries = load_queries(ROOT / "data" / "eval" / "queries.json")
results = run_retrieval_eval(pipeline.retriever, queries, k=10)

summary = metrics_summary(results)
print("\nOverall metrics:")
for k, v in summary.items():
    print(f"  {k:<15} {v}")

print("\nPer-doc-type breakdown:")
breakdown = per_doc_type_breakdown(results)
for dt, m in breakdown.items():
    print(f"  {dt}: R@1={m['recall@1']:.3f}  R@5={m['recall@5']:.3f}  MRR={m['mrr']:.3f}  p50={m['latency_p50_ms']}ms")

print()
print("=" * 60)
print(f"Step 3: RAG eval (judge={'ON' if USE_LLM_JUDGE else 'OFF'})")
print("=" * 60)

qa = QAEngine(retriever=pipeline.retriever, top_k=5)
print(f"backend: {qa.backend.name}")
results = run_rag_eval(qa, results, k=5, use_judge=USE_LLM_JUDGE)

answered = [r for r in results if r.answer]
print(f"\n{len(answered)}/{len(results)} queries got answers")
print(f"avg citations per answer: {sum(len(r.citations) for r in answered) / max(len(answered), 1):.1f}")

if USE_LLM_JUDGE:
    judged = [r.faithfulness for r in results if r.faithfulness is not None]
    if judged:
        mean_f = sum(judged) / len(judged)
        print(f"\nMean faithfulness: {mean_f:.3f}  (n={len(judged)})")
        print(f"Faithfulness distribution:")
        for r in results:
            if r.faithfulness is not None:
                bar = "█" * int(r.faithfulness * 20)
                print(f"  [{r.query_id}] {r.faithfulness:.2f} {bar}")
    else:
        print("\nWARNING: judge produced no scores")

print()
print("=" * 60)
print("Step 4: save")
print("=" * 60)

save_results(results, ROOT / "data" / "processed" / "eval_results.json")
print(f"saved to data/processed/eval_results.json")