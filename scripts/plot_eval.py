"""Generate the eval metrics chart for the README."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
data = json.loads((ROOT / "data" / "processed" / "eval_results.json").read_text())

doc_types = list(data["per_doc_type"].keys())
metrics = ["recall@1", "recall@5", "mrr"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

x = np.arange(len(doc_types))
width = 0.25
colors = ["#2563eb", "#10b981", "#f59e0b"]

for i, m in enumerate(metrics):
    vals = [data["per_doc_type"][dt][m] for dt in doc_types]
    axes[0].bar(x + i * width, vals, width, label=m, color=colors[i])

axes[0].set_xticks(x + width)
axes[0].set_xticklabels(doc_types)
axes[0].set_ylim(0, 1.05)
axes[0].set_ylabel("Score")
axes[0].set_title("Retrieval quality by document type")
axes[0].legend()
axes[0].grid(axis="y", alpha=0.3)
for i, m in enumerate(metrics):
    for j, dt in enumerate(doc_types):
        v = data["per_doc_type"][dt][m]
        axes[0].text(j + i * width, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)

p50 = [data["per_doc_type"][dt]["latency_p50_ms"] for dt in doc_types]
p95 = [data["per_doc_type"][dt]["latency_p95_ms"] for dt in doc_types]
axes[1].bar(x - 0.2, p50, 0.4, label="p50", color="#2563eb")
axes[1].bar(x + 0.2, p95, 0.4, label="p95", color="#dc2626")
axes[1].set_xticks(x)
axes[1].set_xticklabels(doc_types)
axes[1].set_ylabel("Latency (ms)")
axes[1].set_title("Search latency by document type")
axes[1].legend()
axes[1].grid(axis="y", alpha=0.3)
for j, (a, b) in enumerate(zip(p50, p95)):
    axes[1].text(j - 0.2, a + 0.5, f"{a:.0f}", ha="center", fontsize=8)
    axes[1].text(j + 0.2, b + 0.5, f"{b:.0f}", ha="center", fontsize=8)

summary = data["summary"]
fig.suptitle(
    f"DocBrain — Retrieval Eval (n={summary['n_queries']}) | "
    f"R@5={summary['recall@5']:.2f} | MRR={summary['mrr']:.2f} | p95={summary['latency_p95_ms']:.0f}ms",
    fontsize=14, fontweight="bold",
)
plt.tight_layout()

out = ROOT / "docs" / "screenshots" / "eval-metrics.png"
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"saved {out}")