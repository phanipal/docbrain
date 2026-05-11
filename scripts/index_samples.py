@'
"""Index sample docs into the default chroma_db/ that the dashboard uses."""
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

from src.pipeline import Pipeline

pipeline = Pipeline(
    classifier_path=ROOT / "models" / "classifier.joblib",
    db_path=ROOT / "chroma_db",
    collection="docbrain",
)
pipeline.retriever.reset()

n = 0
for path in sorted((ROOT / "data" / "sample_docs").rglob("*")):
    if not path.is_file() or path.suffix.lower() not in {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
        continue
    try:
        pipeline.process(path)
        n += 1
        print(f"  [{n}] {path.name}")
    except Exception as e:
        print(f"  SKIP {path.name}: {e}")

print(f"\ntotal chunks indexed: {pipeline.retriever.count()}")
'@ | Out-File -FilePath scripts/index_samples.py -Encoding UTF8