"""Verbose pipeline diagnostic — actually shows what's being walked."""
import logging
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

print(f"ROOT: {ROOT}")
print(f"sample_docs path: {ROOT / 'data' / 'sample_docs'}")
print(f"sample_docs exists: {(ROOT / 'data' / 'sample_docs').exists()}")
print(f"sample_docs is_dir: {(ROOT / 'data' / 'sample_docs').is_dir()}")

print("\n=== rglob walk ===")
all_paths = list((ROOT / "data" / "sample_docs").rglob("*"))
print(f"rglob found {len(all_paths)} entries total")
for p in all_paths[:50]:
    print(f"  {p.is_file()} suffix={p.suffix!r:<10} {p.name}")

print("\n=== filtered by extension ===")
exts = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
matched = [p for p in all_paths if p.is_file() and p.suffix.lower() in exts]
print(f"matched {len(matched)} files")
for p in matched[:5]:
    print(f"  {p.relative_to(ROOT)}")

if not matched:
    print("\nNO FILES MATCHED. Pipeline can't run.")
    sys.exit(1)

print("\n=== building pipeline ===")
from src.pipeline import Pipeline

try:
    pipeline = Pipeline(
        classifier_path=ROOT / "models" / "classifier.joblib",
        db_path=ROOT / "chroma_db_diag",
        collection="diag",
    )
    pipeline.retriever.reset()
    print("pipeline OK")
except Exception:
    traceback.print_exc()
    sys.exit(1)

print(f"\n=== processing {len(matched)} files ===")
for path in matched:
    print(f"\n→ {path.relative_to(ROOT)}")
    try:
        doc = pipeline.process(path)
        print(f"  OK type={doc.doc_type} pages={len(doc.pages)} chunks={pipeline.retriever.count()}")
    except Exception as e:
        print(f"  FAIL: {type(e).__name__}: {e}")
        traceback.print_exc()
        print(f"\n>>> Crash on {path.name}. Stopping.")
        sys.exit(1)

print(f"\n done. total chunks={pipeline.retriever.count()}")