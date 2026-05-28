import logging
import os
from pathlib import Path

from src.pipeline import Pipeline

log = logging.getLogger(__name__)

UPLOAD_DIR = Path(os.getenv("DOCBRAIN_UPLOAD_DIR", "data/uploads"))
DB_PATH = Path(os.getenv("DOCBRAIN_DB_PATH", "chroma_db"))
CLASSIFIER_PATH = Path(os.getenv("DOCBRAIN_CLASSIFIER_PATH", "models/classifier.joblib"))

_pipeline: Pipeline | None = None


def _get_pipeline() -> Pipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = Pipeline(classifier_path=CLASSIFIER_PATH, db_path=DB_PATH)
    return _pipeline


def process_document(file_path: str) -> dict:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"upload missing: {path}")

    doc = _get_pipeline().process(path)
    return {
        "doc_path": str(doc.path),
        "doc_name": doc.path.name,
        "doc_type": doc.doc_type,
        "page_count": len(doc.pages),
        "entity_count": len(doc.entities),
    }
