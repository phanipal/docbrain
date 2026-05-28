import logging
from pathlib import Path

from src.classifier import DocClassifier
from src.embedder import Embedder
from src.extractor import extract
from src.ner import extract_entities
from src.retriever import Retriever
from src.schema import Document

log = logging.getLogger(__name__)


class Pipeline:
    def __init__(
        self,
        classifier_path: Path | None = None,
        db_path: Path = Path("chroma_db"),
        collection: str = "docbrain",
    ):
        self.classifier = DocClassifier()
        if classifier_path and Path(classifier_path).exists():
            self.classifier.load(classifier_path)
        self.embedder = Embedder()
        self.retriever = Retriever(db_path=db_path, collection_name=collection, embedder=self.embedder)

    def process(self, path: Path) -> Document:
        doc = extract(path)
        doc_type, _ = self.classifier.predict(doc)
        doc.doc_type = doc_type
        extract_entities(doc, doc_type=doc_type)
        self.retriever.index(self.embedder.process(doc))
        log.info(
            "processed %s (type=%s, %d chunks indexed)",
            path.name,
            doc_type,
            sum(len(p.text) // 1000 + 1 for p in doc.pages),
        )
        return doc
