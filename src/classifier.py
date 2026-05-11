import logging
from pathlib import Path

import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from src.schema import Document

log = logging.getLogger(__name__)

EMBED_MODEL = "all-MiniLM-L6-v2"
DOC_TYPES = ["invoice", "contract", "report", "memo"]
TYPE_PROMPTS = {
    "invoice": "an invoice or bill with vendor name, line items, amounts, and a total due",
    "contract": "a legal agreement or contract between parties with clauses, terms, and signatures",
    "report": "a report, study, or technical analysis with findings, sections, and conclusions",
    "memo": "an internal memorandum or office memo with to, from, subject, and date headers",
}
INPUT_CHARS = 3000
ZS_TEMPERATURE = 10.0


class DocClassifier:
    def __init__(self, model_name: str = EMBED_MODEL):
        self.encoder = SentenceTransformer(model_name)
        self._label_emb = self._encode_labels()
        self.head: LogisticRegression | None = None
        self.classes_: list[str] = list(DOC_TYPES)

    def _encode_labels(self) -> np.ndarray:
        return self.encoder.encode(
            [TYPE_PROMPTS[t] for t in DOC_TYPES],
            normalize_embeddings=True,
        )

    @staticmethod
    def _doc_text(doc: Document) -> str:
        return doc.full_text[:INPUT_CHARS]

    def _embed(self, docs: list[Document]) -> np.ndarray:
        return self.encoder.encode(
            [self._doc_text(d) for d in docs],
            normalize_embeddings=True,
        )

    @staticmethod
    def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
        e = np.exp(x - x.max(axis=axis, keepdims=True))
        return e / e.sum(axis=axis, keepdims=True)

    def predict(self, doc: Document) -> tuple[str, float]:
        return self.predict_batch([doc])[0]

    def predict_batch(self, docs: list[Document]) -> list[tuple[str, float]]:
        embs = self._embed(docs)
        if self.head is not None:
            probs = self.head.predict_proba(embs)
            idxs = probs.argmax(axis=1)
            return [(self.classes_[i], float(probs[k, i])) for k, i in enumerate(idxs)]

        sims = embs @ self._label_emb.T
        probs = self._softmax(sims * ZS_TEMPERATURE, axis=1)
        idxs = probs.argmax(axis=1)
        return [(DOC_TYPES[i], float(probs[k, i])) for k, i in enumerate(idxs)]

    def fit(self, docs: list[Document], labels: list[str]):
        X = self._embed(docs)
        head = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
        head.fit(X, labels)
        self.head = head
        self.classes_ = list(head.classes_)
        log.info("trained on %d docs across %d classes", len(docs), len(self.classes_))
        return self

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"head": self.head, "classes": self.classes_}, path)

    def load(self, path: str | Path):
        data = joblib.load(path)
        self.head = data["head"]
        self.classes_ = data["classes"]
        return self
