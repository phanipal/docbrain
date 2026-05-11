import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch as _torch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from src.schema import Document

log = logging.getLogger(__name__)

EMBED_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]
EMBED_DEVICE = "cuda" if _torch.cuda.is_available() else "cpu"


@dataclass
class Chunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    embedding: np.ndarray | None = None


@dataclass
class ChunkBatch:
    chunks: list[Chunk] = field(default_factory=list)

    @property
    def texts(self) -> list[str]:
        return [c.text for c in self.chunks]

    @property
    def ids(self) -> list[str]:
        return [c.chunk_id for c in self.chunks]

    @property
    def metadatas(self) -> list[dict]:
        return [c.metadata for c in self.chunks]

    @property
    def embeddings(self) -> np.ndarray | None:
        if not self.chunks or self.chunks[0].embedding is None:
            return None
        return np.vstack([c.embedding for c in self.chunks])


class Embedder:
    def __init__(
        self,
        model_name: str = EMBED_MODEL,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        device: str = EMBED_DEVICE,
    ):
        self.device = device
        self.encoder = SentenceTransformer(model_name, device=device)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=SEPARATORS,
            length_function=len,
        )
        log.info("embedder ready on %s", device)

    def chunk(self, doc: Document) -> ChunkBatch:
        batch = ChunkBatch()
        doc_id = doc.path.stem

        for page in doc.pages:
            if not page.text.strip():
                continue
            for i, text in enumerate(self.splitter.split_text(page.text)):
                meta = self._build_metadata(doc, page.page_num, i)
                batch.chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}:p{page.page_num}:c{i}",
                        text=text,
                        metadata=meta,
                    )
                )
        return batch

    def embed(self, batch: ChunkBatch) -> ChunkBatch:
        if not batch.chunks:
            return batch
        vecs = self.encoder.encode(
            batch.texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=64 if self.device == "cuda" else 32,
            convert_to_numpy=True,
        )
        for chunk, vec in zip(batch.chunks, vecs, strict=False):
            chunk.embedding = vec
        return batch

    def process(self, doc: Document) -> ChunkBatch:
        return self.embed(self.chunk(doc))

    def encode_query(self, text: str) -> np.ndarray:
        return self.encoder.encode(
            [text],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0]

    @staticmethod
    def _build_metadata(doc: Document, page_num: int, chunk_idx: int) -> dict:
        page_entities = [e for e in doc.entities if e.page_num == page_num]
        labels = {e.label for e in page_entities}

        meta = {
            "doc_path": str(doc.path),
            "doc_name": doc.path.name,
            "doc_type": doc.doc_type or "unknown",
            "page_num": page_num,
            "chunk_idx": chunk_idx,
            "has_amounts": "AMOUNT" in labels,
            "has_dates": "DATE" in labels,
            "has_clauses": "CLAUSE" in labels,
        }

        parties = [e.text for e in page_entities if e.label == "PARTY"][:5]
        if parties:
            meta["parties"] = " | ".join(parties)

        vendors = [e.text for e in page_entities if e.label == "VENDOR"][:1]
        if vendors:
            meta["vendor"] = vendors[0]

        return meta
