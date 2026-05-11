import logging
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings

from src.embedder import ChunkBatch, Embedder

# Silence ChromaDB's noisy Posthog telemetry version-mismatch errors
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)

log = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path("./chroma_db")
DEFAULT_COLLECTION = "docbrain"


@dataclass
class SearchHit:
    chunk_id: str
    text: str
    score: float
    metadata: dict


class Retriever:
    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        collection_name: str = DEFAULT_COLLECTION,
        embedder: Embedder | None = None,
    ):
        self.db_path = Path(db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(self.db_path),
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )
        self._embedder = embedder

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder()
        return self._embedder

    def index(self, batch: ChunkBatch) -> int:
        if not batch.chunks:
            return 0
        if batch.embeddings is None:
            batch = self.embedder.embed(batch)

        self.collection.upsert(
            ids=batch.ids,
            embeddings=batch.embeddings.tolist(),
            documents=batch.texts,
            metadatas=batch.metadatas,
        )
        log.info(
            "indexed %d chunks (collection size: %d)",
            len(batch.chunks),
            self.count(),
        )
        return len(batch.chunks)

    def search(
        self,
        query: str,
        k: int = 5,
        filters: dict | None = None,
    ) -> list[SearchHit]:
        if self.count() == 0:
            return []
        vec = self.embedder.encode_query(query)
        where = self._build_where(filters)

        result = self.collection.query(
            query_embeddings=[vec.tolist()],
            n_results=min(k, self.count()),
            where=where,
        )
        return self._to_hits(result)

    def delete_doc(self, doc_path: str) -> int:
        before = self.count()
        self.collection.delete(where={"doc_path": doc_path})
        return before - self.count()

    def count(self) -> int:
        return self.collection.count()

    def reset(self):
        name = self.collection.name
        self.client.delete_collection(name)
        self.collection = self.client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    @staticmethod
    def _build_where(filters: dict | None) -> dict | None:
        if not filters:
            return None
        clauses = [{k: v} for k, v in filters.items()]
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    @staticmethod
    def _to_hits(result: dict) -> list[SearchHit]:
        if not result.get("ids") or not result["ids"][0]:
            return []
        ids = result["ids"][0]
        docs = result["documents"][0]
        metas = result["metadatas"][0]
        dists = result["distances"][0]
        return [
            SearchHit(
                chunk_id=i,
                text=t,
                score=1.0 - d,
                metadata=m or {},
            )
            for i, t, m, d in zip(ids, docs, metas, dists, strict=False)
        ]
