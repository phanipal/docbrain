from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.embedder import Chunk, ChunkBatch, Embedder
from src.retriever import Retriever, SearchHit


@pytest.fixture
def fake_embedder():
    e = MagicMock(spec=Embedder)
    e.encode_query = MagicMock(
        side_effect=lambda q: np.random.RandomState(hash(q) & 0xFFFF).rand(384).astype(np.float32)
    )
    e.embed = MagicMock(side_effect=lambda b: _fill_embeddings(b))
    return e


def _fill_embeddings(batch: ChunkBatch) -> ChunkBatch:
    for c in batch.chunks:
        if c.embedding is None:
            c.embedding = np.random.RandomState(hash(c.chunk_id) & 0xFFFF).rand(384).astype(np.float32)
    return batch


def _batch(n: int, doc_type="contract") -> ChunkBatch:
    chunks = [
        Chunk(
            chunk_id=f"doc:p1:c{i}",
            text=f"chunk {i} text content here",
            metadata={"doc_path": "/tmp/doc.pdf", "doc_type": doc_type, "page_num": 1, "chunk_idx": i},
            embedding=np.random.RandomState(i).rand(384).astype(np.float32),
        )
        for i in range(n)
    ]
    return ChunkBatch(chunks=chunks)


@pytest.fixture
def retriever(tmp_path, fake_embedder):
    r = Retriever(db_path=tmp_path / "chroma", collection_name="test", embedder=fake_embedder)
    yield r


class TestIndex:
    def test_index_empty_batch_returns_zero(self, retriever):
        assert retriever.index(ChunkBatch()) == 0

    def test_index_persists_chunks(self, retriever):
        batch = _batch(3)
        n = retriever.index(batch)
        assert n == 3
        assert retriever.count() == 3

    def test_index_embeds_if_missing(self, retriever, fake_embedder):
        batch = _batch(2)
        for c in batch.chunks:
            c.embedding = None
        retriever.index(batch)
        fake_embedder.embed.assert_called_once()

    def test_index_skips_embed_if_present(self, retriever, fake_embedder):
        batch = _batch(2)
        retriever.index(batch)
        fake_embedder.embed.assert_not_called()

    def test_index_upsert_idempotent(self, retriever):
        batch = _batch(3)
        retriever.index(batch)
        retriever.index(batch)
        assert retriever.count() == 3


class TestSearch:
    def test_search_empty_collection(self, retriever):
        hits = retriever.search("anything")
        assert hits == []

    def test_search_returns_hits(self, retriever):
        retriever.index(_batch(5))
        hits = retriever.search("query text", k=3)
        assert len(hits) == 3
        for h in hits:
            assert isinstance(h, SearchHit)
            assert h.text
            assert isinstance(h.score, float)

    def test_search_respects_k(self, retriever):
        retriever.index(_batch(10))
        assert len(retriever.search("q", k=5)) == 5
        assert len(retriever.search("q", k=2)) == 2

    def test_search_k_clamped_to_collection_size(self, retriever):
        retriever.index(_batch(3))
        assert len(retriever.search("q", k=100)) == 3

    def test_search_filter_by_doc_type(self, retriever):
        retriever.index(_batch(3, doc_type="invoice"))
        retriever.index(_batch(3, doc_type="contract"))
        contract_hits = retriever.search("q", k=10, filters={"doc_type": "contract"})
        assert all(h.metadata["doc_type"] == "contract" for h in contract_hits)

    def test_search_filter_multiple_clauses(self, retriever):
        b1 = _batch(2, doc_type="invoice")
        b2 = _batch(2, doc_type="contract")
        retriever.index(b1)
        retriever.index(b2)
        hits = retriever.search("q", k=10, filters={"doc_type": "invoice", "page_num": 1})
        assert all(h.metadata["doc_type"] == "invoice" for h in hits)

    def test_search_score_decreases_with_distance(self, retriever):
        retriever.index(_batch(5))
        hits = retriever.search("query", k=5)
        scores = [h.score for h in hits]
        assert scores == sorted(scores, reverse=True)


class TestManagement:
    def test_count_starts_zero(self, retriever):
        assert retriever.count() == 0

    def test_delete_doc_removes_chunks(self, retriever):
        b = _batch(3)
        retriever.index(b)
        removed = retriever.delete_doc("/tmp/doc.pdf")
        assert removed == 3
        assert retriever.count() == 0

    def test_delete_doc_path_no_match(self, retriever):
        retriever.index(_batch(3))
        removed = retriever.delete_doc("/tmp/other.pdf")
        assert removed == 0
        assert retriever.count() == 3

    def test_reset_clears_collection(self, retriever):
        retriever.index(_batch(5))
        retriever.reset()
        assert retriever.count() == 0


class TestWhereBuilder:
    def test_no_filters_returns_none(self):
        assert Retriever._build_where(None) is None
        assert Retriever._build_where({}) is None

    def test_single_filter_no_and(self):
        assert Retriever._build_where({"doc_type": "invoice"}) == {"doc_type": "invoice"}

    def test_multiple_filters_use_and(self):
        result = Retriever._build_where({"doc_type": "invoice", "page_num": 1})
        assert "$and" in result
        assert len(result["$and"]) == 2


class TestPersistence:
    def test_reopens_existing_collection(self, tmp_path, fake_embedder):
        path = tmp_path / "chroma"
        r1 = Retriever(db_path=path, collection_name="persist_test", embedder=fake_embedder)
        r1.index(_batch(3))

        r2 = Retriever(db_path=path, collection_name="persist_test", embedder=fake_embedder)
        assert r2.count() == 3
