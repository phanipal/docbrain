from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.embedder import Chunk, ChunkBatch, Embedder
from src.schema import Document, Entity, PageResult


def _doc(text_per_page: list[str], doc_type=None, entities=None) -> Document:
    pages = [PageResult(page_num=i + 1, page_type="text", text=t) for i, t in enumerate(text_per_page)]
    return Document(
        path=Path("test_doc.pdf"),
        pages=pages,
        doc_type=doc_type,
        entities=entities or [],
    )


@pytest.fixture
def fake_encoder():
    enc = MagicMock()
    enc.encode = MagicMock(
        side_effect=lambda texts, **kw: np.random.RandomState(42).rand(len(texts), 384).astype(np.float32)
    )
    return enc


@pytest.fixture
def embedder(fake_encoder):
    with patch("src.embedder.SentenceTransformer", return_value=fake_encoder):
        yield Embedder()


class TestChunking:
    def test_chunks_short_doc_into_one(self, embedder):
        doc = _doc(["This is a short document."])
        batch = embedder.chunk(doc)
        assert len(batch.chunks) == 1
        assert batch.chunks[0].text == "This is a short document."

    def test_chunks_long_doc_splits(self, embedder):
        long_text = "Section one content. " * 200
        doc = _doc([long_text])
        batch = embedder.chunk(doc)
        assert len(batch.chunks) > 1

    def test_chunks_skip_empty_pages(self, embedder):
        doc = _doc(["", "real text here", ""])
        batch = embedder.chunk(doc)
        assert all("real text" in c.text for c in batch.chunks)

    def test_chunk_ids_unique(self, embedder):
        long_text = "paragraph content. " * 200
        doc = _doc([long_text, long_text])
        batch = embedder.chunk(doc)
        ids = [c.chunk_id for c in batch.chunks]
        assert len(ids) == len(set(ids))

    def test_chunk_id_format(self, embedder):
        doc = _doc(["hello world"])
        batch = embedder.chunk(doc)
        assert batch.chunks[0].chunk_id == "test_doc:p1:c0"

    def test_chunks_respect_size_with_overlap(self, fake_encoder):
        with patch("src.embedder.SentenceTransformer", return_value=fake_encoder):
            small = Embedder(chunk_size=200, chunk_overlap=50)
        doc = _doc(["a" * 1000])
        batch = small.chunk(doc)
        for c in batch.chunks:
            assert len(c.text) <= 250


class TestMetadata:
    def test_metadata_basic_fields(self, embedder):
        doc = _doc(["page one text"], doc_type="invoice")
        batch = embedder.chunk(doc)
        m = batch.chunks[0].metadata
        assert m["doc_name"] == "test_doc.pdf"
        assert m["doc_type"] == "invoice"
        assert m["page_num"] == 1
        assert m["chunk_idx"] == 0

    def test_metadata_unknown_doc_type(self, embedder):
        doc = _doc(["text"])
        batch = embedder.chunk(doc)
        assert batch.chunks[0].metadata["doc_type"] == "unknown"

    def test_metadata_entity_flags(self, embedder):
        ents = [
            Entity("AMOUNT", "$100", 1, (0, 4)),
            Entity("DATE", "2024", 1, (10, 14)),
            Entity("AMOUNT", "$200", 2, (0, 4)),
        ]
        doc = _doc(["page one", "page two"], entities=ents)
        batch = embedder.chunk(doc)
        p1 = next(c for c in batch.chunks if c.metadata["page_num"] == 1)
        p2 = next(c for c in batch.chunks if c.metadata["page_num"] == 2)
        assert p1.metadata["has_amounts"] and p1.metadata["has_dates"]
        assert p2.metadata["has_amounts"] and not p2.metadata["has_dates"]

    def test_metadata_parties_joined(self, embedder):
        ents = [
            Entity("PARTY", "Acme Corp", 1, (0, 9)),
            Entity("PARTY", "Beta LLC", 1, (20, 28)),
        ]
        doc = _doc(["agreement text"], entities=ents)
        batch = embedder.chunk(doc)
        assert "Acme Corp" in batch.chunks[0].metadata["parties"]
        assert "Beta LLC" in batch.chunks[0].metadata["parties"]

    def test_metadata_vendor_picked(self, embedder):
        ents = [Entity("VENDOR", "Acme Corp", 1, (0, 9))]
        doc = _doc(["invoice text"], entities=ents)
        batch = embedder.chunk(doc)
        assert batch.chunks[0].metadata["vendor"] == "Acme Corp"

    def test_metadata_no_parties_key_when_absent(self, embedder):
        doc = _doc(["text"])
        batch = embedder.chunk(doc)
        assert "parties" not in batch.chunks[0].metadata
        assert "vendor" not in batch.chunks[0].metadata


class TestEmbedding:
    def test_embed_populates_vectors(self, embedder):
        doc = _doc(["chunk one text", "chunk two text"])
        batch = embedder.chunk(doc)
        embedder.embed(batch)
        for c in batch.chunks:
            assert c.embedding is not None
            assert c.embedding.shape == (384,)

    def test_embed_empty_batch(self, embedder):
        batch = ChunkBatch()
        result = embedder.embed(batch)
        assert result.chunks == []

    def test_process_does_chunk_and_embed(self, embedder):
        doc = _doc(["full pipeline text"])
        batch = embedder.process(doc)
        assert len(batch.chunks) > 0
        assert batch.chunks[0].embedding is not None

    def test_encode_query_returns_vector(self, embedder):
        v = embedder.encode_query("what is the total amount due")
        assert v.shape == (384,)


class TestChunkBatch:
    def test_texts_property(self):
        b = ChunkBatch(
            chunks=[
                Chunk("id1", "first", {}),
                Chunk("id2", "second", {}),
            ]
        )
        assert b.texts == ["first", "second"]

    def test_ids_property(self):
        b = ChunkBatch(chunks=[Chunk("a", "x", {}), Chunk("b", "y", {})])
        assert b.ids == ["a", "b"]

    def test_metadatas_property(self):
        m1, m2 = {"x": 1}, {"x": 2}
        b = ChunkBatch(chunks=[Chunk("a", "x", m1), Chunk("b", "y", m2)])
        assert b.metadatas == [m1, m2]

    def test_embeddings_none_when_unembedded(self):
        b = ChunkBatch(chunks=[Chunk("a", "x", {})])
        assert b.embeddings is None

    def test_embeddings_stacked(self):
        b = ChunkBatch(
            chunks=[
                Chunk("a", "x", {}, embedding=np.array([1.0, 2.0])),
                Chunk("b", "y", {}, embedding=np.array([3.0, 4.0])),
            ]
        )
        assert b.embeddings.shape == (2, 2)
        assert b.embeddings[1, 1] == 4.0
