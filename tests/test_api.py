import io
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src import api as api_module
from src.auth import current_user
from src.qa import Answer, Citation
from src.retriever import SearchHit
from src.users import User


def _fake_user() -> User:
    return User(username="testuser", password_hash="x", created_at="2026-01-01", is_active=True)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api_module, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(api_module, "_pipeline", None)
    monkeypatch.setattr(api_module, "_qa", None)
    monkeypatch.setattr(api_module, "_queue", None)

    fake_pipeline = MagicMock()
    fake_pipeline.retriever.count.return_value = 42
    fake_pipeline.retriever.search.return_value = [
        SearchHit(
            chunk_id="d:p1:c0",
            text="found text",
            score=0.9,
            metadata={"doc_name": "a.pdf", "page_num": 1},
        )
    ]
    fake_qa = MagicMock()
    fake_qa.ask.return_value = Answer(
        question="q",
        text="answer body",
        citations=[Citation(chunk_id="d:p1:c0", text="cited", metadata={"doc_name": "a.pdf", "page_num": 1})],
        backend="fake",
    )
    fake_queue = MagicMock()
    fake_queue.__len__ = lambda self: 3
    fake_queue.connection = MagicMock()
    job = MagicMock()
    job.id = "test-job-id"
    fake_queue.enqueue.return_value = job

    monkeypatch.setattr(api_module, "get_pipeline", lambda: fake_pipeline)
    monkeypatch.setattr(api_module, "get_qa", lambda: fake_qa)
    monkeypatch.setattr(api_module, "get_queue", lambda: fake_queue)

    api_module.app.dependency_overrides[current_user] = _fake_user

    yield TestClient(api_module.app), {"queue": fake_queue, "pipeline": fake_pipeline, "qa": fake_qa}

    api_module.app.dependency_overrides.clear()


class TestHealth:
    def test_health_ok(self, client):
        c, _ = client
        r = c.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"
        assert r.json()["indexed_chunks"] == 42


class TestUpload:
    def test_upload_pdf_returns_job(self, client):
        c, mocks = client
        files = {"file": ("test.pdf", io.BytesIO(b"%PDF-1.4 dummy"), "application/pdf")}
        r = c.post("/upload", files=files)
        assert r.status_code == 200
        body = r.json()
        assert body["job_id"] == "test-job-id"
        assert body["file_name"] == "test.pdf"
        assert body["status"] == "queued"
        mocks["queue"].enqueue.assert_called_once()

    def test_upload_rejects_unknown_extension(self, client):
        c, _ = client
        files = {"file": ("evil.exe", io.BytesIO(b"MZ"), "application/octet-stream")}
        r = c.post("/upload", files=files)
        assert r.status_code == 400
        assert "unsupported" in r.json()["detail"]

    def test_upload_accepts_image(self, client):
        c, _ = client
        files = {"file": ("scan.png", io.BytesIO(b"\x89PNG"), "image/png")}
        r = c.post("/upload", files=files)
        assert r.status_code == 200

    def test_upload_saves_with_uuid_name(self, client, tmp_path):
        c, _ = client
        files = {"file": ("real.pdf", io.BytesIO(b"%PDF-1.4 dummy"), "application/pdf")}
        c.post("/upload", files=files)
        saved = list((tmp_path / "uploads").glob("*.pdf"))
        assert len(saved) == 1
        assert saved[0].name != "real.pdf"


class TestSearch:
    def test_search_returns_hits(self, client):
        c, _ = client
        r = c.post("/search", json={"query": "termination", "k": 5})
        assert r.status_code == 200
        hits = r.json()
        assert len(hits) == 1
        assert hits[0]["chunk_id"] == "d:p1:c0"
        assert hits[0]["score"] == 0.9

    def test_search_passes_filters(self, client):
        c, mocks = client
        c.post("/search", json={"query": "q", "k": 3, "filters": {"doc_type": "contract"}})
        call_kwargs = mocks["pipeline"].retriever.search.call_args.kwargs
        assert call_kwargs["filters"] == {"doc_type": "contract"}
        assert call_kwargs["k"] == 3


class TestAsk:
    def test_ask_returns_answer_with_citations(self, client):
        c, _ = client
        r = c.post("/ask", json={"question": "what is the total"})
        assert r.status_code == 200
        body = r.json()
        assert body["answer"] == "answer body"
        assert body["backend"] == "fake"
        assert len(body["citations"]) == 1
        assert body["citations"][0]["chunk_id"] == "d:p1:c0"

    def test_ask_passes_filters(self, client):
        c, mocks = client
        c.post("/ask", json={"question": "q", "filters": {"doc_type": "invoice"}})
        call_kwargs = mocks["qa"].ask.call_args.kwargs
        assert call_kwargs["filters"] == {"doc_type": "invoice"}


class TestJobStatus:
    def test_job_finished(self, client):
        c, _ = client
        fake_job = MagicMock()
        fake_job.get_status.return_value = "finished"
        fake_job.is_finished = True
        fake_job.is_failed = False
        fake_job.result = {"doc_name": "test.pdf", "doc_type": "invoice"}

        with patch("src.api.Job") as mock_job_cls:
            mock_job_cls.fetch.return_value = fake_job
            r = c.get("/jobs/test-id")

        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "finished"
        assert body["result"]["doc_name"] == "test.pdf"

    def test_job_not_found(self, client):
        from rq.exceptions import NoSuchJobError

        c, _ = client
        with patch("src.api.Job") as mock_job_cls:
            mock_job_cls.fetch.side_effect = NoSuchJobError("nope")
            r = c.get("/jobs/missing")
        assert r.status_code == 404

    def test_job_failed_includes_error(self, client):
        c, _ = client
        fake_job = MagicMock()
        fake_job.get_status.return_value = "failed"
        fake_job.is_finished = False
        fake_job.is_failed = True
        fake_job.exc_info = "OCR exploded"

        with patch("src.api.Job") as mock_job_cls:
            mock_job_cls.fetch.return_value = fake_job
            r = c.get("/jobs/x")

        assert r.json()["error"] == "OCR exploded"


class TestStats:
    def test_stats_returns_counts(self, client):
        c, _ = client
        r = c.get("/stats")
        body = r.json()
        assert body["indexed_chunks"] == 42
        assert body["queued_jobs"] == 3
        assert body["user"] == "testuser"
