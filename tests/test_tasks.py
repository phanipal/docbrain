from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src import tasks
from src.schema import Document, PageResult


@pytest.fixture(autouse=True)
def reset_pipeline_singleton():
    tasks._pipeline = None
    yield
    tasks._pipeline = None


def test_process_document_raises_on_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        tasks.process_document(str(tmp_path / "no_such.pdf"))


def test_process_document_returns_metadata(tmp_path):
    f = tmp_path / "test.pdf"
    f.write_bytes(b"%PDF-1.4 dummy")

    fake_doc = Document(
        path=f,
        pages=[PageResult(page_num=1, page_type="text", text="content")],
        doc_type="invoice",
    )

    fake_pipeline = MagicMock()
    fake_pipeline.process.return_value = fake_doc

    with patch.object(tasks, "_get_pipeline", return_value=fake_pipeline):
        result = tasks.process_document(str(f))

    assert result["doc_name"] == "test.pdf"
    assert result["doc_type"] == "invoice"
    assert result["page_count"] == 1
    assert "entity_count" in result


def test_get_pipeline_caches_singleton():
    with patch("src.tasks.Pipeline") as mock_cls:
        mock_cls.return_value = MagicMock()
        p1 = tasks._get_pipeline()
        p2 = tasks._get_pipeline()
    assert p1 is p2
    mock_cls.assert_called_once()
