from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.schema import Document, Entity, PageResult


@pytest.fixture
def fake_doc():
    return Document(
        path=Path("test.pdf"),
        pages=[PageResult(page_num=1, page_type="text", text="invoice text")],
    )


@pytest.fixture
def patched_pipeline(fake_doc):
    with (
        patch("src.pipeline.DocClassifier") as mock_clf_cls,
        patch("src.pipeline.Embedder") as mock_emb_cls,
        patch("src.pipeline.Retriever") as mock_ret_cls,
        patch("src.pipeline.extract") as mock_extract,
        patch("src.pipeline.extract_entities") as mock_ner,
    ):

        clf = MagicMock()
        clf.predict.return_value = ("invoice", 0.95)
        mock_clf_cls.return_value = clf

        emb = MagicMock()
        emb.process.return_value = MagicMock()
        mock_emb_cls.return_value = emb

        ret = MagicMock()
        ret.index.return_value = 5
        mock_ret_cls.return_value = ret

        mock_extract.return_value = fake_doc
        mock_ner.side_effect = lambda d, doc_type=None: d

        from src.pipeline import Pipeline

        yield Pipeline(), {
            "clf": clf,
            "emb": emb,
            "ret": ret,
            "extract": mock_extract,
            "ner": mock_ner,
        }


def test_pipeline_runs_full_chain(patched_pipeline):
    pipeline, mocks = patched_pipeline
    doc = pipeline.process(Path("test.pdf"))

    mocks["extract"].assert_called_once()
    mocks["clf"].predict.assert_called_once()
    mocks["ner"].assert_called_once()
    mocks["emb"].process.assert_called_once()
    mocks["ret"].index.assert_called_once()
    assert doc.doc_type == "invoice"


def test_pipeline_passes_doc_type_to_ner(patched_pipeline):
    pipeline, mocks = patched_pipeline
    pipeline.process(Path("test.pdf"))
    call = mocks["ner"].call_args
    assert call.kwargs["doc_type"] == "invoice"


def test_pipeline_loads_classifier_when_path_exists(tmp_path):
    saved = tmp_path / "clf.joblib"
    saved.write_bytes(b"placeholder")
    with (
        patch("src.pipeline.DocClassifier") as mock_clf_cls,
        patch("src.pipeline.Embedder"),
        patch("src.pipeline.Retriever"),
    ):
        clf = MagicMock()
        mock_clf_cls.return_value = clf
        from src.pipeline import Pipeline

        Pipeline(classifier_path=saved)
        clf.load.assert_called_once()


def test_pipeline_skips_load_when_no_classifier(tmp_path):
    with (
        patch("src.pipeline.DocClassifier") as mock_clf_cls,
        patch("src.pipeline.Embedder"),
        patch("src.pipeline.Retriever"),
    ):
        clf = MagicMock()
        mock_clf_cls.return_value = clf
        from src.pipeline import Pipeline

        Pipeline(classifier_path=tmp_path / "missing.joblib")
        clf.load.assert_not_called()
