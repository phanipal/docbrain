from pathlib import Path

import pytest

from src.classifier import DOC_TYPES, DocClassifier
from src.schema import Document, PageResult


def _make_doc(text: str) -> Document:
    return Document(path=Path("x.pdf"), pages=[PageResult(page_num=1, page_type="text", text=text)])


@pytest.fixture(scope="module")
def clf():
    return DocClassifier()


@pytest.fixture
def labeled_corpus():
    docs = [
        _make_doc("INVOICE Vendor Acme Total Due $500 Bill To: Customer Net 30"),
        _make_doc("INVOICE Vendor Beta Total $1200 Payment Due Tax ID"),
        _make_doc("INVOICE Bill From XYZ Subtotal $99 Items qty unit price"),
        _make_doc("CONTRACT AGREEMENT party hereby agrees clauses signature whereas"),
        _make_doc("LICENSE AGREEMENT licensor licensee terms and conditions hereinafter"),
        _make_doc("MASTER SERVICES AGREEMENT between parties effective date governing law"),
        _make_doc("MEMORANDUM TO: All Staff FROM: Director SUBJECT: Policy DATE:"),
        _make_doc("MEMO Office To From Subject Date Re: Internal communication"),
        _make_doc("ANNUAL REPORT executive summary findings analysis quarterly performance"),
        _make_doc("TECHNICAL REPORT abstract introduction methodology results conclusion"),
    ]
    labels = [
        "invoice",
        "invoice",
        "invoice",
        "contract",
        "contract",
        "contract",
        "memo",
        "memo",
        "report",
        "report",
    ]
    return docs, labels


def test_doc_types_constant():
    assert set(DOC_TYPES) == {"invoice", "contract", "report", "memo"}


def test_zero_shot_returns_valid_label(clf):
    label, conf = clf.predict(_make_doc("INVOICE Vendor Total Due Bill To"))
    assert label in DOC_TYPES
    assert 0.0 <= conf <= 1.0


def test_zero_shot_classifies_invoice(clf):
    label, _ = clf.predict(
        _make_doc("INVOICE Vendor: Acme Corp Bill To: Customer Total Due: $1,500 Net 30 Tax")
    )
    assert label == "invoice"


def test_zero_shot_classifies_contract(clf):
    label, _ = clf.predict(
        _make_doc(
            "LICENSE AGREEMENT This agreement entered into between licensor and licensee "
            "hereby agrees to the following terms and conditions whereas signature"
        )
    )
    assert label == "contract"


def test_predict_batch_shape(clf):
    docs = [_make_doc("invoice total"), _make_doc("contract agreement")]
    results = clf.predict_batch(docs)
    assert len(results) == 2
    for label, conf in results:
        assert label in DOC_TYPES
        assert 0.0 <= conf <= 1.0


def test_fit_switches_to_trained_mode(clf, labeled_corpus):
    docs, labels = labeled_corpus
    assert clf.head is None
    clf.fit(docs, labels)
    assert clf.head is not None
    label, _ = clf.predict(docs[0])
    assert label == labels[0]
    clf.head = None


def test_fit_then_predict_recovers_labels(labeled_corpus):
    fresh = DocClassifier()
    docs, labels = labeled_corpus
    fresh.fit(docs, labels)
    preds = [p for p, _ in fresh.predict_batch(docs)]
    assert sum(p == y for p, y in zip(preds, labels, strict=False)) >= 8


def test_save_load_roundtrip(tmp_path, labeled_corpus):
    docs, labels = labeled_corpus
    clf1 = DocClassifier().fit(docs, labels)
    out = tmp_path / "clf.joblib"
    clf1.save(out)
    assert out.exists()

    clf2 = DocClassifier().load(out)
    assert clf2.head is not None
    assert set(clf2.classes_) == set(labels)

    p1 = clf1.predict(docs[0])[0]
    p2 = clf2.predict(docs[0])[0]
    assert p1 == p2


def test_input_truncation_to_3000_chars(clf):
    long_doc = _make_doc("invoice total due " * 5000)
    label, _ = clf.predict(long_doc)
    assert label in DOC_TYPES
