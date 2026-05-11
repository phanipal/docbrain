from unittest.mock import patch

import pytest

from src import extractor
from src.extractor import extract, extract_image, extract_pdf
from src.ocr import OCRResult
from src.schema import Document


def test_extract_text_pdf_no_ocr(text_pdf):
    fake_ocr = OCRResult(text="should_not_appear", confidence=0, engine="tesseract")
    with patch.object(extractor, "ocr_page", return_value=fake_ocr) as m:
        doc = extract_pdf(text_pdf)
    m.assert_not_called()

    assert isinstance(doc, Document)
    assert len(doc.pages) == 1
    p = doc.pages[0]
    assert p.page_type == "text"
    assert p.ocr_engine is None
    assert "INVOICE" in p.text
    assert "Acme" in p.text


def test_extract_scanned_pdf_routes_to_ocr(scanned_pdf):
    fake_ocr = OCRResult(text="OCR_OUTPUT", confidence=85.0, engine="tesseract")
    with patch.object(extractor, "ocr_page", return_value=fake_ocr) as m:
        doc = extract_pdf(scanned_pdf)

    assert m.called
    assert doc.pages[0].page_type == "scanned"
    assert doc.pages[0].text == "OCR_OUTPUT"
    assert doc.pages[0].ocr_engine == "tesseract"
    assert doc.pages[0].ocr_confidence == 85.0


def test_extract_mixed_pdf_combines_text_and_ocr(mixed_pdf):
    fake_ocr = OCRResult(text="SIGNATURE_OCR", confidence=80.0, engine="doctr")
    with patch.object(extractor, "ocr_page", return_value=fake_ocr):
        doc = extract_pdf(mixed_pdf)

    assert len(doc.pages) == 2
    assert doc.pages[0].page_type == "text"
    assert "CONTRACT" in doc.pages[0].text
    assert doc.pages[0].ocr_engine is None

    p2 = doc.pages[1]
    assert p2.page_type in {"scanned", "mixed"}
    assert "SIGNATURE_OCR" in p2.text
    assert p2.ocr_engine == "doctr"


def test_extract_image_treats_as_scanned(scanned_image):
    fake_ocr = OCRResult(text="IMG_TEXT", confidence=82.0, engine="tesseract")
    with patch.object(extractor, "ocr_page", return_value=fake_ocr):
        doc = extract_image(scanned_image)

    assert len(doc.pages) == 1
    assert doc.pages[0].page_type == "scanned"
    assert doc.pages[0].text == "IMG_TEXT"


def test_extract_dispatches_by_extension(text_pdf, scanned_image):
    with patch.object(extractor, "ocr_page", return_value=OCRResult("", 0, "tesseract")):
        d_pdf = extract(text_pdf)
        d_img = extract(scanned_image)
    assert isinstance(d_pdf, Document)
    assert isinstance(d_img, Document)


def test_extract_rejects_unknown_extension(tmp_path):
    f = tmp_path / "unknown.xyz"
    f.write_text("data")
    with pytest.raises(ValueError, match="unsupported"):
        extract(f)


def test_extract_full_text_aggregates(mixed_pdf):
    with patch.object(extractor, "ocr_page", return_value=OCRResult("OCR", 80, "tesseract")):
        doc = extract_pdf(mixed_pdf)
    assert "CONTRACT" in doc.full_text
    assert "OCR" in doc.full_text
