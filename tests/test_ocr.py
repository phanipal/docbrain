from unittest.mock import patch

import numpy as np
import pytest

from src import ocr
from src.ocr import OCRResult, assess_quality, ocr_page


def test_assess_quality_clean(sample_text_array):
    assert assess_quality(sample_text_array) == "clean"


def test_assess_quality_degraded_small():
    small = np.full((300, 300, 3), 255, dtype=np.uint8)
    assert assess_quality(small) == "degraded"


def test_assess_quality_degraded_blurry(sample_blurry_array):
    assert assess_quality(sample_blurry_array) == "degraded"


def test_assess_quality_handles_grayscale():
    gray = np.full((1500, 1500), 200, dtype=np.uint8)
    assert assess_quality(gray) in {"clean", "degraded"}


@pytest.mark.skipif(
    not pytest.importorskip("pytesseract", reason="tesseract not available"),
    reason="needs tesseract binary",
)
def test_tesseract_runs_on_clean_image(sample_text_array):
    result = ocr._tesseract(sample_text_array)
    assert isinstance(result, OCRResult)
    assert result.engine == "tesseract"
    assert result.confidence >= 0
    assert isinstance(result.text, str)


def test_ocr_page_routes_clean_to_tesseract(sample_text_array):
    fake = OCRResult(text="ok", confidence=85.0, engine="tesseract")
    with patch.object(ocr, "_tesseract", return_value=fake) as t, patch.object(ocr, "_doctr_run") as d:
        result = ocr_page(sample_text_array)
    t.assert_called_once()
    d.assert_not_called()
    assert result.engine == "tesseract"


def test_ocr_page_routes_degraded_to_doctr(sample_blurry_array):
    fake = OCRResult(text="ok", confidence=90.0, engine="doctr")
    with patch.object(ocr, "_doctr_run", return_value=fake) as d, patch.object(ocr, "_tesseract") as t:
        result = ocr_page(sample_blurry_array)
    d.assert_called_once()
    t.assert_not_called()
    assert result.engine == "doctr"


def test_ocr_page_falls_back_when_tesseract_low_confidence(sample_text_array):
    low = OCRResult(text="garbled", confidence=30.0, engine="tesseract")
    high = OCRResult(text="recovered", confidence=88.0, engine="doctr")
    with (
        patch.object(ocr, "_tesseract", return_value=low),
        patch.object(ocr, "_doctr_run", return_value=high) as d,
    ):
        result = ocr_page(sample_text_array)
    d.assert_called_once()
    assert result.engine == "doctr"
    assert result.text == "recovered"


def test_ocr_page_quality_override(sample_text_array):
    fake = OCRResult(text="ok", confidence=88.0, engine="doctr")
    with patch.object(ocr, "_doctr_run", return_value=fake) as d:
        ocr_page(sample_text_array, quality="degraded")
    d.assert_called_once()


def test_ocr_result_is_dataclass():
    r = OCRResult(text="hi", confidence=80.0, engine="tesseract")
    assert r.text == "hi"
    assert r.confidence == 80.0
    assert r.engine == "tesseract"
