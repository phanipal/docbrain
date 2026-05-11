import logging
import os
from dataclasses import dataclass

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

log = logging.getLogger(__name__)

BLUR_THRESHOLD = 100.0
MIN_DIMENSION = 1000
LOW_CONF_FALLBACK = 60.0

_TESSERACT_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expanduser(r"~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"),
    "/usr/bin/tesseract",
    "/usr/local/bin/tesseract",
    "/opt/homebrew/bin/tesseract",
]
for _path in _TESSERACT_CANDIDATES:
    if os.path.exists(_path):
        pytesseract.pytesseract.tesseract_cmd = _path
        break

_doctr = None


@dataclass
class OCRResult:
    text: str
    confidence: float
    engine: str


def _get_doctr():
    global _doctr
    if _doctr is None:
        from doctr.models import ocr_predictor

        _doctr = ocr_predictor(pretrained=True)
    return _doctr


def assess_quality(img: np.ndarray) -> str:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    blur = cv2.Laplacian(gray, cv2.CV_64F).var()
    if min(gray.shape) < MIN_DIMENSION or blur < BLUR_THRESHOLD:
        return "degraded"
    return "clean"


def _tesseract(img: np.ndarray) -> OCRResult:
    data = pytesseract.image_to_data(img, output_type=Output.DICT)
    confs = [int(c) for c in data["conf"] if int(c) >= 0]
    text = pytesseract.image_to_string(img)
    mean_conf = float(np.mean(confs)) if confs else 0.0
    return OCRResult(text=text, confidence=mean_conf, engine="tesseract")


def _doctr_run(img: np.ndarray) -> OCRResult:
    predictor = _get_doctr()
    result = predictor([img])
    text = result.render()
    confs = [
        word.confidence
        for page in result.pages
        for block in page.blocks
        for line in block.lines
        for word in line.words
    ]
    mean_conf = float(np.mean(confs) * 100) if confs else 0.0
    return OCRResult(text=text, confidence=mean_conf, engine="doctr")


def ocr_page(img: np.ndarray, quality: str | None = None) -> OCRResult:
    quality = quality or assess_quality(img)
    if quality == "degraded":
        return _doctr_run(img)
    result = _tesseract(img)
    if result.confidence < LOW_CONF_FALLBACK:
        log.info(
            "tesseract conf %.1f < %.0f, retrying with doctr",
            result.confidence,
            LOW_CONF_FALLBACK,
        )
        return _doctr_run(img)
    return result
