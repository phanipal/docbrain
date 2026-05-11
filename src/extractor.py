import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pdfplumber
from PIL import Image

from src.ocr import ocr_page
from src.schema import Document, PageResult

log = logging.getLogger(__name__)

TEXT_CHAR_THRESHOLD = 100
IMAGE_DOMINANCE_RATIO = 0.5
RENDER_DPI = 200


def _classify(page) -> str:
    text = (page.extract_text() or "").strip()
    has_text = len(text) > TEXT_CHAR_THRESHOLD

    image_dominated = False
    if page.images:
        page_area = page.width * page.height or 1
        max_ratio = max(((im["x1"] - im["x0"]) * (im["y1"] - im["y0"])) / page_area for im in page.images)
        image_dominated = max_ratio > IMAGE_DOMINANCE_RATIO

    if has_text and not image_dominated:
        return "text"
    if has_text and image_dominated:
        return "mixed"
    return "scanned"


def _extract_tables(page) -> list[pd.DataFrame]:
    out = []
    try:
        for tbl in page.extract_tables() or []:
            if tbl and len(tbl) > 1:
                out.append(pd.DataFrame(tbl[1:], columns=tbl[0]))
    except Exception as e:
        log.warning("table extraction failed page %s: %s", page.page_number, e)
    return out


def _render(page, dpi: int = RENDER_DPI) -> np.ndarray:
    return np.array(page.to_image(resolution=dpi).original.convert("RGB"))


def extract_pdf(path: str | Path) -> Document:
    path = Path(path)
    doc = Document(path=path)

    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            ptype = _classify(page)
            text, tables, engine, conf = "", [], None, None

            if ptype == "text":
                text = page.extract_text() or ""
                tables = _extract_tables(page)
            elif ptype == "scanned":
                ocr = ocr_page(_render(page))
                text, engine, conf = ocr.text, ocr.engine, ocr.confidence
            else:
                native = page.extract_text() or ""
                ocr = ocr_page(_render(page))
                text = f"{native}\n\n{ocr.text}".strip()
                tables = _extract_tables(page)
                engine, conf = ocr.engine, ocr.confidence

            doc.pages.append(
                PageResult(
                    page_num=page.page_number,
                    page_type=ptype,
                    text=text,
                    tables=tables,
                    ocr_engine=engine,
                    ocr_confidence=conf,
                )
            )

    return doc


def extract_image(path: str | Path) -> Document:
    path = Path(path)
    img = np.array(Image.open(path).convert("RGB"))
    ocr = ocr_page(img)
    return Document(
        path=path,
        pages=[
            PageResult(
                page_num=1,
                page_type="scanned",
                text=ocr.text,
                ocr_engine=ocr.engine,
                ocr_confidence=ocr.confidence,
            )
        ],
    )


def extract(path: str | Path) -> Document:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        return extract_pdf(path)
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
        return extract_image(path)
    raise ValueError(f"unsupported format: {path.suffix}")
