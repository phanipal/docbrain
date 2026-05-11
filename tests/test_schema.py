from pathlib import Path

import pandas as pd

from src.schema import Document, PageResult


def test_page_result_defaults():
    p = PageResult(page_num=1, page_type="text")
    assert p.text == ""
    assert p.tables == []
    assert p.ocr_engine is None
    assert p.ocr_confidence is None


def test_document_full_text_joins_pages():
    doc = Document(
        path=Path("x.pdf"),
        pages=[
            PageResult(page_num=1, page_type="text", text="hello"),
            PageResult(page_num=2, page_type="text", text="world"),
        ],
    )
    assert doc.full_text == "hello\n\nworld"


def test_document_full_text_skips_empty():
    doc = Document(
        path=Path("x.pdf"),
        pages=[
            PageResult(page_num=1, page_type="text", text="hello"),
            PageResult(page_num=2, page_type="scanned", text=""),
            PageResult(page_num=3, page_type="text", text="world"),
        ],
    )
    assert doc.full_text == "hello\n\nworld"


def test_document_all_tables_flattens():
    df1 = pd.DataFrame({"a": [1, 2]})
    df2 = pd.DataFrame({"b": [3, 4]})
    doc = Document(
        path=Path("x.pdf"),
        pages=[
            PageResult(page_num=1, page_type="text", tables=[df1]),
            PageResult(page_num=2, page_type="text", tables=[df2]),
        ],
    )
    assert len(doc.all_tables) == 2
    assert doc.all_tables[0].equals(df1)


def test_document_empty():
    doc = Document(path=Path("x.pdf"))
    assert doc.full_text == ""
    assert doc.all_tables == []
    assert doc.pages == []


def test_page_types_accepted():
    for t in ("text", "scanned", "mixed"):
        assert PageResult(page_num=1, page_type=t).page_type == t
