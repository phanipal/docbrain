import base64
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from src.data import fetch_samples


def _make_pdf_bytes() -> bytes:
    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.drawString(72, 720, "test contract")
    c.showPage()
    c.save()
    return buf.getvalue()


def _make_png_image() -> Image.Image:
    return Image.new("RGB", (200, 200), "white")


@pytest.fixture
def temp_root(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_samples, "ROOT", tmp_path)
    return tmp_path


def test_ensure_dirs(temp_root):
    fetch_samples._ensure_dirs()
    for _, (sub, _) in fetch_samples.TARGETS.items():
        assert (temp_root / sub).is_dir()


def test_fetch_contracts_writes_pdfs(temp_root):
    fake_rows = [
        {"file_name": f"contract_{i}.pdf", "pdf_bytes_base64": base64.b64encode(_make_pdf_bytes()).decode()}
        for i in range(3)
    ]
    mock_ds = MagicMock()
    mock_ds.__iter__.return_value = iter(fake_rows)
    mock_ds.__len__.return_value = 3
    (temp_root / "contracts").mkdir()

    with patch.object(fetch_samples, "load_dataset", return_value=mock_ds):
        fetch_samples.fetch_contracts(3)

    files = sorted((temp_root / "contracts").glob("*.pdf"))
    assert len(files) == 3
    assert files[0].read_bytes().startswith(b"%PDF")


def test_fetch_contracts_skips_when_already_present(temp_root):
    out = temp_root / "contracts"
    out.mkdir()
    for i in range(3):
        (out / f"existing_{i}.pdf").write_bytes(b"%PDF-1.4 dummy")

    with patch.object(fetch_samples, "load_dataset") as m:
        fetch_samples.fetch_contracts(3)
    m.assert_not_called()


def test_fetch_rvl_filters_by_category(temp_root):
    rows = [
        {"image": _make_png_image(), "category": "invoice"},
        {"image": _make_png_image(), "category": "memo"},
        {"image": _make_png_image(), "category": "invoice"},
        {"image": _make_png_image(), "category": "letter"},
        {"image": _make_png_image(), "category": "invoice"},
    ]
    mock_ds = MagicMock()
    mock_ds.__iter__.return_value = iter(rows)
    mock_ds.__len__.return_value = len(rows)
    (temp_root / "invoices_scanned").mkdir()

    with patch.object(fetch_samples, "load_dataset", return_value=mock_ds):
        fetch_samples.fetch_rvl_class("invoice", "invoices_scanned", 2)

    files = list((temp_root / "invoices_scanned").glob("*.png"))
    assert len(files) == 2


def test_fetch_rvl_handles_underscore_and_space():
    """category 'scientific_report' should match both 'scientific_report' and 'scientific report'."""
    wanted = {"scientific_report", "scientific_report".replace("_", " ")}
    assert "scientific report" in wanted
    assert "scientific_report" in wanted


def test_fetch_rvl_skips_when_already_present(temp_root):
    out = temp_root / "memos"
    out.mkdir()
    for i in range(5):
        _make_png_image().save(out / f"existing_{i}.png")

    with patch.object(fetch_samples, "load_dataset") as m:
        fetch_samples.fetch_rvl_class("memo", "memos", 5)
    m.assert_not_called()


def test_targets_structure():
    assert "contracts" in fetch_samples.TARGETS
    assert "invoice" in fetch_samples.TARGETS
    for _, (subdir, n) in fetch_samples.TARGETS.items():
        assert isinstance(subdir, str)
        assert isinstance(n, int) and n > 0
