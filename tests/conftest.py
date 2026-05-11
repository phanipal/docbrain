from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

FIXTURE_DIR = Path(__file__).parent / "fixtures"


def _render_text_image(text: str, size=(1200, 1600)) -> Image.Image:
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)

    font = None
    for name in ("arial.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            font = ImageFont.truetype(name, 60)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()

    draw.multiline_text((50, 50), text, fill="black", font=font, spacing=30)
    for i in range(20, size[0] - 20, 200):
        draw.line([(i, 30), (i, 60)], fill="black", width=3)
    return img


@pytest.fixture(scope="session")
def fixture_dir():
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    return FIXTURE_DIR


@pytest.fixture(scope="session")
def text_pdf(fixture_dir):
    path = fixture_dir / "text_only.pdf"
    if not path.exists():
        c = canvas.Canvas(str(path), pagesize=letter)
        c.setFont("Helvetica", 12)
        c.drawString(72, 720, "INVOICE")
        c.drawString(72, 700, "Vendor: Acme Corp")
        c.drawString(72, 680, "Invoice #: INV-2024-001")
        c.drawString(72, 660, "Date: 2024-03-15")
        c.drawString(72, 640, "Total: $1,250.00")
        for i in range(20):
            c.drawString(72, 600 - i * 14, f"Line item {i+1} description text content here.")
        c.showPage()
        c.save()
    return path


@pytest.fixture(scope="session")
def scanned_pdf(fixture_dir):
    path = fixture_dir / "scanned.pdf"
    if not path.exists():
        img = _render_text_image("RECEIPT\nStore: Test Mart\nTotal: $42.00", size=(1200, 1600))
        img_path = fixture_dir / "_scanned_tmp.png"
        img.save(img_path)
        c = canvas.Canvas(str(path), pagesize=letter)
        c.drawImage(str(img_path), 0, 0, width=letter[0], height=letter[1])
        c.showPage()
        c.save()
        img_path.unlink()
    return path


@pytest.fixture(scope="session")
def mixed_pdf(fixture_dir):
    path = fixture_dir / "mixed.pdf"
    if not path.exists():
        c = canvas.Canvas(str(path), pagesize=letter)
        c.setFont("Helvetica", 12)
        c.drawString(72, 720, "CONTRACT AGREEMENT")
        for i in range(15):
            c.drawString(72, 700 - i * 14, f"Section {i+1}: standard clause text body here.")
        c.showPage()

        img = _render_text_image("Signature page\nAuthorized: J. Smith", size=(1200, 1600))
        img_path = fixture_dir / "_mixed_tmp.png"
        img.save(img_path)
        c.drawImage(str(img_path), 0, 0, width=letter[0], height=letter[1])
        c.showPage()
        c.save()
        img_path.unlink()
    return path


@pytest.fixture(scope="session")
def scanned_image(fixture_dir):
    path = fixture_dir / "scan.png"
    if not path.exists():
        _render_text_image(
            "INVOICE\nVendor: Test Co\nDate: 2024-01-15\nTotal: $500.00",
            size=(1200, 1600),
        ).save(path)
    return path


@pytest.fixture(scope="session")
def degraded_image(fixture_dir):
    path = fixture_dir / "degraded.png"
    if not path.exists():
        img = _render_text_image("blurry text", size=(400, 300))
        img.filter(ImageFilter.GaussianBlur(radius=3)).save(path)
    return path


@pytest.fixture(scope="session")
def sample_text_array():
    img = _render_text_image(
        "Hello World\nThis is a test\nMore content here\nLine four\nLine five",
        size=(1200, 1600),
    )
    return np.array(img)


@pytest.fixture(scope="session")
def sample_blurry_array():
    img = _render_text_image("blurry", size=(500, 400)).filter(ImageFilter.GaussianBlur(radius=4))
    return np.array(img)
