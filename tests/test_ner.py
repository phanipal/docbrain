from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src import ner
from src.ner import (
    AMOUNT_RE,
    CLAUSE_RE,
    INVOICE_NUM_RE,
    MEMO_HEADER_RE,
    _normalize_amount,
    _normalize_date,
    _pick_parties,
    _pick_vendor,
    extract_entities,
)
from src.schema import Document, Entity, PageResult


def _doc(text: str, doc_type=None) -> Document:
    return Document(
        path=Path("x.pdf"),
        pages=[PageResult(page_num=1, page_type="text", text=text)],
        doc_type=doc_type,
    )


@pytest.fixture
def mock_spacy():
    """Replace spacy with a mock that returns no entities by default."""
    fake = MagicMock()
    fake_doc = MagicMock()
    fake_doc.ents = []
    fake.return_value = fake_doc
    with patch.object(ner, "_get_nlp", return_value=fake):
        yield fake


def _spacy_ent(text, label, start, end):
    e = MagicMock()
    e.text = text
    e.label_ = label
    e.start_char = start
    e.end_char = end
    return e


@pytest.fixture
def mock_spacy_with_ents():
    def _setup(ents):
        fake = MagicMock()
        fake_doc = MagicMock()
        fake_doc.ents = ents
        fake.return_value = fake_doc
        return fake

    return _setup


class TestRegexPatterns:
    def test_amount_dollar_simple(self):
        m = AMOUNT_RE.findall("Total: $1,250.00 due")
        assert "$1,250.00" in m[0]

    def test_amount_with_currency_code(self):
        assert AMOUNT_RE.search("USD 500.00")
        assert AMOUNT_RE.search("EUR 1,000")

    def test_amount_with_suffix(self):
        m = AMOUNT_RE.search("budget of $1.5M")
        assert m
        assert "1.5M" in m.group(0).replace(" ", "")

    def test_amount_no_match(self):
        assert not AMOUNT_RE.search("page 5 of 10")

    def test_invoice_number(self):
        m = INVOICE_NUM_RE.search("Invoice #: INV-2024-001")
        assert m and m.group(1) == "INV-2024-001"

    def test_invoice_number_variations(self):
        assert INVOICE_NUM_RE.search("Bill No. ABC123")
        assert INVOICE_NUM_RE.search("Inv: 99-AA-77")

    def test_clause_section(self):
        assert CLAUSE_RE.search("See Section 4.2.1 above")
        assert CLAUSE_RE.search("per Article XII")
        assert CLAUSE_RE.search("§ 5.1")

    def test_clause_with_subsection(self):
        m = CLAUSE_RE.search("Section 3.2(a)")
        assert m and "3.2(a)" in m.group(0)

    def test_memo_header(self):
        text = "TO: All Staff\nFROM: Director\nSUBJECT: Q4 Plans"
        matches = list(MEMO_HEADER_RE.finditer(text))
        assert len(matches) == 3
        fields = {m.group(1).upper() for m in matches}
        assert fields == {"TO", "FROM", "SUBJECT"}


class TestNormalization:
    def test_normalize_amount_dollar(self):
        assert _normalize_amount("$1,250.00") == 1250.00

    def test_normalize_amount_with_m_suffix(self):
        assert _normalize_amount("$1.5M") == 1_500_000.0

    def test_normalize_amount_with_k_suffix(self):
        assert _normalize_amount("$5K") == 5000.0

    def test_normalize_amount_invalid(self):
        assert _normalize_amount("abc") is None

    def test_normalize_date_iso_passthrough(self):
        assert _normalize_date("2024-03-15") == "2024-03-15"

    def test_normalize_date_natural(self):
        assert _normalize_date("March 15, 2024") == "2024-03-15"

    def test_normalize_date_slash(self):
        assert _normalize_date("3/15/2024") == "2024-03-15"

    def test_normalize_date_invalid(self):
        assert _normalize_date("not a date at all xyz") is None


class TestVendorPicking:
    def test_vendor_uses_hint_proximity(self):
        text = "Some preamble. Vendor: Acme Corp located at 123 Main."
        orgs = [
            Entity("ORG", "Acme Corp", 1, (24, 33)),
            Entity("ORG", "Other Co", 1, (200, 208)),
        ]
        v = _pick_vendor(orgs, text)
        assert v.text == "Acme Corp"
        assert v.label == "VENDOR"

    def test_vendor_falls_back_to_first(self):
        text = "Random text with no hints anywhere"
        orgs = [
            Entity("ORG", "First Co", 1, (12, 20)),
            Entity("ORG", "Second Co", 1, (200, 209)),
        ]
        v = _pick_vendor(orgs, text)
        assert v.text == "First Co"

    def test_vendor_none_when_no_orgs(self):
        assert _pick_vendor([], "Vendor: nothing here") is None


class TestPartyPicking:
    def test_parties_uses_zone(self):
        text = "AGREEMENT between ACME CORP and BETA LLC dated..."
        orgs = [
            Entity("ORG", "ACME CORP", 1, (18, 27)),
            Entity("ORG", "BETA LLC", 1, (32, 40)),
            Entity("ORG", "GAMMA INC", 1, (5000, 5009)),
        ]
        parties = _pick_parties(orgs, text)
        names = {p.text for p in parties}
        assert "ACME CORP" in names
        assert "BETA LLC" in names
        assert "GAMMA INC" not in names

    def test_parties_dedupe(self):
        text = "between ACME and ACME for services"
        orgs = [
            Entity("ORG", "ACME", 1, (8, 12)),
            Entity("ORG", "ACME", 1, (17, 21)),
        ]
        parties = _pick_parties(orgs, text)
        assert len(parties) == 1


class TestExtractEntitiesByDocType:
    def test_invoice_extracts_amount_invoice_num_vendor(self, mock_spacy_with_ents):
        text = "INVOICE\nVendor: Acme Corp\nInvoice #: INV-2024-001\nTotal: $1,250.00\nDate: 2024-03-15"
        spacy_ents = [
            _spacy_ent("Acme Corp", "ORG", text.find("Acme Corp"), text.find("Acme Corp") + 9),
            _spacy_ent("2024-03-15", "DATE", text.find("2024-03-15"), text.find("2024-03-15") + 10),
        ]
        with patch.object(ner, "_get_nlp", return_value=mock_spacy_with_ents(spacy_ents)):
            doc = extract_entities(_doc(text), doc_type="invoice")

        labels = {e.label for e in doc.entities}
        assert "AMOUNT" in labels
        assert "INVOICE_NUMBER" in labels
        assert "VENDOR" in labels
        assert "DATE" in labels
        assert "CLAUSE" not in labels

    def test_contract_extracts_clauses_parties(self, mock_spacy_with_ents):
        text = "AGREEMENT between Acme Corp and Beta LLC. Section 4.2.1 governs payment of $50,000."
        spacy_ents = [
            _spacy_ent("Acme Corp", "ORG", text.find("Acme Corp"), text.find("Acme Corp") + 9),
            _spacy_ent("Beta LLC", "ORG", text.find("Beta LLC"), text.find("Beta LLC") + 8),
        ]
        with patch.object(ner, "_get_nlp", return_value=mock_spacy_with_ents(spacy_ents)):
            doc = extract_entities(_doc(text), doc_type="contract")

        labels = {e.label for e in doc.entities}
        assert "CLAUSE" in labels
        assert "PARTY" in labels
        assert "AMOUNT" in labels
        assert "INVOICE_NUMBER" not in labels
        assert "VENDOR" not in labels

    def test_memo_extracts_headers(self, mock_spacy):
        text = "MEMORANDUM\nTO: All Staff\nFROM: Director\nSUBJECT: Q4 Plans"
        doc = extract_entities(_doc(text), doc_type="memo")

        memo_labels = {e.label for e in doc.entities if e.label.startswith("MEMO_")}
        assert "MEMO_TO" in memo_labels
        assert "MEMO_FROM" in memo_labels
        assert "MEMO_SUBJECT" in memo_labels

    def test_report_no_clause_no_invoice_num(self, mock_spacy_with_ents):
        text = "Annual Report findings: revenue grew $5M. Section 4 should not match."
        spacy_ents = [_spacy_ent("Acme", "ORG", 0, 4)]
        with patch.object(ner, "_get_nlp", return_value=mock_spacy_with_ents(spacy_ents)):
            doc = extract_entities(_doc(text), doc_type="report")

        labels = {e.label for e in doc.entities}
        assert "AMOUNT" in labels
        assert "CLAUSE" not in labels
        assert "INVOICE_NUMBER" not in labels


class TestExtractEntitiesGeneral:
    def test_uses_doc_type_attr_if_no_arg(self, mock_spacy):
        text = "Total: $100.00"
        doc = _doc(text, doc_type="invoice")
        result = extract_entities(doc)
        assert any(e.label == "AMOUNT" for e in result.entities)

    def test_arg_overrides_attr(self, mock_spacy):
        text = "Section 5.1 applies"
        doc = _doc(text, doc_type="invoice")
        result = extract_entities(doc, doc_type="contract")
        assert any(e.label == "CLAUSE" for e in result.entities)

    def test_skip_empty_pages(self, mock_spacy):
        doc = Document(
            path=Path("x.pdf"),
            pages=[
                PageResult(page_num=1, page_type="text", text=""),
                PageResult(page_num=2, page_type="text", text="Total: $50"),
            ],
        )
        result = extract_entities(doc, doc_type="invoice")
        amounts = [e for e in result.entities if e.label == "AMOUNT"]
        assert len(amounts) == 1
        assert amounts[0].page_num == 2

    def test_unknown_doc_type_runs_generic(self, mock_spacy):
        text = "Total: $100. Section 5 applies."
        doc = extract_entities(_doc(text), doc_type="unknown_type")
        labels = {e.label for e in doc.entities}
        assert "AMOUNT" in labels
        assert "CLAUSE" in labels

    def test_resets_entities_on_re_extract(self, mock_spacy):
        text = "Total: $100"
        doc = _doc(text)
        doc.entities = [Entity("OLD", "stale", 1, (0, 5))]
        extract_entities(doc, doc_type="invoice")
        assert not any(e.label == "OLD" for e in doc.entities)


class TestEntityHelpers:
    def test_entities_by_label(self):
        doc = _doc("dummy")
        doc.entities = [
            Entity("AMOUNT", "$50", 1, (0, 3)),
            Entity("DATE", "2024", 1, (10, 14)),
            Entity("AMOUNT", "$100", 1, (20, 24)),
        ]
        amounts = doc.entities_by_label("AMOUNT")
        assert len(amounts) == 2
        assert all(e.label == "AMOUNT" for e in amounts)
