import logging
import re

from dateutil import parser as dateparser

from src.schema import Document, Entity, PageResult

log = logging.getLogger(__name__)

SPACY_MODEL = "en_core_web_trf"

AMOUNT_RE = re.compile(
    r"""
    (?:USD|EUR|GBP|\$|€|£)\s*[\d,]+(?:\.\d{1,2})?(?:\s*[KMB])?
    |
    [\d,]+(?:\.\d{1,2})?\s*(?:USD|EUR|GBP|dollars?|euros?)
    """,
    re.VERBOSE | re.IGNORECASE,
)

INVOICE_NUM_RE = re.compile(
    r"""
    (?:invoice|inv|bill)\s*(?:no\.?|number|\#)?\s*[:\-]?\s*
    ([A-Z0-9][A-Z0-9\-_/]{2,30})
    """,
    re.VERBOSE | re.IGNORECASE,
)

CLAUSE_RE = re.compile(
    r"""
    (?:
        (?:section|article|clause|paragraph|§)\s*
        \d+(?:\.\d+){0,3}(?:\([a-z0-9]+\))?
        |
        (?:section|article|clause)\s+[IVXLCDM]+(?:\.[IVXLCDM]+)?
    )
    """,
    re.VERBOSE | re.IGNORECASE,
)

MEMO_HEADER_RE = re.compile(
    r"""
    ^\s*(TO|FROM|SUBJECT|RE|DATE|CC|BCC)\s*:\s*(.+?)$
    """,
    re.VERBOSE | re.IGNORECASE | re.MULTILINE,
)

VENDOR_HINTS = ["vendor:", "bill from:", "from:", "remit to:", "sold by:"]
PARTY_HINTS = ["between", "by and between", "party of the first part", "the parties"]

_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        import spacy

        try:
            _nlp = spacy.load(SPACY_MODEL)
        except OSError:
            log.warning("%s not found, falling back to en_core_web_sm", SPACY_MODEL)
            _nlp = spacy.load("en_core_web_sm")
    return _nlp


def _normalize_amount(text: str) -> float | None:
    cleaned = re.sub(r"[^\d.,KMBkmb]", "", text)
    multiplier = 1.0
    if cleaned and cleaned[-1].lower() in {"k", "m", "b"}:
        multiplier = {"k": 1e3, "m": 1e6, "b": 1e9}[cleaned[-1].lower()]
        cleaned = cleaned[:-1]
    cleaned = cleaned.replace(",", "")
    try:
        return float(cleaned) * multiplier
    except (ValueError, TypeError):
        return None


def _normalize_date(text: str) -> str | None:
    try:
        return dateparser.parse(text, fuzzy=True).date().isoformat()
    except (ValueError, TypeError, OverflowError):
        return None


def _extract_amounts(text: str, page_num: int) -> list[Entity]:
    out = []
    for m in AMOUNT_RE.finditer(text):
        out.append(
            Entity(
                label="AMOUNT",
                text=m.group(0).strip(),
                page_num=page_num,
                span=m.span(),
                normalized=_normalize_amount(m.group(0)),
            )
        )
    return out


def _extract_invoice_numbers(text: str, page_num: int) -> list[Entity]:
    out = []
    for m in INVOICE_NUM_RE.finditer(text):
        out.append(
            Entity(
                label="INVOICE_NUMBER",
                text=m.group(1).strip(),
                page_num=page_num,
                span=m.span(1),
            )
        )
    return out


def _extract_clauses(text: str, page_num: int) -> list[Entity]:
    out = []
    for m in CLAUSE_RE.finditer(text):
        out.append(
            Entity(
                label="CLAUSE",
                text=m.group(0).strip(),
                page_num=page_num,
                span=m.span(),
            )
        )
    return out


def _extract_memo_headers(text: str, page_num: int) -> list[Entity]:
    out = []
    for m in MEMO_HEADER_RE.finditer(text):
        field_name = m.group(1).upper()
        value = m.group(2).strip()
        out.append(
            Entity(
                label=f"MEMO_{field_name}",
                text=value,
                page_num=page_num,
                span=m.span(2),
            )
        )
    return out


def _extract_spacy(text: str, page_num: int, labels: set[str]) -> list[Entity]:
    nlp = _get_nlp()
    doc = nlp(text)
    out = []
    for ent in doc.ents:
        if ent.label_ not in labels:
            continue
        normalized = _normalize_date(ent.text) if ent.label_ == "DATE" else None
        out.append(
            Entity(
                label=ent.label_,
                text=ent.text,
                page_num=page_num,
                span=(ent.start_char, ent.end_char),
                normalized=normalized,
            )
        )
    return out


def _pick_vendor(spacy_orgs: list[Entity], text: str) -> Entity | None:
    lower = text.lower()
    best_distance = float("inf")
    best = None
    for org in spacy_orgs:
        for hint in VENDOR_HINTS:
            idx = lower.find(hint)
            if idx == -1:
                continue
            distance = abs(org.span[0] - (idx + len(hint)))
            if distance < best_distance and distance < 100:
                best_distance = distance
                best = org
    if best is None and spacy_orgs:
        best = min(spacy_orgs, key=lambda e: e.span[0])
    if best is None:
        return None
    return Entity(label="VENDOR", text=best.text, page_num=best.page_num, span=best.span)


def _pick_parties(spacy_orgs: list[Entity], text: str) -> list[Entity]:
    lower = text.lower()
    party_zone = None
    for hint in PARTY_HINTS:
        idx = lower.find(hint)
        if idx != -1:
            party_zone = (idx, idx + 500)
            break

    candidates = spacy_orgs
    if party_zone:
        candidates = [o for o in spacy_orgs if party_zone[0] <= o.span[0] <= party_zone[1]]
        if not candidates:
            candidates = spacy_orgs[:4]

    seen = set()
    parties = []
    for org in candidates[:4]:
        if org.text not in seen:
            seen.add(org.text)
            parties.append(
                Entity(
                    label="PARTY",
                    text=org.text,
                    page_num=org.page_num,
                    span=org.span,
                )
            )
    return parties


def _extract_page(page: PageResult, doc_type: str | None) -> list[Entity]:
    text = page.text
    if not text.strip():
        return []
    pn = page.page_num
    entities: list[Entity] = []

    spacy_labels = {"DATE", "ORG", "PERSON", "GPE", "MONEY"}
    spacy_ents = _extract_spacy(text, pn, spacy_labels)
    spacy_orgs = [e for e in spacy_ents if e.label == "ORG"]

    entities.extend(e for e in spacy_ents if e.label in {"DATE", "PERSON", "GPE"})

    if doc_type == "invoice":
        entities.extend(_extract_amounts(text, pn))
        entities.extend(_extract_invoice_numbers(text, pn))
        vendor = _pick_vendor(spacy_orgs, text)
        if vendor:
            entities.append(vendor)

    elif doc_type == "contract":
        entities.extend(_extract_clauses(text, pn))
        entities.extend(_extract_amounts(text, pn))
        entities.extend(_pick_parties(spacy_orgs, text))

    elif doc_type == "memo":
        entities.extend(_extract_memo_headers(text, pn))
        entities.extend(spacy_orgs)

    elif doc_type == "report":
        entities.extend(_extract_amounts(text, pn))
        entities.extend(spacy_orgs)

    else:
        entities.extend(_extract_amounts(text, pn))
        entities.extend(_extract_clauses(text, pn))
        entities.extend(spacy_orgs)

    return entities


def extract_entities(doc: Document, doc_type: str | None = None) -> Document:
    dtype = doc_type or doc.doc_type
    doc.entities = []
    for page in doc.pages:
        doc.entities.extend(_extract_page(page, dtype))
    if doc_type and doc.doc_type is None:
        doc.doc_type = doc_type
    log.info("extracted %d entities from %s (type=%s)", len(doc.entities), doc.path.name, dtype)
    return doc
