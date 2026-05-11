# Architecture

## Design philosophy

Every layer is independently testable, swappable, and testable both in isolation (mocks) and end-to-end (real samples). The pipeline is composed top-down: extract → classify → NER → embed → retrieve → answer.

## Layer 1 — Extraction (`src/extractor.py`)

PDFs are heterogeneous: some are native text (selectable), some are scanned images, some are mixed. Single-strategy extractors fail on whichever case isn't their specialty.

**Strategy: per-page classification with upfront routing.**

For each page:
1. Try `pdfplumber.extract_text()`
2. Check image dominance: largest embedded image area / page area
3. Route:
   - `text` → use extracted text directly
   - `scanned` → render to image, send to OCR
   - `mixed` → use both, concatenate

Tunables (all in `extractor.py`):
- `TEXT_CHAR_THRESHOLD = 100` — minimum char count to consider text-bearing
- `IMAGE_DOMINANCE_RATIO = 0.5` — page is image-dominated above this
- `RENDER_DPI = 200` — scanned page rasterization for OCR

## Layer 2 — OCR (`src/ocr.py`)

Two engines, routed by quality:
- **Tesseract** (CPU, fast) for clean pages
- **DocTR** (GPU, accurate) for degraded pages

**Quality assessment:**
- Laplacian variance < 100 → blurry → DocTR
- Min image dimension < 1000 px → low resolution → DocTR
- Otherwise → Tesseract first, fall back to DocTR if confidence < 60

This avoids paying DocTR's ~2-second-per-page cost on clean PDFs while still handling messy scans correctly.

## Layer 3 — Classification (`src/classifier.py`)

Sentence-Transformers (`all-MiniLM-L6-v2`) embeddings + LogisticRegression head. Falls back to zero-shot cosine similarity against descriptive label prompts when no trained head is loaded.

**Why both modes:**
- **Zero-shot** works on day one with no labels (cold start)
- **Trained head** kicks in once you label samples, with `class_weight="balanced"` for skewed corpora

Input: first 3,000 chars of `doc.full_text` — enough to capture title/header signal without paying for full-doc encoding.

## Layer 4 — NER (`src/ner.py`)

Hybrid: SpaCy for context-dependent entities (PERSON, ORG, GPE, DATE), regex for domain-specific patterns (clauses, invoice numbers, dollar amounts, memo headers).

**Why hybrid:**
- SpaCy's MONEY entity misses `USD 1,250.00` and `$1.5M` — regex owns money
- SpaCy can't find `Section 4.2.1` or `§ 5(a)` — regex owns clause refs
- SpaCy correctly identifies "Acme Corp" as ORG vs "the company" — context matters

**Doc-type routing:**
| Doc type | Extractors run |
|---|---|
| invoice | amount + invoice_number + vendor + dates + generic |
| contract | clauses + parties + amounts + dates + generic |
| memo | memo headers (TO/FROM/SUBJECT) + dates + generic |
| report | amounts + dates + generic |

Vendor/party picking uses positional heuristics: closest ORG entity to "Vendor:" / "Bill From:" hints, or in the "between X and Y" zone for contracts.

## Layer 5 — Embedding (`src/embedder.py`)

`RecursiveCharacterTextSplitter` walks separators in order: `\n\n` → `\n` → `. ` → ` `. Splits at the largest natural boundary that keeps chunks under the size limit.

Settings:
- `CHUNK_SIZE = 1000` chars (≈250 tokens, fits MiniLM's 256-token context with headroom)
- `CHUNK_OVERLAP = 200` chars (preserves context across boundaries)

Auto-detects GPU via `torch.cuda.is_available()`. Falls back to CPU cleanly. GPU batch size 64 / CPU 32.

Per-chunk metadata stored in ChromaDB:
- `doc_path`, `doc_name`, `doc_type`, `page_num`, `chunk_idx`
- `has_amounts`, `has_dates`, `has_clauses` (entity flags for filtering)
- `parties` (joined string for contract chunks)
- `vendor` (single string for invoice chunks)

## Layer 6 — Retrieval (`src/retriever.py`)

ChromaDB persistent client with cosine distance. Score = `1 - distance` so 1.0 = perfect match.

`upsert` instead of `add` makes reindexing idempotent — same chunk_id overwrites cleanly.

Metadata filters compose into ChromaDB's `where` clause:
```python
retriever.search("termination", k=5, filters={"doc_type": "contract"})
```

Multiple filters automatically wrapped in `$and`.

## Layer 7 — RAG (`src/qa.py`)

Abstract `LLMBackend` with `OpenAIBackend` and `OllamaBackend` implementations. `auto_backend()` picks based on `OPENAI_API_KEY` presence.

Strict JSON output enforced via:
- OpenAI: `response_format={"type": "json_object"}`
- Ollama: `format: json` parameter

Prompt schema:
```json
{"answer": "...", "cited_ids": [1, 2]}
```

Defensive parser: if JSON parse fails, regex-extracts `[N]` markers from raw text. System degrades gracefully instead of crashing.

`temperature=0.0` for determinism — RAG answers should be reproducible.

## Why this stack

| Choice | Alternative | Why this wins |
|---|---|---|
| ChromaDB | FAISS | Metadata filtering at query time |
| MiniLM-L6-v2 | Larger embeddings | 90MB, runs on any hardware, 0.90 Recall@5 confirms quality |
| RQ | Celery | Windows-friendly, simpler, sufficient for single-host |
| Ollama (default) | OpenAI-only | Free + private + offline-capable for dev |
| JWT (HS256) | API keys | Standard, expires automatically, recognized by reviewers |