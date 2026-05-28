# DocBrain

[![CI](https://github.com/phanipal/docbrain/actions/workflows/ci.yml/badge.svg)](https://github.com/phanipal/docbrain/actions)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Production-oriented document RAG pipeline — ingest messy PDFs (scanned, native, mixed), extract structured fields, and answer natural-language questions with chunk-level citations. Built for local/demo use; see [Security note](#security-note) below for production hardening.

![demo](docs/screenshots/demo.gif)

## What it does

Drop in any PDF or scanned image. DocBrain decides whether each page needs OCR, classifies the document type (contract / invoice / memo / report), pulls structured entities (parties, dates, amounts, clauses), embeds it into a vector index, and answers grounded questions with chunk-level citations.

| | |
|---|---|
| **Recall@5** | 0.90 (30 hand-written queries) |
| **MRR** | 0.78 |
| **Search latency p95** | 23 ms |
| **Indexed chunks** | 1,007 across 35 documents |

Per-doc-type breakdown and full eval methodology: [docs/evaluation.md](docs/evaluation.md)

## Architecture

![architecture](docs/screenshots/architecture.png)

Five layers, each independently testable:

1. **Extraction** — pdfplumber for native text, Tesseract/DocTR routed by image quality (Laplacian variance + dimension check)
2. **Classification** — Sentence-Transformers + LogisticRegression head; falls back to zero-shot via cosine similarity when no labels
3. **NER** — hybrid SpaCy (`en_core_web_trf`) + regex extractors; routed by doc type (invoices get vendor/amount, contracts get clauses/parties)
4. **Retrieval** — `all-MiniLM-L6-v2` embeddings on GPU, ChromaDB persistent store with metadata filters
5. **RAG** — dual LLM backend (Ollama Llama 3.1 8B / OpenAI gpt-4o-mini) with structured JSON output and chunk-level citations

Full architecture deep dive: [docs/architecture.md](docs/architecture.md)

## Stack

- **Pipeline**: Python 3.11, PyTorch (CUDA 12.8), Sentence-Transformers, SpaCy, pdfplumber, Tesseract, DocTR
- **Storage**: ChromaDB (vectors), SQLite (users), Redis (job queue)
- **Serving**: FastAPI with JWT auth, RQ workers, Streamlit dashboard
- **Quality**: pytest (162 tests), ruff, black, GitHub Actions CI, Dependabot

## Quick start

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m src.data.fetch_samples
streamlit run dashboard/app.py
```

That's enough to run the full pipeline locally — no Redis, no API server. The dashboard imports modules directly when no `DOCBRAIN_API_URL` is set.

For the full distributed setup (FastAPI + RQ + Redis + Streamlit), see [docs/deployment.md](docs/deployment.md).

## Interactive launcher

Instead of running individual scripts, use the launcher:

```bash
python run.py
```

It shows current service status and lets you start anything from a numbered menu — tests, smoke test, eval, FastAPI, Streamlit, etc. Auto-opens Swagger UI and the dashboard in your browser when launched.

## Screenshots

**Semantic search with metadata filtering:**
![search](docs/screenshots/dashboard-search.png)

**RAG answers with chunk-level citations:**
![ask](docs/screenshots/dashboard-ask.png)

**Swagger UI with JWT bearer auth:**
![swagger](docs/screenshots/swagger-auth.png)

**Retrieval eval results (30 queries, 4 doc types):**
![eval](docs/screenshots/eval-metrics.png)

## Security note

The default setup is configured for **local development and demos**. Before exposing to the public internet:

- Set `DOCBRAIN_JWT_SECRET` to a real random value (not the dev fallback)
- Restrict CORS in `src/api.py` to specific origins (currently `*`)
- Add rate limiting to `/auth/register` and `/auth/login`
- Run behind nginx/Caddy with TLS
- Use managed Redis with auth

Full production checklist: [docs/deployment.md](docs/deployment.md#production-checklist)

## Development notes

A few notable engineering decisions that came out of building this:

- **Per-page extraction routing.** Single-strategy extractors fail on mixed PDFs (text body + scanned signature page). I added a per-page classifier that picks text/scanned/mixed based on character count + image dominance, with separate extractor paths for each.
- **Two-engine OCR.** Tesseract is fast but fails on blurry/low-resolution scans. DocTR is accurate but slow. Routing by Laplacian variance + image dimensions gets ~95% of DocTR's accuracy at ~80% of Tesseract's speed.
- **Faithfulness ≠ retrieval correctness.** I added an LLM-judge faithfulness eval after noticing the system retrieved correctly but the Llama model sometimes gave terse or fabricated answers. Two-layer eval surfaced 8/30 queries with answer-quality issues invisible to retrieval metrics alone.
- **ChromaDB over FAISS.** I needed metadata filters (doc_type, has_amounts, etc.) at query time. ChromaDB handles this natively; with FAISS I would've had to build a parallel inverted index.
- **RQ over Celery.** Windows compatibility. Celery's fork model has edge cases on Windows; RQ is simpler and sufficient for single-host workloads.

## Repo layout
```
src/
  extractor.py    # PDF/image extraction with page-type routing
  ocr.py          # Tesseract + DocTR with quality-based dispatch
  classifier.py   # Doc-type classifier (zero-shot + trainable)
  ner.py          # Hybrid SpaCy + regex entity extraction
  embedder.py     # Chunking + GPU-accelerated embedding
  retriever.py    # ChromaDB wrapper with metadata filters
  qa.py           # RAG with dual LLM backend
  pipeline.py     # End-to-end orchestrator
  api.py          # FastAPI with JWT-protected endpoints
  auth.py         # JWT + bcrypt user auth
  tasks.py        # RQ worker entrypoint

tests/             # 162 tests (~10s, no external services needed)
notebooks/         # Layer-by-layer exploration + eval
dashboard/app.py   # Streamlit UI (dual-mode: direct or API)
scripts/           # smoke_test, run_eval, plot_eval
docs/              # architecture, evaluation, deployment

```
## Verification

Three layers of testing, run in order locally:

```bash
python run_tests.py --no-git    # Unit tests with mocks (~10s)
python scripts/smoke_test.py     # End-to-end on real samples (~2min)
python scripts/run_eval.py       # Quantitative retrieval + RAG eval
```

CI runs lint (ruff + black), unit tests (pytest), and Docker build on every push: [.github/workflows/ci.yml](.github/workflows/ci.yml). Smoke and retrieval evaluation scripts run locally because they require sample document indexing and optional LLM/OCR setup.

## Reproducing the reported metrics

```bash
# 1. Fetch sample documents (CUAD contracts + RVL-CDIP scans)
python -m src.data.fetch_samples

# 2. Run quantitative evaluation
python scripts/run_eval.py

# 3. Generate metrics chart
python scripts/plot_eval.py
```

Results write to:
- `data/processed/eval_results.json` — per-query results
- `docs/screenshots/eval-metrics.png` — chart for the README

## Known limitations

- **OCR quality bounds retrieval quality.** 100 dpi scanned PNGs (RVL-CDIP samples) cap recall around 0.83 on memos/reports vs 1.00 on native PDF contracts.
- **Llama 3.1 8B produces terse answers.** Single-word responses ("yes", "30 days") to closed questions get under-credited by the faithfulness judge even when retrieval is perfect. See [docs/evaluation.md](docs/evaluation.md) for details.
- **CUDA-specific dependencies.** `requirements.txt` pins `torch==2.7.0+cu128` for RTX 5080 Blackwell support. For CPU-only environments, install torch separately via `pip install torch --index-url https://download.pytorch.org/whl/cpu` before `pip install -r requirements.txt`.
- **Auth is single-tenant.** SQLite user store, JWT only, no roles/permissions/audit logging. Suitable for personal/demo use.
- **Demo defaults are not production.** See [Security note](#security-note).

## License

MIT — see [LICENSE](LICENSE)