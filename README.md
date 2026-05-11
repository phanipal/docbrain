# DocBrain

[![CI](https://github.com/phanipal/docbrain/actions/workflows/ci.yml/badge.svg)](https://github.com/phanipal/docbrain/actions)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Production-grade document RAG — ingest messy PDFs (scanned, native, mixed), extract structured fields, and answer natural-language questions with citations.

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

Three layers of testing, run in order:

```bash
python run_tests.py --no-git    # 162 unit tests with mocks (~10s)
python scripts/smoke_test.py     # End-to-end on real samples (~2min)
python scripts/run_eval.py       # Quantitative retrieval + RAG eval
```

CI runs all three on every push: [.github/workflows/ci.yml](.github/workflows/ci.yml)

## License

MIT — see [LICENSE](LICENSE)