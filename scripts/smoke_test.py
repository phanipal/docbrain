"""End-to-end smoke test. Runs the full pipeline against real samples and reports."""

from __future__ import annotations

import logging
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
DIM = "\033[2m"
RESET = "\033[0m"

PASS = f"{GREEN}PASS{RESET}"
FAIL = f"{RED}FAIL{RESET}"
SKIP = f"{YELLOW}SKIP{RESET}"

results: list[tuple[str, str, str]] = []


class SkipError(Exception):
    pass


def step(name: str):
    def deco(fn):
        def wrapper(*a, **kw):
            print(f"\n→ {name}")
            t0 = time.time()
            try:
                out = fn(*a, **kw)
                results.append((name, "pass", f"{time.time() - t0:.1f}s"))
                print(f"  {PASS} ({time.time() - t0:.1f}s)")
                return out
            except SkipError as e:
                results.append((name, "skip", str(e)))
                print(f"  {SKIP} {e}")
                return None
            except Exception as e:
                results.append((name, "fail", str(e)))
                print(f"  {FAIL} {e}")
                if os.getenv("SMOKE_VERBOSE"):
                    traceback.print_exc()
                return None
        return wrapper
    return deco


def find_sample(subdir: str, exts: tuple[str, ...]) -> Path:
    base = ROOT / "data" / "sample_docs" / subdir
    if not base.exists():
        raise SkipError(f"no {subdir}/ — run `python -m src.data.fetch_samples`")
    for ext in exts:
        files = sorted(base.glob(f"*{ext}"))
        if files:
            return files[0]
    raise SkipError(f"no files in {subdir}/")


@step("imports — all modules load")
def test_imports():
    import src.api  # noqa: F401
    import src.classifier  # noqa: F401
    import src.embedder  # noqa: F401
    import src.extractor  # noqa: F401
    import src.ner  # noqa: F401
    import src.ocr  # noqa: F401
    import src.pipeline  # noqa: F401
    import src.qa  # noqa: F401
    import src.retriever  # noqa: F401
    import src.tasks  # noqa: F401


@step("system deps — tesseract")
def test_tesseract():
    import pytesseract
    pytesseract.get_tesseract_version()


@step("extractor — text PDF")
def test_extract_text_pdf():
    from src.extractor import extract_pdf
    path = find_sample("contracts", (".pdf",))
    doc = extract_pdf(path)
    assert len(doc.pages) > 0, "no pages extracted"
    assert doc.pages[0].page_type == "text", f"expected text, got {doc.pages[0].page_type}"
    assert len(doc.pages[0].text) > 100, "text too short"
    print(f"    {DIM}{path.name}: {len(doc.pages)} pages, {len(doc.full_text)} chars{RESET}")
    return doc


@step("extractor — scanned image")
def test_extract_image():
    from src.extractor import extract_image
    path = find_sample("invoices_scanned", (".png", ".tif", ".tiff"))
    doc = extract_image(path)
    assert doc.pages[0].page_type == "scanned"
    assert doc.pages[0].ocr_engine in {"tesseract", "doctr"}
    print(f"    {DIM}{path.name}: engine={doc.pages[0].ocr_engine} conf={doc.pages[0].ocr_confidence:.1f}{RESET}")
    return doc


@step("classifier — zero-shot prediction")
def test_classifier_zero_shot(doc):
    if doc is None:
        raise SkipError("no doc from previous step")
    from src.classifier import DocClassifier
    clf = DocClassifier()
    label, conf = clf.predict(doc)
    assert label in {"invoice", "contract", "report", "memo"}
    print(f"    {DIM}label={label} conf={conf:.3f}{RESET}")
    return clf, label


@step("classifier — saved model loads")
def test_classifier_loads_saved():
    from src.classifier import DocClassifier
    saved = ROOT / "models" / "classifier.joblib"
    if not saved.exists():
        raise SkipError("no models/classifier.joblib (train via 02_classification.ipynb)")
    clf = DocClassifier().load(saved)
    assert clf.head is not None


@step("ner — entities extracted")
def test_ner(doc, doc_type):
    if doc is None:
        raise SkipError("no doc")
    from src.ner import extract_entities
    extract_entities(doc, doc_type=doc_type)
    print(f"    {DIM}{len(doc.entities)} entities, types: {sorted({e.label for e in doc.entities})}{RESET}")
    return doc


@step("embedder — chunk and embed")
def test_embedder(doc):
    if doc is None:
        raise SkipError("no doc")
    from src.embedder import Embedder
    emb = Embedder()
    batch = emb.process(doc)
    assert len(batch.chunks) > 0
    assert batch.chunks[0].embedding is not None
    assert batch.chunks[0].embedding.shape == (384,)
    print(f"    {DIM}{len(batch.chunks)} chunks, dim=384{RESET}")
    return emb, batch


@step("retriever — index and search")
def test_retriever(emb, batch):
    if emb is None or batch is None:
        raise SkipError("no embedder/batch")
    from src.retriever import Retriever
    db_path = ROOT / "chroma_db_smoke"
    r = Retriever(db_path=db_path, collection_name="smoke", embedder=emb)
    r.reset()
    n = r.index(batch)
    assert n == len(batch.chunks)
    hits = r.search(batch.chunks[0].text[:100], k=3)
    assert len(hits) > 0
    print(f"    {DIM}indexed={n} top_score={hits[0].score:.3f}{RESET}")
    return r


@step("pipeline — full chain on real doc")
def test_pipeline():
    from src.pipeline import Pipeline
    path = find_sample("contracts", (".pdf",))
    db_path = ROOT / "chroma_db_smoke"
    p = Pipeline(db_path=db_path, collection="smoke_pipeline")
    p.retriever.reset()
    doc = p.process(path)
    assert doc.doc_type
    assert p.retriever.count() > 0
    print(f"    {DIM}type={doc.doc_type} chunks_indexed={p.retriever.count()}{RESET}")
    return p


@step("qa — backend reachable")
def test_qa_backend():
    if os.getenv("OPENAI_API_KEY"):
        from src.qa import OpenAIBackend
        b = OpenAIBackend()
        out = b.complete("respond with json", '{"answer":"ok","cited_ids":[]}')
        assert "ok" in out.lower() or "{" in out
        print(f"    {DIM}backend=openai model={b.model}{RESET}")
        return "openai"

    import requests
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        if r.status_code == 200:
            from src.qa import OllamaBackend
            b = OllamaBackend()
            out = b.complete("respond with json", '{"answer":"ok","cited_ids":[]}')
            assert out
            print(f"    {DIM}backend=ollama model={b.model}{RESET}")
            return "ollama"
    except (requests.ConnectionError, requests.Timeout):
        pass
    raise SkipError("no OPENAI_API_KEY and ollama not running on :11434")


@step("qa — full ask with citations")
def test_qa_full(p):
    if p is None:
        raise SkipError("no pipeline")
    from src.qa import QAEngine
    engine = QAEngine(retriever=p.retriever)
    ans = engine.ask("what does this document say about termination", k=3)
    assert ans.text
    print(f"    {DIM}backend={ans.backend} citations={len(ans.citations)} answer_len={len(ans.text)}{RESET}")


@step("redis — connection")
def test_redis():
    try:
        from redis import Redis
        Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0")).ping()
    except Exception as e:
        raise SkipError(f"redis not reachable ({e})") from None


@step("api — endpoints respond")
def test_api():
    import requests
    base = os.getenv("DOCBRAIN_API_URL", "http://localhost:8000")
    try:
        r = requests.get(f"{base}/health", timeout=2)
    except (requests.ConnectionError, requests.Timeout):
        raise SkipError(f"api not running on {base}") from None
    assert r.status_code == 200
    print(f"    {DIM}health={r.json()}{RESET}")


def cleanup():
    import shutil
    for d in (ROOT / "chroma_db_smoke",):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)


def main():
    print(f"\n{'=' * 60}")
    print(f"  DocBrain smoke test  ({ROOT})")
    print(f"{'=' * 60}")

    test_imports()
    test_tesseract()

    text_doc = test_extract_text_pdf()
    test_extract_image()

    clf_result = test_classifier_zero_shot(text_doc)
    test_classifier_loads_saved()
    doc_type = clf_result[1] if clf_result else None

    test_ner(text_doc, doc_type)

    emb_result = test_embedder(text_doc)
    emb, batch = emb_result if emb_result else (None, None)

    test_retriever(emb, batch)

    pipeline = test_pipeline()

    backend = test_qa_backend()
    if backend:
        test_qa_full(pipeline)

    test_redis()
    test_api()

    cleanup()

    print(f"\n{'=' * 60}")
    print("  Summary")
    print(f"{'=' * 60}")

    pass_count = sum(1 for _, s, _ in results if s == "pass")
    fail_count = sum(1 for _, s, _ in results if s == "fail")
    skip_count = sum(1 for _, s, _ in results if s == "skip")

    for name, status, info in results:
        marker = {"pass": PASS, "fail": FAIL, "skip": SKIP}[status]
        print(f"  {marker}  {name:<45} {DIM}{info}{RESET}")

    print(f"\n  {pass_count} passed, {fail_count} failed, {skip_count} skipped\n")
    return 1 if fail_count > 0 else 0


if __name__ == "__main__":
    sys.exit(main())