import base64
import logging
from pathlib import Path

from datasets import load_dataset
from PIL import Image

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2] / "data" / "sample_docs"

CONTRACTS_REPO = "dvgodoy/CUAD_v1_Contract_Understanding_PDF"
RVL_REPO = "dvgodoy/rvl_cdip_mini"

TARGETS = {
    "contracts": ("contracts", 15),
    "invoice": ("invoices_scanned", 10),
    "memo": ("memos", 5),
    "scientific_report": ("reports", 5),
}


def _ensure_dirs():
    for _, (sub, _) in TARGETS.items():
        (ROOT / sub).mkdir(parents=True, exist_ok=True)


def fetch_contracts(n: int):
    out = ROOT / "contracts"
    existing = list(out.glob("*.pdf"))
    if len(existing) >= n:
        log.info("contracts: %d already present, skipping", len(existing))
        return

    log.info("loading %s", CONTRACTS_REPO)
    ds = load_dataset(CONTRACTS_REPO, split="train")
    log.info("contracts dataset: %d rows, taking %d", len(ds), n)

    saved = 0
    for row in ds:
        if saved >= n:
            break
        target = out / row["file_name"]
        if target.exists():
            saved += 1
            continue
        target.write_bytes(base64.b64decode(row["pdf_bytes_base64"]))
        saved += 1
        log.info("  [%d/%d] %s", saved, n, row["file_name"])


def fetch_rvl_class(category: str, subdir: str, n: int):
    out = ROOT / subdir
    existing = list(out.glob("*.png"))
    if len(existing) >= n:
        log.info("%s: %d already present, skipping", subdir, len(existing))
        return

    log.info("loading %s for category=%s", RVL_REPO, category)
    ds = load_dataset(RVL_REPO, split="train")
    log.info("scanning %d rows", len(ds))

    wanted = {category, category.replace("_", " ")}
    saved = len(existing)
    for row in ds:
        if saved >= n:
            break
        if row.get("category") not in wanted:
            continue
        img: Image.Image = row["image"]
        path = out / f"{subdir}_{saved:03d}.png"
        if not path.exists():
            img.convert("RGB").save(path)
        saved += 1
        log.info("  [%d/%d] %s", saved, n, path.name)

    if saved < n:
        log.warning("%s: only found %d/%d samples", subdir, saved, n)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    _ensure_dirs()

    contracts_n = TARGETS["contracts"][1]
    fetch_contracts(contracts_n)

    for category, (subdir, n) in TARGETS.items():
        if category == "contracts":
            continue
        fetch_rvl_class(category, subdir, n)

    log.info("done. samples ready in %s", ROOT)


if __name__ == "__main__":
    main()
