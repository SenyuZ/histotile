"""Download the NCT-CRC releases from Zenodo (record 1214456).

Three archives, each mapping to a role in the stain experiment:

* ``100k``   — NCT-CRC-HE-100K (Macenko-normalised)   → the *Macenko* training arm
* ``nonorm`` — NCT-CRC-HE-100K-NONORM (not normalised) → the *no-normalisation* arm
* ``7k``     — CRC-VAL-HE-7K (50 disjoint patients)    → the external test set

Files are streamed with a progress bar and unzipped into ``--out`` (default
``data/``). Already-extracted datasets are skipped. The archives are large
(~7–8 GB each); ``100k`` + ``nonorm`` + ``7k`` is ~16–18 GB on disk.

Run as a CLI::

    python -m histotile.data.fetch --dataset all --out data
    python -m histotile.data.fetch --dataset 7k          # smallest, good first test
"""
from __future__ import annotations

import argparse
import logging
import zipfile
from pathlib import Path

from ..utils import setup_logging

logger = logging.getLogger("histotile.fetch")

ZENODO_RECORD = "1214456"
_BASE = f"https://zenodo.org/records/{ZENODO_RECORD}/files"

# key -> (zip filename, extracted directory name)
DATASETS = {
    "100k": ("NCT-CRC-HE-100K.zip", "NCT-CRC-HE-100K"),
    "nonorm": ("NCT-CRC-HE-100K-NONORM.zip", "NCT-CRC-HE-100K-NONORM"),
    "7k": ("CRC-VAL-HE-7K.zip", "CRC-VAL-HE-7K"),
}


def _download(url: str, dest: Path, chunk: int = 1 << 20, max_retries: int = 8) -> None:
    """Stream ``url`` to ``dest`` with **resume + retry** (robust for slow Zenodo).

    Partial bytes are kept in a ``.part`` file; on a dropped connection we re-issue
    an HTTP ``Range`` request and append, so multi-hour downloads survive transient
    failures instead of restarting from zero. ``tqdm`` updates at most every 10s to
    keep unattended logs readable.
    """
    import time

    import requests
    from tqdm import tqdm

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    attempt = 0
    while True:
        existing = tmp.stat().st_size if tmp.exists() else 0
        headers = {"Range": f"bytes={existing}-"} if existing else {}
        try:
            with requests.get(url, stream=True, timeout=60, headers=headers) as r:
                if existing and r.status_code == 200:
                    existing = 0  # server ignored Range -> restart cleanly
                if r.status_code not in (200, 206):
                    r.raise_for_status()
                remaining = int(r.headers.get("content-length", 0))
                total = (existing + remaining) if remaining else None
                mode = "ab" if existing else "wb"
                with open(tmp, mode) as f, tqdm(
                    total=total, initial=existing, unit="B", unit_scale=True,
                    desc=dest.name, mininterval=10,
                ) as bar:
                    for block in r.iter_content(chunk_size=chunk):
                        f.write(block)
                        bar.update(len(block))
            break  # completed without exception
        except (requests.exceptions.RequestException, ConnectionError) as exc:
            attempt += 1
            if attempt > max_retries:
                raise
            wait = min(30, 2 ** attempt)
            logger.warning(
                "Download interrupted (%s) at %d bytes; retry %d/%d in %ds",
                exc, tmp.stat().st_size if tmp.exists() else 0, attempt, max_retries, wait,
            )
            time.sleep(wait)
    tmp.replace(dest)


def fetch_dataset(key: str, out: str | Path, keep_zip: bool = False) -> Path:
    """Download + unzip one dataset. Returns the extracted directory path."""
    if key not in DATASETS:
        raise KeyError(f"Unknown dataset {key!r}. Options: {list(DATASETS)}")
    zip_name, dir_name = DATASETS[key]
    out = Path(out)
    extracted = out / dir_name
    if extracted.is_dir() and any(extracted.iterdir()):
        logger.info("%s already present at %s — skipping", key, extracted)
        return extracted

    zip_path = out / zip_name
    if not zip_path.exists():
        url = f"{_BASE}/{zip_name}?download=1"
        logger.info("Downloading %s -> %s", url, zip_path)
        _download(url, zip_path)

    logger.info("Extracting %s", zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out)
    if not keep_zip:
        zip_path.unlink(missing_ok=True)
    logger.info("Ready: %s", extracted)
    return extracted


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    ap = argparse.ArgumentParser(
        description="Download NCT-CRC datasets from Zenodo.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--dataset", default="all", choices=[*DATASETS, "all"])
    ap.add_argument("--out", default="data", help="Destination directory.")
    ap.add_argument("--keep-zip", action="store_true", help="Keep the .zip after extracting.")
    args = ap.parse_args(argv)

    keys = list(DATASETS) if args.dataset == "all" else [args.dataset]
    for key in keys:
        fetch_dataset(key, args.out, keep_zip=args.keep_zip)


if __name__ == "__main__":
    main()
