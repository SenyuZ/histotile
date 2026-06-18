"""Build a dataset manifest CSV from an NCT-CRC release directory.

An NCT-CRC release extracts to one subfolder per class (``ADI/``, ``BACK/`` …),
each full of tiles. We scan it once into a CSV with paths **relative to the
release root**, never mutating the on-disk layout. Two manifest kinds:

* ``internal`` — the 100K release → a stratified train/val/test split.
* ``external`` — CRC-VAL-HE-7K → a single ``external`` split (held-out patients).

Patient-leakage note (recorded in :data:`PATIENT_LEAKAGE_NOTE`): the 100K release
does not expose reliable per-tile patient ids, so the internal split is **not
patient-disjoint** and its metrics are optimistic upper bounds. CRC-VAL-HE-7K is
the true held-out-patient test set. We extract a best-effort TCGA patient id where
the filename carries one, purely for documentation.

Run as a CLI::

    python -m histotile.data.manifest --data-root data/NCT-CRC-HE-100K \
        --out manifests/nct_crc_100k.csv --kind internal
    python -m histotile.data.manifest --data-root data/CRC-VAL-HE-7K \
        --out manifests/crc_val_7k.csv --kind external
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ..utils import setup_logging
from .datasets import IMAGE_EXTS, NCT_CRC_CLASSES

logger = logging.getLogger("histotile.manifest")

PATIENT_LEAKAGE_NOTE = (
    "The NCT-CRC-HE-100K release is not cleanly splittable by patient, so this "
    "internal train/val/test split has patient overlap and internal metrics are "
    "optimistic upper bounds. CRC-VAL-HE-7K (50 disjoint patients) is the true "
    "held-out-patient test set."
)

# TCGA barcodes embedded in some NCT-CRC filenames, e.g. TUM-TCGA-CVATFAAA.tif
_TCGA_RE = re.compile(r"TCGA-([A-Z0-9]{2}-[A-Z0-9]{4})", re.IGNORECASE)


def _patient_id(filename: str) -> str | None:
    m = _TCGA_RE.search(filename)
    return m.group(1).upper() if m else None


def scan_images(data_root: str | Path) -> pd.DataFrame:
    """Scan ``data_root`` (one subfolder per class) into a manifest frame.

    Paths are stored relative to ``data_root`` so the manifest is portable and can
    be read against either the normalised or NONORM release of the same images.
    """
    data_root = Path(data_root)
    if not data_root.is_dir():
        raise FileNotFoundError(f"data_root not found: {data_root}")

    rows: list[dict] = []
    for class_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        label = class_dir.name
        if label not in NCT_CRC_CLASSES:
            logger.warning("Skipping unrecognised class folder %r", label)
            continue
        for img in sorted(class_dir.iterdir()):
            if not (img.is_file() and img.suffix.lower() in IMAGE_EXTS):
                continue
            rel = img.relative_to(data_root).as_posix()
            rows.append(
                {
                    "id": hashlib.md5(rel.encode()).hexdigest()[:12],
                    "filepath": rel,
                    "label": label,
                    "patient": _patient_id(img.name),
                }
            )
    if not rows:
        raise RuntimeError(f"No images found under {data_root}")
    df = pd.DataFrame(rows)
    n_pat = df["patient"].notna().sum()
    logger.info(
        "Scanned %d tiles across %d classes (%d with a parseable patient id)",
        len(df), df["label"].nunique(), n_pat,
    )
    return df


def assign_internal_splits(
    df: pd.DataFrame, val_size: float, test_size: float, seed: int
) -> pd.DataFrame:
    """Add a stratified (by label) train/val/test ``split`` column.

    This split is **tile-level and stratified by class — deliberately NOT
    patient-disjoint.** The 100K release does not expose reliable per-tile patient
    ids (``df['patient']`` is mostly null), so a clean patient-wise split is not
    possible here. This is the split the leakage caveat refers to: internal metrics
    from it are optimistic upper bounds. The honest, patient-disjoint generalisation
    measure comes from evaluating on CRC-VAL-HE-7K (50 disjoint patients), which is
    why that external set — not this split — carries the headline claim.
    """
    if not 0 < val_size + test_size < 1:
        raise ValueError("val_size + test_size must be in (0, 1)")
    df = df.reset_index(drop=True)
    strat = df["label"]
    train_idx, tmp_idx = train_test_split(
        df.index, test_size=val_size + test_size, random_state=seed, stratify=strat
    )
    rel_test = test_size / (val_size + test_size)
    val_idx, test_idx = train_test_split(
        tmp_idx, test_size=rel_test, random_state=seed, stratify=strat.loc[tmp_idx]
    )
    df["split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"
    return df


def build_manifest(
    data_root: str | Path,
    out_csv: str | Path,
    kind: str = "internal",
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 123,
) -> pd.DataFrame:
    """Scan, split and write a manifest CSV. Returns the DataFrame."""
    df = scan_images(data_root)
    if kind == "internal":
        df = assign_internal_splits(df, val_size, test_size, seed)
    elif kind == "external":
        df["split"] = "external"
        logger.info("External manifest — all %d tiles in split='external'", len(df))
    else:
        raise ValueError(f"kind must be 'internal' or 'external', got {kind!r}")

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    counts = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    logger.info("Wrote %s\n%s", out_csv, counts.to_string())
    if kind == "internal":
        logger.warning("LEAKAGE NOTE: %s", PATIENT_LEAKAGE_NOTE)
    return df


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    ap = argparse.ArgumentParser(
        description="Build a manifest CSV from an NCT-CRC release directory.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--data-root", required=True, help="Release dir (one subfolder per class).")
    ap.add_argument("--out", required=True, help="Output manifest CSV path.")
    ap.add_argument("--kind", default="internal", choices=["internal", "external"])
    ap.add_argument("--val-size", type=float, default=0.15)
    ap.add_argument("--test-size", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args(argv)

    build_manifest(
        data_root=args.data_root,
        out_csv=args.out,
        kind=args.kind,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
