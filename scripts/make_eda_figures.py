"""Generate the EDA + stain figures for the README from a release root.

Produces, under ``--out-dir`` (default ``reports/figures``):
* ``class_balance.png``  — tiles per class
* ``tile_montage.png``   — one sample tile per class, labelled
* ``stain_macenko.png``  — raw vs Macenko-normalised, across classes

Usage::

    python scripts/make_eda_figures.py --root data/CRC-VAL-HE-7K --kind external
    python scripts/make_eda_figures.py --root data/NCT-CRC-HE-100K --kind internal
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
from PIL import Image

from histotile.data.datasets import NCT_CRC_CLASSES
from histotile.data.manifest import build_manifest
from histotile.preprocess.stain import before_after_figure
from histotile.utils import setup_logging
from histotile.viz.eda import class_balance_figure, tile_montage

logger = logging.getLogger("histotile.figures")


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--root", required=True, help="Release dir (one subfolder per class).")
    ap.add_argument("--manifest", default=None, help="Manifest CSV (built if missing).")
    ap.add_argument("--kind", default="external", choices=["internal", "external"])
    ap.add_argument("--out-dir", default="reports/figures")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args(argv)

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    manifest = Path(args.manifest) if args.manifest else Path("manifests") / f"{root.name}.csv"
    if not manifest.exists():
        build_manifest(root, manifest, kind=args.kind, seed=args.seed)

    class_balance_figure(manifest, out_dir / "class_balance.png")
    logger.info("Wrote %s", out_dir / "class_balance.png")
    tile_montage(manifest, root, out_dir / "tile_montage.png", per_class=1, seed=args.seed)
    logger.info("Wrote %s", out_dir / "tile_montage.png")

    # Before/after stain figure: one reference tile + one sample per class.
    df = pd.read_csv(manifest)
    classes = [c for c in NCT_CRC_CLASSES if c in set(df["label"])]
    ref_row = df[df["label"] == "TUM"].sample(1, random_state=args.seed).iloc[0]
    reference = Image.open(root / ref_row["filepath"]).convert("RGB")
    samples, titles = [], []
    for cls in classes:
        row = df[df["label"] == cls].sample(1, random_state=args.seed).iloc[0]
        samples.append(Image.open(root / row["filepath"]).convert("RGB"))
        titles.append(cls)
    before_after_figure(samples, reference, out_dir / "stain_macenko.png", titles=titles)
    logger.info("Wrote %s", out_dir / "stain_macenko.png")


if __name__ == "__main__":
    main()
