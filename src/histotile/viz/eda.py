"""Exploratory data-analysis figures: class balance + sample-tile montage.

Both read a manifest CSV (the montage also needs the release ``root`` to load
pixels). These are the first README figures — they show the reviewer the data
before any modelling.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..data.datasets import NCT_CRC_CLASS_DESCRIPTIONS, NCT_CRC_CLASSES


def class_balance_figure(manifest: str | Path, out_path: str | Path, by_split: bool = True) -> Path:
    """Bar chart of tile counts per class (optionally split-stacked)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(manifest)
    classes = [c for c in NCT_CRC_CLASSES if c in set(df["label"])]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    if by_split and df["split"].nunique() > 1:
        order = [s for s in ("train", "val", "test", "external") if s in set(df["split"])]
        counts = (
            df.groupby(["label", "split"]).size().unstack(fill_value=0).reindex(classes)[order]
        )
        counts.plot(kind="bar", stacked=True, ax=ax)
        ax.legend(title="split")
    else:
        counts = df["label"].value_counts().reindex(classes)
        ax.bar(counts.index, counts.values)
    ax.set_xlabel("class")
    ax.set_ylabel("tiles")
    ax.set_title(f"NCT-CRC class balance (n={len(df):,})")
    plt.setp(ax.get_xticklabels(), rotation=0)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def tile_montage(
    manifest: str | Path,
    root: str | Path,
    out_path: str | Path,
    per_class: int = 1,
    seed: int = 123,
) -> Path:
    """Montage of ``per_class`` sample tile(s) per class, labelled with descriptions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    df = pd.read_csv(manifest)
    root = Path(root)
    classes = [c for c in NCT_CRC_CLASSES if c in set(df["label"])]
    ncols = len(classes)
    nrows = per_class

    fig, axes = plt.subplots(nrows, ncols, figsize=(1.6 * ncols, 1.9 * nrows + 0.5))
    import numpy as np

    axes = np.atleast_2d(axes)
    if axes.shape != (nrows, ncols):
        axes = axes.reshape(nrows, ncols)
    for j, cls in enumerate(classes):
        sample = df[df["label"] == cls].sample(per_class, random_state=seed)
        for i, (_, row) in enumerate(sample.iterrows()):
            with Image.open(root / row["filepath"]) as im:
                axes[i, j].imshow(im.convert("RGB"))
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            if i == 0:
                import textwrap

                desc = textwrap.fill(NCT_CRC_CLASS_DESCRIPTIONS.get(cls, ""), width=14)
                axes[i, j].set_title(f"{cls}\n{desc}", fontsize=7.5, linespacing=0.95)
    fig.suptitle("NCT-CRC sample tiles by tissue class", fontsize=12)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
