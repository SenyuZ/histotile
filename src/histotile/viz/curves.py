"""Learning-curve figure — a training-hygiene plot, not a story plot.

A fine-tuned ResNet18 on 100k tiles converges fast and undramatically, so the
point of this figure is to *show training was stable and not overfitting*. Both
stain arms are drawn on shared axes: if the normalised arm converges faster or
more smoothly that is a small extra signal; if not, the curves still earn their
place by demonstrating that training was monitored.

Reads the per-epoch ``history.csv`` written inside the training loop (columns
``epoch, train_loss, val_loss, val_macro_f1, ...``), so no retraining is needed to
recover the plot.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# Stable colour per arm so loss/F1 panels read consistently.
_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]


def learning_curves(histories: dict[str, str | Path | pd.DataFrame], out_path: str | Path) -> Path:
    """Plot loss + val macro-F1 vs epoch for one or more arms on shared axes.

    ``histories`` maps an arm label to its ``history.csv`` path (or DataFrame).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, (arm, hist) in enumerate(histories.items()):
        df = hist if isinstance(hist, pd.DataFrame) else pd.read_csv(hist)
        color = _COLORS[i % len(_COLORS)]
        ax_loss.plot(df["epoch"], df["train_loss"], color=color, label=f"{arm} · train")
        ax_loss.plot(df["epoch"], df["val_loss"], color=color, linestyle="--", label=f"{arm} · val")
        if "val_macro_f1" in df:
            ax_f1.plot(df["epoch"], df["val_macro_f1"], color=color, marker="o", ms=3, label=arm)

    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("loss")
    ax_loss.set_title("Loss (train solid · val dashed)")
    ax_loss.legend(fontsize=8)
    ax_f1.set_xlabel("epoch")
    ax_f1.set_ylabel("val macro-F1")
    ax_f1.set_ylim(0, 1.02)
    ax_f1.set_title("Validation macro-F1")
    ax_f1.legend(fontsize=8)
    fig.suptitle("Training stability", fontsize=12)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
