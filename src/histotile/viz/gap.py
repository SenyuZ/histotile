"""The centrepiece figure: held-out-patient generalisation, no-norm vs Macenko.

For each stain arm it draws two bars — the arm's **in-domain** held-out test (a
reference ceiling, in the arm's own stain domain) and its score on the **external**
CRC-VAL-HE-7K set (normalised, 50 disjoint patients). The external bars are the
clean cross-arm comparison and are emphasised; the in-domain bars are context only.

The story: training on Macenko-normalised tiles vs raw tiles, judged on unseen
patients. The no-norm arm additionally carries a realistic train-raw / test-
normalised domain-shift penalty on the external set — noted in the caption, not the
chart (its in-domain bar is in the NONORM domain and is not cross-comparable).
"""
from __future__ import annotations

from pathlib import Path


def gap_chart(
    results: dict[str, dict[str, float]],
    out_path: str | Path,
    metric_name: str = "balanced accuracy",
) -> Path:
    """Grouped in-domain/external bars per arm, external emphasised.

    ``results`` maps an arm label to ``{"internal": value, "external": value}``,
    where ``internal`` is the arm's own in-domain held-out test and ``external`` is
    CRC-VAL-HE-7K.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    arms = list(results)
    internal = [results[a]["internal"] for a in arms]
    external = [results[a]["external"] for a in arms]

    x = np.arange(len(arms))
    w = 0.36
    fig, ax = plt.subplots(figsize=(1.8 * len(arms) + 3, 4.8))
    # In-domain bars are de-emphasised (context); external bars carry the comparison.
    b1 = ax.bar(x - w / 2, internal, w, label="in-domain test (reference)",
                color="#4C72B0", alpha=0.45)
    b2 = ax.bar(x + w / 2, external, w,
                label="external · CRC-VAL-HE-7K (held-out patients)", color="#DD8452")

    ax.bar_label(b1, fmt="%.3f", fontsize=8, padding=2, color="#666")
    ax.bar_label(b2, fmt="%.3f", fontsize=9, padding=2, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(arms)
    ax.set_ylabel(metric_name)
    ax.set_ylim(0, 1.08)
    ax.set_title(f"Held-out-patient generalisation ({metric_name})")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
