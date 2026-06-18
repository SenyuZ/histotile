"""Stain normalisation (Macenko) and stain augmentation (HED) for H&E tiles.

**Important — this module is *not* in the training/eval hot path.** The stain
experiment loads pre-normalised vs NONORM tiles straight from the Zenodo releases
(see :mod:`histotile.data.datasets`), so per-tile normalisation never bottlenecks
MPS training. Macenko here is used only for (1) the before/after README figure and
(2) the interactive Streamlit toggle (v2). The HED augmenter is the *v2* stain
condition; it is defined here but not wired into v1 training.

Macenko normalisation: Macenko et al., ISBI 2009. HED augmentation: Tellez et al.,
Medical Image Analysis 2019.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def _as_rgb_array(img: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(img, np.ndarray):
        arr = img
    else:
        arr = np.asarray(img.convert("RGB"))
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


class MacenkoStainNormalizer:
    """Thin wrapper over ``torchstain``'s Macenko normaliser (numpy backend).

    Fit once on a reference tile, then call to map any tile onto the reference's
    stain profile::

        norm = MacenkoStainNormalizer().fit(reference_tile)
        out = norm(some_tile)        # PIL.Image -> PIL.Image
    """

    def __init__(self) -> None:
        import torchstain  # lazy: keeps the dep optional for non-stain code paths

        self._norm = torchstain.normalizers.MacenkoNormalizer(backend="numpy")
        self._fitted = False

    def fit(self, reference: Image.Image | np.ndarray) -> "MacenkoStainNormalizer":
        self._norm.fit(_as_rgb_array(reference))
        self._fitted = True
        return self

    def __call__(self, img: Image.Image | np.ndarray) -> Image.Image:
        if not self._fitted:
            raise RuntimeError("MacenkoStainNormalizer.fit(reference) must be called first.")
        arr = _as_rgb_array(img)
        # Macenko estimates stain vectors from stained tissue; on near-blank tiles
        # (e.g. the BACK class) it diverges (exp overflow -> black). Skip those.
        tissue_frac = float((arr.mean(axis=2) < 220).mean())
        if tissue_frac < 0.10:
            return Image.fromarray(arr)
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                result = self._norm.normalize(I=arr, stains=False)
        except Exception:
            return Image.fromarray(arr)
        norm = np.asarray(result[0] if isinstance(result, tuple) else result)
        if not np.isfinite(norm).all():  # degenerate output -> fall back to original
            return Image.fromarray(arr)
        return Image.fromarray(np.clip(norm, 0, 255).astype(np.uint8))


def hed_color_augment(
    img: Image.Image | np.ndarray, sigma: float = 0.05, rng: np.random.Generator | None = None
) -> Image.Image:
    """Random HED colour augmentation (Tellez et al. 2019) — the **v2** condition.

    Decomposes into haematoxylin/eosin/DAB space, perturbs each channel by a random
    gain ``~U(1-sigma, 1+sigma)`` and bias ``~U(-sigma, sigma)``, and recomposes.
    A label-preserving way to make a model robust to stain variation *without*
    normalisation. Not used in v1 training.
    """
    from skimage.color import hed2rgb, rgb2hed

    rng = rng or np.random.default_rng()
    rgb = _as_rgb_array(img).astype(np.float32) / 255.0
    hed = rgb2hed(rgb)
    gain = rng.uniform(1 - sigma, 1 + sigma, size=3).astype(np.float32)
    bias = rng.uniform(-sigma, sigma, size=3).astype(np.float32)
    hed = hed * gain + bias
    out = np.clip(hed2rgb(hed), 0, 1)
    return Image.fromarray((out * 255).astype(np.uint8))


def before_after_figure(
    tiles: list[Image.Image | np.ndarray],
    reference: Image.Image | np.ndarray,
    out_path: str | Path,
    titles: list[str] | None = None,
) -> Path:
    """Render a 2×N panel: raw tiles (top) vs Macenko-normalised (bottom).

    Visual proof that normalisation collapses inter-tile stain variation onto a
    common reference — the v1 stain figure for the README.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = MacenkoStainNormalizer().fit(reference)
    n = len(tiles)
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 4.8))
    if n == 1:
        axes = axes.reshape(2, 1)
    for j, tile in enumerate(tiles):
        raw = _as_rgb_array(tile)
        axes[0, j].imshow(raw)
        axes[1, j].imshow(np.asarray(norm(tile)))
        for i in range(2):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
        if titles and j < len(titles):
            axes[0, j].set_title(titles[j], fontsize=9)
    axes[0, 0].set_ylabel("raw", fontsize=11)
    axes[1, 0].set_ylabel("Macenko", fontsize=11)
    fig.suptitle("Stain normalisation — raw vs Macenko", fontsize=12)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
