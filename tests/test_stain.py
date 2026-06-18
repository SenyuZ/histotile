import numpy as np
import pytest
from PIL import Image

from histotile.preprocess.stain import hed_color_augment


def _synthetic_he_tile(size: int = 64, seed: int = 0) -> Image.Image:
    """A crude H&E-like tile: purple nuclei blobs on a pink background."""
    rng = np.random.default_rng(seed)
    arr = np.empty((size, size, 3), dtype=np.uint8)
    arr[..., 0] = 230  # pinkish background
    arr[..., 1] = 180
    arr[..., 2] = 210
    ys, xs = rng.integers(0, size, 40), rng.integers(0, size, 40)
    for y, x in zip(ys, xs):
        arr[max(0, y - 2):y + 2, max(0, x - 2):x + 2] = (120, 60, 150)  # purple nuclei
    return Image.fromarray(arr)


def test_hed_augment_shape_and_range():
    tile = _synthetic_he_tile()
    out = hed_color_augment(tile, sigma=0.05)
    assert isinstance(out, Image.Image)
    assert out.size == tile.size
    arr = np.asarray(out)
    assert arr.dtype == np.uint8
    assert arr.min() >= 0 and arr.max() <= 255


def test_macenko_normalizer_returns_valid_rgb():
    torchstain = pytest.importorskip("torchstain")  # noqa: F841
    from histotile.preprocess.stain import MacenkoStainNormalizer

    reference = _synthetic_he_tile(seed=1)
    norm = MacenkoStainNormalizer().fit(reference)
    out = norm(_synthetic_he_tile(seed=2))
    assert isinstance(out, Image.Image)
    assert out.mode == "RGB"
    assert np.asarray(out).dtype == np.uint8


def test_macenko_requires_fit():
    pytest.importorskip("torchstain")
    from histotile.preprocess.stain import MacenkoStainNormalizer

    with pytest.raises(RuntimeError):
        MacenkoStainNormalizer()(_synthetic_he_tile())


def test_macenko_passes_through_background_tile():
    """Near-blank BACK-like tiles must pass through unchanged (no exp-overflow black)."""
    pytest.importorskip("torchstain")
    from histotile.preprocess.stain import MacenkoStainNormalizer

    norm = MacenkoStainNormalizer().fit(_synthetic_he_tile(seed=1))
    blank = Image.fromarray(np.full((64, 64, 3), 245, dtype=np.uint8))  # ~white background
    out = np.asarray(norm(blank))
    assert np.array_equal(out, np.asarray(blank))  # unchanged, not blacked out
