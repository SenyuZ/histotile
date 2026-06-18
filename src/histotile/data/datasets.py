"""Torch datasets, transforms and dataloaders driven by a manifest CSV.

The manifest stores each tile's path **relative to a release root** (e.g.
``ADI/ADI-TCGA-ABC.tif``). Because NCT-CRC-HE-100K and its NONORM twin share
identical filenames, one manifest can be read against *either* root by swapping
``root`` — this is exactly what powers the fixed-test-domain stain experiment
(train on the NONORM root, evaluate on the normalised root).

v1 augmentation is **geometric only** (flips + 90° rotations, which are valid for
tissue) with **no colour jitter**, so that stain handling is the *only* colour
variable in the experiment. HED colour augmentation arrives as an explicit v2
condition in :mod:`histotile.preprocess.stain`.

Adapted from the author's ``solarsoil`` project.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset

# Fixed NCT-CRC class ordering — keeps label indices stable across runs and arms.
NCT_CRC_CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
NCT_CRC_CLASS_DESCRIPTIONS = {
    "ADI": "adipose tissue",
    "BACK": "background (no tissue)",
    "DEB": "debris",
    "LYM": "lymphocytes",
    "MUC": "mucus",
    "MUS": "smooth muscle",
    "NORM": "normal colon mucosa",
    "STR": "cancer-associated stroma",
    "TUM": "colorectal adenocarcinoma epithelium (tumour)",
}

IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _to_rgb(img: Image.Image) -> Image.Image:
    """Guarantee 3-channel RGB (picklable; lambdas break num_workers on macOS)."""
    return img.convert("RGB")


def build_transforms(img_size: int = 224, train: bool = True, augment: bool = True):
    """Return a torchvision transform pipeline.

    Training (when ``augment``) adds geometric augmentation only — horizontal +
    vertical flips and a random 90°-multiple rotation, all label-preserving for
    H&E tiles. **No colour jitter**, to keep the stain comparison clean.
    """
    from torchvision import transforms

    steps = [_to_rgb, transforms.Resize((img_size, img_size))]
    if train and augment:
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomChoice(
                [transforms.RandomRotation((a, a)) for a in (0, 90, 180, 270)]
            ),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)


class ManifestDataset(Dataset):
    """Reads images for one split from a manifest, joined against ``root``."""

    def __init__(
        self,
        manifest: str | Path | pd.DataFrame,
        split: str,
        class_names: list[str],
        root: str | Path,
        img_size: int = 224,
        train: bool = False,
        augment: bool = True,
    ) -> None:
        df = manifest if isinstance(manifest, pd.DataFrame) else pd.read_csv(manifest)
        self.df = df[df["split"] == split].reset_index(drop=True)
        if len(self.df) == 0:
            raise ValueError(f"No rows for split={split!r} in manifest")
        self.class_names = list(class_names)
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}
        unknown = set(self.df["label"]) - set(self.class_to_idx)
        if unknown:
            raise ValueError(f"Manifest labels {unknown} not in class_names {self.class_names}")
        self.root = Path(root)
        self.transform = build_transforms(img_size, train=train, augment=augment)

    def __len__(self) -> int:
        return len(self.df)

    def targets(self) -> list[int]:
        return [self.class_to_idx[l] for l in self.df["label"]]

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        with Image.open(self.root / row["filepath"]) as img:
            x = self.transform(img)
        y = self.class_to_idx[row["label"]]
        return x, y


def class_weights(counts: np.ndarray):
    """Inverse-frequency class weights, normalised to sum to 1."""
    import torch

    counts = np.asarray(counts, dtype=np.float64)
    w = 1.0 / np.clip(counts, 1, None)
    w = w / w.sum()
    return torch.tensor(w, dtype=torch.float32)


def make_dataloaders(
    manifest: str | Path | pd.DataFrame,
    root: str | Path,
    class_names: list[str] | None = None,
    img_size: int = 224,
    batch_size: int = 64,
    num_workers: int = 4,
    augment: bool = True,
    pin_memory: bool = False,
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> dict:
    """Build dataloaders (for the splits present) + metadata from a manifest CSV.

    ``manifest`` may be a CSV path or an in-memory DataFrame (the trainer passes a
    stratified subset for the subset-based architecture comparison). ``root`` is
    the release directory the manifest paths are relative to. Returns a dict with
    ``loaders``, ``class_names``, ``class_counts`` (train) and ``class_weights``.
    """
    df = manifest if isinstance(manifest, pd.DataFrame) else pd.read_csv(manifest)
    class_names = list(class_names) if class_names is not None else NCT_CRC_CLASSES

    loaders: dict[str, DataLoader] = {}
    for split in splits:
        if split not in set(df["split"]):
            continue
        ds = ManifestDataset(
            df,
            split=split,
            class_names=class_names,
            root=root,
            img_size=img_size,
            train=(split == "train"),
            augment=augment and split == "train",
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
        )

    train_df = df[df["split"] == "train"]
    counts = np.array([(train_df["label"] == c).sum() for c in class_names])
    return {
        "loaders": loaders,
        "class_names": class_names,
        "class_counts": counts,
        "class_weights": class_weights(counts) if counts.sum() > 0 else None,
    }
