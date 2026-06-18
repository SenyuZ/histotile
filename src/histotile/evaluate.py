"""Evaluate a trained model bundle on a manifest split + image root.

The ``--root`` is explicit and matters: to keep the stain experiment confound-free
we evaluate **both** arms on the *normalised* domain. So a NONORM-trained model is
still pointed at the normalised 100K root for its internal test, and at the
normalised CRC-VAL-HE-7K root for the external test. The no-normalisation arm thus
carries a (realistic, deployment-honest) test-time domain-shift penalty.

Reports balanced accuracy + macro-F1 + macro-OVR-AUC (the headline metrics) and
writes metrics JSON + confusion-matrix PNGs.

Example::

    # internal test (normalised 100K)
    python -m histotile.evaluate --model artifacts/resnet18_macenko/model.pth \
        --manifest manifests/nct_crc_100k.csv --root data/NCT-CRC-HE-100K --split test
    # external test (normalised 7K, held-out patients)
    python -m histotile.evaluate --model artifacts/resnet18_macenko/model.pth \
        --manifest manifests/crc_val_7k.csv --root data/CRC-VAL-HE-7K --split external
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from . import metrics as M
from .data.datasets import make_dataloaders
from .engine import load_checkpoint, run_inference
from .models.cnn import build_model
from .utils import get_device, save_json, setup_logging

logger = logging.getLogger("histotile.evaluate")


def evaluate_bundle(
    model_path: str | Path,
    manifest: str | Path,
    root: str | Path,
    split: str = "test",
    batch_size: int = 64,
    num_workers: int = 4,
    device_pref: str = "auto",
    out_dir: str | Path | None = None,
    tag: str | None = None,
    max_steps: int | None = None,
) -> dict:
    device = get_device(device_pref)
    bundle = load_checkpoint(model_path, map_location=device)
    class_names = bundle["class_names"]

    model, _ = build_model(bundle["backbone"], len(class_names), pretrained=False)
    model.load_state_dict(bundle["model_state_dict"])
    model.to(device)

    data = make_dataloaders(
        manifest=manifest,
        root=root,
        class_names=class_names,
        img_size=bundle["img_size"],
        batch_size=batch_size,
        num_workers=num_workers,
        augment=False,
        pin_memory=(device.type == "cuda"),
        splits=(split,),
    )
    if split not in data["loaders"]:
        raise ValueError(f"Split {split!r} not in manifest (have {list(data['loaders'])})")

    y_true, y_pred, y_prob = run_inference(model, data["loaders"][split], device, max_steps=max_steps)
    results = M.compute_metrics(y_true, y_pred, class_names, y_prob=y_prob)
    title = tag or f"{bundle.get('run_name', 'model')} / {split}"
    print(M.format_metrics(results, title=title))

    out_dir = Path(out_dir) if out_dir else Path(model_path).parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = tag or split
    save_json(results, out_dir / f"metrics_{suffix}.json")
    M.plot_confusion_matrix(y_true, y_pred, class_names, out_dir / f"confusion_{suffix}.png")
    M.plot_confusion_matrix(
        y_true, y_pred, class_names, out_dir / f"confusion_{suffix}_norm.png", normalize=True
    )
    logger.info("Wrote metrics + confusion matrices to %s", out_dir)
    return results


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    ap = argparse.ArgumentParser(
        description="Evaluate a trained model on a manifest split.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--model", required=True, help="Path to model.pth / best.pth bundle.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", required=True, help="Image release root the manifest is relative to.")
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", default=None, help="Label for output files (e.g. internal/external).")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args(argv)

    evaluate_bundle(
        model_path=args.model,
        manifest=args.manifest,
        root=args.root,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device_pref=args.device,
        out_dir=args.out_dir,
        tag=args.tag,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
