"""Train a tile classifier (config-driven).

Two-stage transfer learning (freeze backbone → train head; then unfreeze and
fine-tune), the same pattern as ``solarsoil``. For the from-scratch ``smallcnn``
set ``unfreeze_after: 0`` so all parameters train from epoch 0.

Key project-specific knobs:
* ``train_root`` — the release directory training/val tiles are read from
  (NONORM vs normalised 100K). This is the *only* difference between the two
  stain arms; the reported test domain is fixed to normalised at evaluation time.
* ``subset_per_class`` — cap training tiles per class (the 20–30k-subset
  architecture comparison), so MPS full-data compute is spent only on the stain
  sweep.

Example::

    python -m histotile.train --config configs/resnet18_macenko.yaml
    python -m histotile.train --config configs/resnet18_macenko.yaml --epochs 1 --max-steps 5
"""
from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from . import metrics as M
from .data.datasets import NCT_CRC_CLASSES, make_dataloaders
from .data.manifest import build_manifest
from .engine import amp_enabled, load_checkpoint, run_inference, save_checkpoint, train_one_epoch
from .models.cnn import build_model, set_trainable, split_parameters
from .utils import count_parameters, get_device, load_config, save_json, set_seed, setup_logging

logger = logging.getLogger("histotile.train")


def _build_optimizer(params, lr: float, weight_decay: float):
    return optim.Adam(params, lr=lr, weight_decay=weight_decay)


def _subset_train(df: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """Downsample the train split to ``per_class`` tiles/class; keep val/test whole.

    Iterates groups rather than ``groupby.apply`` — pandas 2.2 drops the grouping
    column from ``apply`` output, which would NaN-out ``label`` after the concat.
    """
    train = df[df["split"] == "train"]
    rest = df[df["split"] != "train"]
    parts = [
        g.sample(min(per_class, len(g)), random_state=seed)
        for _, g in train.groupby("label")
    ]
    sampled = pd.concat(parts)
    out = pd.concat([sampled, rest]).reset_index(drop=True)
    logger.info("Subset train to %d tiles/class -> %d train rows", per_class, len(sampled))
    return out


def train(cfg: dict) -> dict:
    set_seed(int(cfg.get("seed", 123)))
    device = get_device(cfg.get("device", "auto"))
    out_dir = Path(cfg.get("out_dir", "artifacts/run"))
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = cfg.get("run_name", out_dir.name)
    train_root = cfg["train_root"]
    class_names = cfg.get("class_names", NCT_CRC_CLASSES)
    logger.info("Device: %s | run: %s | train_root: %s", device, run_name, train_root)

    # Ensure the internal manifest exists (build it from train_root if missing).
    manifest_path = Path(cfg["manifest"])
    if not manifest_path.exists():
        logger.info("Manifest %s missing — building internal split from %s",
                    manifest_path, train_root)
        build_manifest(train_root, manifest_path, kind="internal", seed=int(cfg.get("seed", 123)))

    manifest: str | pd.DataFrame = str(manifest_path)
    if cfg.get("subset_per_class"):
        manifest = _subset_train(
            pd.read_csv(manifest_path), int(cfg["subset_per_class"]), int(cfg.get("seed", 123))
        )

    data = make_dataloaders(
        manifest=manifest,
        root=train_root,
        class_names=class_names,
        img_size=int(cfg.get("img_size", 224)),
        batch_size=int(cfg.get("batch_size", 64)),
        num_workers=int(cfg.get("num_workers", 4)),
        augment=bool(cfg.get("augment", True)),
        pin_memory=(device.type == "cuda"),
    )
    class_names = data["class_names"]
    logger.info("Classes %s | train counts %s",
                class_names, dict(zip(class_names, data["class_counts"])))

    model, head = build_model(
        cfg.get("backbone", "resnet18"), len(class_names), cfg.get("pretrained", True)
    )
    model.to(device)
    head_params, backbone_params = split_parameters(model, head)

    weight = data["class_weights"].to(device) if cfg.get("use_class_weights", True) else None
    criterion = nn.CrossEntropyLoss(weight=weight)

    # ---- Stage 1: feature extraction (frozen backbone) ----
    set_trainable(backbone_params, False)
    set_trainable(head_params, True)
    optimizer = _build_optimizer(
        head_params, float(cfg.get("lr_head", 1e-4)), float(cfg.get("weight_decay", 0.0))
    )
    scheduler = optim.lr_scheduler.StepLR(
        optimizer, step_size=int(cfg.get("step_size", 7)), gamma=float(cfg.get("gamma", 0.1))
    )
    logger.info("Params trainable/total: %s/%s", *count_parameters(model))

    use_amp = amp_enabled(device)
    scaler = torch.amp.GradScaler() if use_amp else None

    epochs = int(cfg.get("epochs", 12))
    unfreeze_after = int(cfg.get("unfreeze_after", 3))
    patience = int(cfg.get("patience", 4))
    max_steps = cfg.get("max_steps")

    history: list[dict] = []
    best_val = float("inf")
    wait = 0
    best_path, last_path = out_dir / "best.pth", out_dir / "last.pth"

    for epoch in range(epochs):
        if epoch == unfreeze_after and unfreeze_after < epochs:
            logger.info("Unfreezing backbone for full fine-tuning")
            set_trainable(backbone_params, True)
            optimizer = _build_optimizer(
                model.parameters(),
                float(cfg.get("lr_finetune", 5e-5)),
                float(cfg.get("weight_decay", 0.0)),
            )
            scheduler = optim.lr_scheduler.StepLR(
                optimizer, step_size=int(cfg.get("step_size", 7)), gamma=float(cfg.get("gamma", 0.1))
            )

        tr_loss, tr_y, tr_p = train_one_epoch(
            model, data["loaders"]["train"], criterion, optimizer, device,
            scaler=scaler, use_amp=use_amp, max_steps=max_steps,
        )
        tr_m = M.compute_metrics(tr_y, tr_p, class_names)

        val_loader = data["loaders"].get("val", data["loaders"]["train"])
        va_y, va_p, va_prob = run_inference(model, val_loader, device, max_steps=max_steps)
        va_m = M.compute_metrics(va_y, va_p, class_names, y_prob=va_prob)
        with torch.no_grad():
            va_loss = _val_loss(model, val_loader, criterion, device, max_steps)
        scheduler.step()

        row = {
            "epoch": epoch + 1,
            "train_loss": tr_loss, "train_bal_acc": tr_m["balanced_accuracy"],
            "train_macro_f1": tr_m["macro_f1"],
            "val_loss": va_loss, "val_bal_acc": va_m["balanced_accuracy"],
            "val_macro_f1": va_m["macro_f1"], "val_macro_auc": va_m["macro_auc"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        logger.info(
            "[%02d/%d] train L %.4f bal_acc %.3f | val L %.4f bal_acc %.3f macro_f1 %.3f",
            epoch + 1, epochs, tr_loss, tr_m["balanced_accuracy"],
            va_loss, va_m["balanced_accuracy"], va_m["macro_f1"],
        )

        bundle = {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "backbone": cfg.get("backbone", "resnet18"),
            "img_size": int(cfg.get("img_size", 224)),
            "run_name": run_name,
            "epoch": epoch + 1,
        }
        save_checkpoint(bundle, last_path)
        if va_loss < best_val:
            best_val, wait = va_loss, 0
            save_checkpoint(bundle, best_path)
            logger.info("  ✓ new best (val_loss=%.4f)", best_val)
        else:
            wait += 1
            if wait >= patience:
                logger.info("Early stopping at epoch %d", epoch + 1)
                break

    best = load_checkpoint(best_path, map_location=device)
    save_checkpoint(best, out_dir / "model.pth")
    save_json(
        {"config": {k: v for k, v in cfg.items() if not k.startswith("_")},
         "best_val_loss": best_val, "history": history},
        out_dir / "history.json",
    )
    _write_history_csv(history, out_dir / "history.csv")
    logger.info("Done. Best val loss %.4f. Final model: %s", best_val, out_dir / "model.pth")
    return {"best_val_loss": best_val, "history": history, "out_dir": str(out_dir)}


@torch.no_grad()
def _val_loss(model, loader, criterion, device, max_steps=None) -> float:
    model.eval()
    total, seen = 0.0, 0
    for i, (xb, yb) in enumerate(loader):
        if max_steps is not None and i >= max_steps:
            break
        xb, yb = xb.to(device), yb.to(device)
        total += criterion(model(xb), yb).item() * xb.size(0)
        seen += xb.size(0)
    return total / max(seen, 1)


def _write_history_csv(history: list[dict], path: Path) -> None:
    if not history:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    ap = argparse.ArgumentParser(
        description="Train an NCT-CRC tile classifier.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="Cap batches/epoch (smoke test).")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--subset-per-class", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    for key, val in (
        ("epochs", args.epochs), ("max_steps", args.max_steps),
        ("batch_size", args.batch_size), ("num_workers", args.num_workers),
        ("subset_per_class", args.subset_per_class),
        ("device", args.device), ("out_dir", args.out_dir),
    ):
        if val is not None:
            cfg[key] = val
    train(cfg)


if __name__ == "__main__":
    main()
