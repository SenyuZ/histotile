"""Model zoo: transfer-learning backbones + a small from-scratch CNN.

The project compares a CNN trained **from scratch** against **transfer learning**
(the rote-but-expected baseline), then uses ResNet18 as the locked workhorse for
the stain experiment. ``build_model`` returns ``(model, head)`` so the trainer can
build a head-only optimizer for staged fine-tuning, and ``gradcam_target_layer``
locates the last spatial conv block for each architecture.

Adapted from the author's ``solarsoil`` project.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

# name -> (constructor, default weights enum)
BACKBONES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
}


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """A compact 4-block CNN trained from scratch (the no-transfer baseline).

    ~1.3M params: four Conv-BN-ReLU-MaxPool blocks (3->32->64->128->256), global
    average pooling, dropout, and a linear head. Deliberately modest — its role is
    to show how much ImageNet transfer buys you on 100k tiles, not to win.
    """

    def __init__(self, num_classes: int = 9, in_ch: int = 3, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(in_ch, 32),
            _conv_block(32, 64),
            _conv_block(64, 128),
            _conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)


def _replace_head(model: nn.Module, num_classes: int) -> nn.Module:
    """Swap the final classification layer for ``num_classes`` and return it."""
    if hasattr(model, "fc") and isinstance(model.fc, nn.Linear):  # ResNet family / SmallCNN
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model.fc
    if hasattr(model, "classifier"):  # EfficientNet / MobileNet
        clf = model.classifier
        if isinstance(clf, nn.Sequential) and isinstance(clf[-1], nn.Linear):
            clf[-1] = nn.Linear(clf[-1].in_features, num_classes)
            return clf[-1]
        if isinstance(clf, nn.Linear):
            model.classifier = nn.Linear(clf.in_features, num_classes)
            return model.classifier
    raise ValueError("Unsupported backbone head; add handling in _replace_head().")


def build_model(backbone: str = "resnet18", num_classes: int = 9, pretrained: bool = True):
    """Construct a model with a fresh ``num_classes`` head.

    ``backbone="smallcnn"`` builds the from-scratch CNN (``pretrained`` ignored).
    Returns ``(model, head)`` where ``head`` is the new final module.
    """
    if backbone == "smallcnn":
        model = SmallCNN(num_classes=num_classes)
        return model, model.fc
    if backbone not in BACKBONES:
        raise KeyError(
            f"Unknown backbone {backbone!r}. Options: {['smallcnn', *BACKBONES]}"
        )
    ctor, weights = BACKBONES[backbone]
    model = ctor(weights=weights if pretrained else None)
    head = _replace_head(model, num_classes)
    return model, head


def split_parameters(model: nn.Module, head: nn.Module):
    """Return (head_params, backbone_params) for staged fine-tuning."""
    head_ids = {id(p) for p in head.parameters()}
    head_params = [p for p in model.parameters() if id(p) in head_ids]
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    return head_params, backbone_params


def set_trainable(params, trainable: bool) -> None:
    for p in params:
        p.requires_grad = trainable


def gradcam_target_layer(model: nn.Module, backbone: str) -> nn.Module:
    """Return the last spatial conv block, used as the Grad-CAM target layer."""
    if backbone == "smallcnn":
        return model.features[-1]
    if backbone.startswith("resnet"):
        return model.layer4[-1]
    if backbone.startswith("efficientnet") or backbone.startswith("mobilenet"):
        return model.features[-1]
    raise ValueError(f"No Grad-CAM target layer mapping for backbone {backbone!r}")
