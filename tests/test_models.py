import torch

from histotile.models.cnn import (
    SmallCNN,
    build_model,
    gradcam_target_layer,
    split_parameters,
)


def test_resnet18_forward_9class():
    model, _ = build_model("resnet18", num_classes=9, pretrained=False)
    out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 9)


def test_smallcnn_forward_9class():
    model, head = build_model("smallcnn", num_classes=9, pretrained=False)
    assert isinstance(model, SmallCNN)
    out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 9)


def test_efficientnet_forward():
    model, _ = build_model("efficientnet_b0", num_classes=9, pretrained=False)
    out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 9)


def test_split_parameters_partitions_all():
    model, head = build_model("resnet18", num_classes=9, pretrained=False)
    head_p, backbone_p = split_parameters(model, head)
    total = sum(p.numel() for p in model.parameters())
    assert sum(p.numel() for p in head_p) + sum(p.numel() for p in backbone_p) == total


def test_gradcam_target_layers_exist():
    for backbone in ("resnet18", "smallcnn", "efficientnet_b0"):
        model, _ = build_model(backbone, num_classes=9, pretrained=False)
        assert gradcam_target_layer(model, backbone) is not None
