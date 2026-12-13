"""Tests for task labels and backbone construction."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from cadica.config import class_names_for, label_for  # noqa: E402
from cadica.models.backbones import build_model  # noqa: E402


def test_binary_labels_collapse_the_non_obstructive_classes() -> None:
    assert label_for("<20%", "binary") == 0
    assert label_for("20-50%", "binary") == 0
    assert label_for(">70%", "binary") == 1


def test_three_class_labels_are_preserved() -> None:
    assert label_for("<20%", "3class") == 0
    assert label_for("20-50%", "3class") == 1
    assert label_for(">70%", "3class") == 2


def test_unknown_task_is_rejected() -> None:
    with pytest.raises(ValueError):
        class_names_for("ordinal")
    with pytest.raises(ValueError):
        label_for(">70%", "ordinal")


def test_resnet18_freezes_all_but_the_last_block() -> None:
    model = build_model("resnet18", num_classes=2, pretrained=False)
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}

    # pretrained=False disables the freezing path, so everything is trainable.
    assert trainable

    model = build_model(
        "resnet18", num_classes=2, pretrained=True, freeze_backbone=True
    )
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert trainable
    assert all(name.startswith(("fc.", "layer4.")) for name in trainable)


def test_backbone_output_shape() -> None:
    model = build_model("cnn", num_classes=2, pretrained=True)
    logits = model(torch.zeros(2, 3, 64, 64))
    assert logits.shape == (2, 2)


def test_unknown_backbone_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_model("vgg16", num_classes=3)
