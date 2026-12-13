"""Model factories for the built-in CNN and ImageNet-pretrained backbones."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

from cadica.models.cnn import CADICACNN

#: Supported backbones.
BACKBONES = ("cnn", "resnet18", "efficientnet_b0")

#: Parameter-name prefixes kept trainable when the backbone is frozen. The
#: classifier head is always trained; the last block is fine-tuned because the
#: cohort is tiny and full fine-tuning overfits within a few epochs.
_TRAINABLE_PREFIXES = {
    "resnet18": ("fc.", "layer4."),
    "efficientnet_b0": ("classifier.", "features.8."),
}


def build_model(
    backbone: str = "cnn",
    num_classes: int = 3,
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> nn.Module:
    """Build a classifier for the requested backbone.

    ``cnn`` is the original small network trained from scratch. The pretrained
    backbones use ImageNet weights; when ``freeze_backbone`` is set only the
    classifier and the final block receive gradients, which is the safer default
    for 42 patients.
    """
    if backbone == "cnn":
        return CADICACNN(num_classes=num_classes)

    if backbone == "resnet18":
        model = models.resnet18(
            weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif backbone == "efficientnet_b0":
        model = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        )
        model.classifier[-1] = nn.Linear(
            model.classifier[-1].in_features, num_classes
        )
    else:
        raise ValueError(f"backbone must be one of {BACKBONES}, got {backbone!r}")

    if freeze_backbone and pretrained:
        prefixes = _TRAINABLE_PREFIXES[backbone]
        for name, parameter in model.named_parameters():
            parameter.requires_grad = name.startswith(prefixes)

    return model
