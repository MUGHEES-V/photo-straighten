"""The two networks, in PyTorch, for training and export. The command line does not import this file.

Both end in a head of 101 scores, one for each angle bin of bins.py.
"""
from __future__ import annotations

import torch
from torch import nn

from .bins import BINS


class DinoAngle(nn.Module):
    """DINOv2 backbone, then a linear head on the class token joined with the mean of the patch tokens."""

    def __init__(self, name: str | None = "facebook/dinov2-small", tiny: bool = False):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model
        if tiny:        # a few thousand weights, unpretrained, for tests
            cfg = Dinov2Config(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, patch_size=14, image_size=196)
            self.backbone = Dinov2Model(cfg)
        else:
            self.backbone = Dinov2Model.from_pretrained(name)
        d = self.backbone.config.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, len(BINS)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(pixel_values=x).last_hidden_state
        return self.head(torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=1))


class CnnAngle(nn.Module):
    """A torchvision ResNet-18 (or MobileNetV3) with its last layer replaced by the 101 bins."""

    def __init__(self, arch: str = "resnet18", pretrained: bool = True):
        super().__init__()
        import torchvision
        if arch == "resnet18":
            net = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
            net.fc = nn.Linear(net.fc.in_features, len(BINS))
        elif arch == "mobilenet_v3_small":
            net = torchvision.models.mobilenet_v3_small(weights="IMAGENET1K_V1" if pretrained else None)
            net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, len(BINS))
        else:
            raise ValueError(arch)
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build(kind: str, pretrained: bool = True, tiny: bool = False) -> nn.Module:
    if kind == "vit":
        return DinoAngle(tiny=tiny)
    if kind == "cnn":
        return CnnAngle("resnet18", pretrained and not tiny)
    raise ValueError(kind)
