"""Self-contained ResNet-18 implementation (no torchvision dependency).

Mirrors torchvision.models.resnet18 architecture (He et al., 2015) closely
enough to substitute for it.  Initialized from scratch with He init.

We keep this hand-rolled implementation because torchvision in this
environment is incompatible with the installed PyTorch nightly, while torch
itself works fine.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1,
                 downsample: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        return F.relu(out, inplace=True)


class ResNet18(nn.Module):
    """ResNet-18 for 64x64 inputs (CIFAR-vehicle multi-view dataset)."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        # Stem: smaller kernel for 64x64 inputs (vs 7x7 for ImageNet 224x224)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        # No initial maxpool to preserve resolution on 64x64 inputs
        self.layer1 = self._make_layer(64, 64, blocks=2, stride=1)
        self.layer2 = self._make_layer(64, 128, blocks=2, stride=2)
        self.layer3 = self._make_layer(128, 256, blocks=2, stride=2)
        self.layer4 = self._make_layer(256, 512, blocks=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _make_layer(self, in_planes: int, planes: int, blocks: int,
                    stride: int) -> nn.Sequential:
        downsample: Optional[nn.Module] = None
        if stride != 1 or in_planes != planes:
            downsample = nn.Sequential(
                conv1x1(in_planes, planes, stride),
                nn.BatchNorm2d(planes),
            )
        layers: List[nn.Module] = [
            BasicBlock(in_planes, planes, stride=stride, downsample=downsample)
        ]
        for _ in range(1, blocks):
            layers.append(BasicBlock(planes, planes))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x).flatten(1)
        return self.fc(x)


def make_resnet18(num_classes: int = 4, **_unused) -> nn.Module:
    """Compatibility shim that mirrors the torchvision-based factory in
    ``train.train_resnet18`` and the experiment driver."""
    return ResNet18(num_classes=num_classes)
