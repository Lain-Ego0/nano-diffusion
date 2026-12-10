"""用于评估生成样本类别一致性的 CIFAR-10 分类器（ResNet-18，适配 32x32 输入）。"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def build_classifier(num_classes: int = 10) -> nn.Module:
    model = models.resnet18(weights=None, num_classes=num_classes)
    # CIFAR 图像只有 32x32，去掉 7x7 下采样和 maxpool，保留更多空间信息
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def load_classifier(path, device="cuda") -> tuple[nn.Module, float]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_classifier()
    model.load_state_dict(ckpt["model"])
    model.eval().to(device)
    return model, float(ckpt.get("acc", 0.0))
