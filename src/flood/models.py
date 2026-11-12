"""Constructores de modelos y benchmark de latencia.

Ambos modelos usan encoder ResNet-50 pre-entrenado para que la comparación aísle
la diferencia de *decoder* (skip-connections de U-Net vs ASPP de DeepLabV3).
"""

from __future__ import annotations

import time

import torch
import torch.nn as nn


def build_unet(num_classes: int, encoder: str = "resnet50", weights: str | None = "imagenet") -> nn.Module:
    import segmentation_models_pytorch as smp

    return smp.Unet(encoder_name=encoder, encoder_weights=weights, classes=num_classes)


class _DeepLabWrapper(nn.Module):
    """torchvision devuelve un dict {'out': ...}; lo unificamos a tensor."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)["out"]


def build_deeplabv3(num_classes: int, pretrained: bool = True) -> nn.Module:
    """Igual que en Clase 5: pesos COCO_WITH_VOC_LABELS y reemplazo de classifier[4]."""
    from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50

    weights = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1 if pretrained else None
    model = deeplabv3_resnet50(weights=weights, aux_loss=None)
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    model.aux_classifier = None
    return _DeepLabWrapper(model)


def build_model(name: str, num_classes: int) -> nn.Module:
    name = name.lower()
    if name == "unet":
        return build_unet(num_classes)
    if name == "deeplabv3":
        return build_deeplabv3(num_classes)
    raise ValueError(f"Modelo desconocido: {name}")


def count_params(model: nn.Module) -> float:
    """Millones de parámetros."""
    return sum(p.numel() for p in model.parameters()) / 1e6


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def benchmark_latency(model: nn.Module, device: torch.device, input_hw=(384, 512),
                      batch_size: int = 1, warmup: int = 5, iters: int = 20) -> dict:
    model.eval().to(device)
    x = torch.randn(batch_size, 3, *input_hw, device=device)
    for _ in range(warmup):
        model(x)
    _sync(device)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model(x)
        _sync(device)
        times.append(time.perf_counter() - t0)
    t = torch.tensor(times) * 1000
    return {"ms_mean": t.mean().item(), "ms_std": t.std().item(),
            "fps": 1000 * batch_size / t.mean().item()}
