"""Métricas de segmentación basadas en matriz de confusión acumulada.

Se acumula la matriz sobre TODO el split (no promedio por batch como en el notebook
de clase), así el IoU por clase no depende del tamaño de batch.
"""

from __future__ import annotations

import numpy as np
import torch

from .classes import IGNORE_INDEX


class ConfusionMatrix:
    def __init__(self, num_classes: int, ignore_index: int = IGNORE_INDEX):
        self.n = num_classes
        self.ignore_index = ignore_index
        self.mat = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """preds, targets: (B,H,W) con índices de clase."""
        preds, targets = preds.flatten().cpu(), targets.flatten().cpu()
        keep = targets != self.ignore_index
        idx = targets[keep] * self.n + preds[keep]
        self.mat += torch.bincount(idx, minlength=self.n ** 2).reshape(self.n, self.n)

    def iou_per_class(self) -> np.ndarray:
        m = self.mat.double()
        tp = m.diag()
        union = m.sum(0) + m.sum(1) - tp
        iou = torch.where(union > 0, tp / union, torch.full_like(tp, float("nan")))
        return iou.numpy()

    def miou(self) -> float:
        return float(np.nanmean(self.iou_per_class()))

    def pixel_acc(self) -> float:
        m = self.mat.double()
        return float(m.diag().sum() / m.sum().clamp(min=1))

    def f1_per_class(self) -> np.ndarray:
        m = self.mat.double()
        tp = m.diag()
        denom = m.sum(0) + m.sum(1)
        return torch.where(denom > 0, 2 * tp / denom, torch.full_like(tp, float("nan"))).numpy()


def remap_tensor(t: torch.Tensor, lut) -> torch.Tensor:
    """Proyecta índices FloodNet a otro esquema (ver classes.FLOODNET_TO_*)."""
    lut_t = torch.as_tensor(lut, dtype=torch.long, device=t.device)
    out = torch.full_like(t, IGNORE_INDEX)
    valid = t != IGNORE_INDEX
    out[valid] = lut_t[t[valid]]
    return out
