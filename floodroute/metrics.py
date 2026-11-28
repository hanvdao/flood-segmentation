"""Segmentation metrics from confusion matrices."""
from __future__ import annotations

import numpy as np
import torch


def confusion(pred: torch.Tensor, target: torch.Tensor, n: int, ignore: int = 255) -> np.ndarray:
    keep = target != ignore
    idx = target[keep].long() * n + pred[keep].long()
    return torch.bincount(idx, minlength=n * n).reshape(n, n).cpu().numpy()


def iou_f1(cm: np.ndarray) -> dict[str, list[float]]:
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = tp / (tp + fp + fn)
        f1 = 2 * tp / (2 * tp + fp + fn)
        prec, rec = tp / (tp + fp), tp / (tp + fn)
    return {"iou": iou.tolist(), "f1": f1.tolist(), "precision": prec.tolist(), "recall": rec.tolist()}
