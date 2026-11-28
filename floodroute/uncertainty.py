"""Uncertainty quantification: MC dropout, deep ensembles, temperature scaling, calibration
metrics and split conformal prediction.

Conventions: `probs` arrays are (S, C, H, W) for S stochastic samples (MC passes or ensemble
members) of C-class softmax outputs. Per-pixel summaries are (C, H, W) or (H, W).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models.unet import enable_mc_dropout, split_heads

EPS = 1e-8


# ----------------------------------------------------------------------------- sampling
@torch.no_grad()
def sample_probs(models: list[nn.Module], x: torch.Tensor, head_classes: list[int], head: int,
                 mc_samples: int = 1, temperature: float = 1.0) -> torch.Tensor:
    """Return (S, B, C, H, W) softmax samples for one head.

    One model + mc_samples>1  -> MC dropout.  Several models + mc_samples=1 -> deep ensemble.
    Several models + mc_samples>1 -> both (MC dropout inside each member).
    """
    out = []
    for m in models:
        if mc_samples > 1:
            enable_mc_dropout(m)
        else:
            m.eval()
        for _ in range(mc_samples):
            logits = split_heads(m(x), head_classes)[head]
            out.append(F.softmax(logits / temperature, dim=1))
    return torch.stack(out, 0)


def predictive_summary(samples: np.ndarray) -> dict[str, np.ndarray]:
    """samples: (S, C, ...). Returns mean probs, predictive entropy, expected entropy,
    mutual information (epistemic part) and per-class std."""
    mean = samples.mean(0)
    pe = -(mean * np.log(mean + EPS)).sum(0)
    ee = -(samples * np.log(samples + EPS)).sum(1).mean(0)
    return {"mean": mean, "entropy": pe, "aleatoric": ee, "mutual_info": pe - ee, "std": samples.std(0)}


# ----------------------------------------------------------------------------- calibration
class TemperatureScaler(nn.Module):
    """Guo et al. 2017. Fit one scalar T on held-out logits by minimising NLL."""

    def __init__(self):
        super().__init__()
        self.log_t = nn.Parameter(torch.zeros(1))

    @property
    def temperature(self) -> float:
        return float(self.log_t.detach().exp())

    def fit(self, logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = 255, iters: int = 100):
        """logits (N, C), labels (N,)."""
        keep = labels != ignore_index
        logits, labels = logits[keep].float(), labels[keep]
        opt = torch.optim.LBFGS([self.log_t], lr=0.1, max_iter=iters)

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(logits / self.log_t.exp(), labels)
            loss.backward()
            return loss

        opt.step(closure)
        return self.temperature


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> tuple[float, dict]:
    """conf, correct: flat arrays. Returns ECE and the reliability-diagram table."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
    ece, table = 0.0, {"bin_conf": [], "bin_acc": [], "bin_count": []}
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            table["bin_conf"].append(np.nan); table["bin_acc"].append(np.nan); table["bin_count"].append(0)
            continue
        c, a = conf[m].mean(), correct[m].mean()
        ece += m.mean() * abs(c - a)
        table["bin_conf"].append(float(c)); table["bin_acc"].append(float(a)); table["bin_count"].append(int(m.sum()))
    return float(ece), table


def brier_binary(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


# ----------------------------------------------------------------------------- conformal
def conformal_threshold(p_true_class: np.ndarray, alpha: float) -> float:
    """Split conformal (LAC score 1 - p_y). Returns q such that the set
    {c : 1 - p_c <= q} covers the true class with probability >= 1 - alpha."""
    s = 1.0 - np.asarray(p_true_class, float)
    n = len(s)
    if n == 0:
        raise ValueError("empty calibration set")
    k = min(n, int(np.ceil((n + 1) * (1 - alpha))))
    return float(np.sort(s)[k - 1])


def conformal_flood_possible(p_flood: np.ndarray, q: float) -> np.ndarray:
    """Binary case: 'flooded' is in the prediction set iff 1 - p_flood <= q."""
    return (1.0 - np.asarray(p_flood)) <= q


# ----------------------------------------------------------------------------- road-level probability
def flood_given_road(road_probs: np.ndarray) -> np.ndarray:
    """road_probs (..., 3, H, W) over [bg, road-dry, road-flooded] -> P(flooded | road)."""
    dry, fl = road_probs[..., 1, :, :], road_probs[..., 2, :, :]
    return fl / (dry + fl + EPS)
