"""Predictive uncertainty: methods (single pass, temperature scaling, MC dropout, deep ensemble)
and reliability metrics computed per domain.

Methods produce S probability samples per pixel; S = 1 for a single (optionally temperature
scaled) network. Uncertainty scores per pixel:
    entropy   total predictive entropy of the mean prediction
    mi        mutual information (epistemic part; 0 when S = 1)
    maxprob   1 - max class probability
Reliability metrics (pixels with a valid label):
    ECE (15 bins, top-label), NLL, Brier, AUROC of each score for detecting wrong pixels,
    AURC / risk at 90% coverage (selective prediction), and split-conformal coverage.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models.fusion import enable_mc_dropout

EPS = 1e-8


@torch.no_grad()
def predict_samples(models: list[nn.Module], batch: dict, mc: int = 1, temperature: float = 1.0) -> torch.Tensor:
    """(S, B, C, H, W) softmax samples."""
    out = []
    for m in models:
        if mc > 1:
            enable_mc_dropout(m)
        else:
            m.eval()
        for _ in range(mc):
            out.append(F.softmax(m(batch) / temperature, 1))
    return torch.stack(out)


def scores_from_samples(p: torch.Tensor) -> dict[str, torch.Tensor]:
    mean = p.mean(0)
    ent = -(mean * (mean + EPS).log()).sum(1)
    exp_ent = -(p * (p + EPS).log()).sum(2).mean(0)
    return {"mean": mean, "entropy": ent, "mi": (ent - exp_ent).clamp(min=0), "maxprob": 1 - mean.max(1).values}


class TemperatureScaler(nn.Module):
    """Guo et al. 2017: one scalar T fitted on validation logits by NLL."""

    def __init__(self):
        super().__init__()
        self.log_t = nn.Parameter(torch.zeros(1))

    @property
    def temperature(self) -> float:
        return float(self.log_t.detach().exp())

    def fit(self, logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = 255, iters: int = 200) -> float:
        keep = labels != ignore_index
        logits, labels = logits[keep].float(), labels[keep]
        opt = torch.optim.LBFGS([self.log_t], lr=0.05, max_iter=iters)

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(logits / self.log_t.exp(), labels)
            loss.backward()
            return loss

        opt.step(closure)
        return self.temperature


class PixelAccumulator:
    """Collects a random subsample of labelled pixels per domain (bounded memory), then
    computes reliability metrics. Confusion matrices use every pixel."""

    def __init__(self, n_classes: int = 3, max_pixels: int = 2_000_000, per_batch: int = 20000, seed: int = 0):
        self.C, self.max, self.per_batch = n_classes, max_pixels, per_batch
        self.rng = np.random.default_rng(seed)
        self.cm = np.zeros((n_classes, n_classes), np.int64)
        self.buf = {k: [] for k in ("p", "y", "entropy", "mi", "maxprob")}
        self.n = 0

    def add(self, scores: dict, mask: torch.Tensor, ignore: int = 255):
        mean = scores["mean"].permute(0, 2, 3, 1).reshape(-1, self.C).cpu().numpy()
        y = mask.reshape(-1).cpu().numpy()
        keep = np.flatnonzero(y != ignore)
        pred = mean[keep].argmax(1)
        self.cm += np.bincount(y[keep] * self.C + pred, minlength=self.C ** 2).reshape(self.C, self.C)
        if self.n >= self.max or not len(keep):
            return
        sel = keep if len(keep) <= self.per_batch else self.rng.choice(keep, self.per_batch, replace=False)
        self.buf["p"].append(mean[sel].astype(np.float32)); self.buf["y"].append(y[sel])
        for k in ("entropy", "mi", "maxprob"):
            self.buf[k].append(scores[k].reshape(-1).cpu().numpy()[sel].astype(np.float32))
        self.n += len(sel)

    def result(self, conformal_q: float | None = None) -> dict:
        from .metrics import iou_f1

        out = {"pixels_scored": int(self.cm.sum())}
        seg = iou_f1(self.cm)
        for i, name in enumerate(("bg", "perm", "flood")[: self.C]):
            out[f"iou_{name}"], out[f"f1_{name}"] = seg["iou"][i], seg["f1"][i]
        # binary water = permanent + flood vs background (comparable with Sen1Floods11 papers)
        tp = self.cm[1:, 1:].sum(); fp = self.cm[0, 1:].sum(); fn = self.cm[1:, 0].sum()
        out["iou_water"] = float(tp / max(1, tp + fp + fn))
        out["miou"] = float(np.nanmean(seg["iou"]))
        if not self.buf["p"]:
            return out
        p, y = np.concatenate(self.buf["p"]), np.concatenate(self.buf["y"])
        conf, pred = p.max(1), p.argmax(1)
        wrong = (pred != y).astype(int)
        out["ece"] = ece(conf, 1 - wrong)
        out["nll"] = float(-np.log(p[np.arange(len(y)), y] + EPS).mean())
        out["brier"] = float(((p - np.eye(self.C)[y]) ** 2).sum(1).mean())
        for k in ("entropy", "mi", "maxprob"):
            s = np.concatenate(self.buf[k])
            out[f"auroc_err_{k}"] = auroc(s, wrong)
        ent = np.concatenate(self.buf["entropy"])
        aurc, r90 = risk_coverage(ent, wrong)
        out["aurc"], out["risk_at_90cov"] = aurc, r90
        out.update(selective(ent, pred, y, wrong, self.C))
        if conformal_q is not None:
            sets = p >= 1 - conformal_q
            out["conformal_coverage"] = float(sets[np.arange(len(y)), y].mean())
            out["conformal_set_size"] = float(sets.sum(1).mean())
        return out

    def true_class_probs(self) -> np.ndarray:
        p, y = np.concatenate(self.buf["p"]), np.concatenate(self.buf["y"])
        return p[np.arange(len(y)), y]


def ece(conf, correct, n_bins: int = 15) -> float:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    idx = np.clip((conf * n_bins).astype(int), 0, n_bins - 1)
    tot = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(tot)


def auroc(score, positive) -> float:
    """Probability that a random positive (error) has a higher score than a random negative."""
    from scipy.stats import rankdata

    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    n_pos, n_neg = positive.sum(), (~positive).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def risk_coverage(uncertainty, wrong) -> tuple[float, float]:
    """Sort by confidence; risk = error rate among the most confident fraction kept."""
    order = np.argsort(uncertainty, kind="stable")
    w = np.asarray(wrong, float)[order]
    risk = np.cumsum(w) / np.arange(1, len(w) + 1)
    return float(risk.mean()), float(risk[int(0.9 * (len(w) - 1))])


def selective(uncertainty, pred, y, wrong, n_classes: int = 3, coverages=(0.5, 0.7, 0.8, 0.9, 0.95)) -> dict:
    """Selective prediction: keep the most confident fraction of pixels (by entropy) and score only those.
    Returns error rate and flood IoU at each coverage, plus a 20-point risk-coverage curve (JSON) for plots."""
    import json

    order = np.argsort(uncertainty, kind="stable")
    n = len(order)
    out = {}
    for c in coverages:
        k = order[: max(1, int(c * n))]
        p, t = pred[k], y[k]
        tp = ((p == 2) & (t == 2)).sum(); fp = ((p == 2) & (t != 2)).sum(); fn = ((p != 2) & (t == 2)).sum()
        out[f"risk_cov{int(c * 100)}"] = float(np.mean(wrong[k]))
        out[f"iou_flood_cov{int(c * 100)}"] = float(tp / (tp + fp + fn)) if tp + fp + fn else float("nan")
    w = np.asarray(wrong, float)[order]
    risk = np.cumsum(w) / np.arange(1, n + 1)
    pts = np.linspace(0.05, 1.0, 20)
    out["rc_curve"] = json.dumps([round(float(risk[max(0, int(c * n) - 1)]), 5) for c in pts])
    return out


def conformal_threshold(p_true: np.ndarray, alpha: float = 0.1) -> float:
    """Split conformal (LAC): sets {c : p_c >= 1 - q} cover the truth with prob >= 1 - alpha."""
    s = np.sort(1 - np.asarray(p_true, float))
    k = min(len(s), int(np.ceil((len(s) + 1) * (1 - alpha))))
    return float(s[k - 1])
