"""Non-learned baseline: Otsu thresholding of Sentinel-1 VV backscatter with pre/post change detection.

The standard floor in SAR flood mapping (e.g. Tran, Menenti & Jia 2022, Mekong Delta; Otsu baselines
in Sen1Floods11, Bonafilia et al. 2020): pixels darker than a threshold in VV (dB) are water;
water after the flood that was not water before is flood, water in both images is permanent water.
Two threshold choices:
    otsu_global  one Otsu threshold on the pooled validation histogram (fitted like temperature scaling)
    otsu_chip    Otsu per chip (per image, as in Tran et al.), falling back to the global threshold when
                 the chip histogram is not bimodal (between-class variance share < `min_eta`)
Without a pre-event image, all water is called flood.
"""
from __future__ import annotations

import numpy as np
import torch

from .data.common import MODALITIES, S1_MEAN, S1_STD

LO, HI, BINS = -35.0, 5.0, 400


def vv_db(batch: dict, key: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, H, W) VV in dB and a validity mask (modality present and pixel not nodata)."""
    x = batch[key][:, 0]
    db = x * float(S1_STD[0, 0, 0]) + float(S1_MEAN[0, 0, 0])
    present = batch["avail"][:, MODALITIES.index(key)] > 0.5
    valid = (x != 0) & present[:, None, None]
    return db, valid


def otsu(hist: np.ndarray) -> tuple[float, float]:
    """Threshold (dB) and effectiveness eta = between-class / total variance, from a histogram on [LO, HI]."""
    centers = LO + (np.arange(BINS) + 0.5) * (HI - LO) / BINS
    p = hist / max(1, hist.sum())
    w0 = np.cumsum(p)
    mu = np.cumsum(p * centers)
    mt = mu[-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        sb = (mt * w0 - mu) ** 2 / (w0 * (1 - w0))
    sb = np.nan_to_num(sb)
    k = int(np.argmax(sb))
    st = (p * (centers - mt) ** 2).sum()
    return float(centers[k] + 0.5 * (HI - LO) / BINS), float(sb[k] / st) if st > 0 else 0.0


def histogram(db: torch.Tensor, valid: torch.Tensor) -> np.ndarray:
    v = db[valid].float().clamp(LO, HI - 1e-3)
    return torch.histc(v, BINS, LO, HI).cpu().numpy()


class OtsuBaseline:
    def __init__(self, min_eta: float = 0.5):
        self.global_t, self.min_eta, self.hist = None, min_eta, np.zeros(BINS)

    def update_fit(self, batch):
        db, valid = vv_db(batch, "s1_post")
        self.hist += histogram(db, valid)

    def finish_fit(self) -> float:
        self.global_t, _ = otsu(self.hist)
        return self.global_t

    def predict(self, batch: dict, per_chip: bool) -> torch.Tensor:
        """(B, 3, H, W) near one-hot probabilities: background, permanent water, flood."""
        post, vpost = vv_db(batch, "s1_post")
        pre, vpre = vv_db(batch, "s1_pre")
        B = post.shape[0]
        t = torch.full((B,), self.global_t, device=post.device)
        if per_chip:
            for b in range(B):
                if vpost[b].any():
                    tb, eta = otsu(histogram(post[b], vpost[b]))
                    if eta >= self.min_eta:
                        t[b] = tb
        t = t[:, None, None]
        w_post = (post < t) & vpost
        w_pre = (pre < t) & vpre
        perm = w_post & w_pre
        flood = w_post & ~w_pre
        cls = torch.zeros_like(post, dtype=torch.long)
        cls[perm], cls[flood] = 1, 2
        p = torch.nn.functional.one_hot(cls, 3).permute(0, 3, 1, 2).float()
        return p * 0.98 + (1 - p) * 0.01  # rows sum to 1; hard decisions, no meaningful confidence
