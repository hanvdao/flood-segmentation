"""Shared sample format, normalisation and augmentation for all flood datasets.

Every dataset returns the same dict, so models, training and evaluation never care where a
chip came from (GEOID-Flood, Sen1Floods11 or the Vietnam test set):

    {
      "s1_post": float32 (2, H, W)   Sentinel-1 VV, VH after the flood, dB, normalised
      "s1_pre":  float32 (2, H, W)   Sentinel-1 VV, VH before the flood, dB, normalised
      "s2_pre":  float32 (10, H, W)  Sentinel-2 B02-B08, B8A, B11, B12 before the flood, normalised
      "dem":     float32 (3, H, W)   elevation (normalised), height above the chip's 5th
                                     percentile, slope
      "avail":   float32 (4,)        1 if the modality is present, in MODALITIES order;
                                     absent modalities are all-zero tensors
      "mask":    int64 (H, W)        0 background, 1 permanent water, 2 flood water, 255 ignore
      "meta":    dict                dataset, domain, chip id
    }
"""
from __future__ import annotations

import random

import numpy as np

MODALITIES = ["s1_post", "s1_pre", "s2_pre", "dem"]
CHANNELS = {"s1_post": 2, "s1_pre": 2, "s2_pre": 10, "dem": 3}
IGNORE = 255
BG, PERM, FLOOD = 0, 1, 2
CLASS_NAMES = ["background", "permanent_water", "flood"]

# S1 dB statistics from the GEOID-Flood datamodule (VV, VH).
S1_MEAN = np.array([-10.089, -17.288], np.float32)[:, None, None]
S1_STD = np.array([4.770, 7.111], np.float32)[:, None, None]
# S2 surface reflectance (x / 10000). Rough defaults; replace with scripts/compute_stats.py output.
S2_MEAN = np.array([0.08, 0.10, 0.10, 0.13, 0.20, 0.23, 0.24, 0.25, 0.20, 0.14], np.float32)[:, None, None]
S2_STD = np.array([0.05, 0.05, 0.06, 0.06, 0.07, 0.08, 0.09, 0.09, 0.09, 0.08], np.float32)[:, None, None]
DEM_MEAN, DEM_STD = 670.665, 951.272  # GEOID-Flood datamodule


def linear_to_db(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    bad = ~np.isfinite(x) | (x <= 0) | (x > 1e3)
    x = np.where(bad, 1e-4, x)
    return 10 * np.log10(x), bad


def norm_s1_db(db: np.ndarray, nodata: np.ndarray | None = None) -> np.ndarray:
    db = np.nan_to_num(db.astype(np.float32), nan=-30.0)
    out = (np.clip(db, -50, 20) - S1_MEAN) / S1_STD
    if nodata is not None:
        out[nodata] = 0.0
    return out


def set_s2_stats(mean: list[float], std: list[float]):
    """Override S2 normalisation (from scripts/compute_stats.py; config key data.s2_stats).
    Must be set before workers start, i.e. before building DataLoaders."""
    S2_MEAN[:] = np.asarray(mean, np.float32)[:, None, None]
    S2_STD[:] = np.asarray(std, np.float32)[:, None, None]


def norm_s2(refl_x10000: np.ndarray) -> np.ndarray:
    raw = np.nan_to_num(refl_x10000.astype(np.float32))
    nodata = (raw <= 0).all(0)
    x = (np.clip(raw / 10000.0, 0, 1.5) - S2_MEAN) / S2_STD
    x[:, nodata] = 0.0
    return x


def dem_features(dem_m: np.ndarray, pixel_m: float = 10.0) -> np.ndarray:
    """(H, W) metres -> (3, H, W): normalised elevation, height above local low point, slope.
    The relative height is a cheap proxy for HAND (height above nearest drainage), which matters
    far more for flooding than absolute elevation."""
    d = np.nan_to_num(dem_m.astype(np.float32), nan=0.0)
    rel = d - np.percentile(d, 5)
    gy, gx = np.gradient(d, pixel_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    return np.stack([(d - DEM_MEAN) / DEM_STD, np.clip(rel, 0, 100) / 20.0, np.clip(slope, 0, 60) / 15.0])


def empty_sample(H: int, W: int) -> dict:
    s = {m: np.zeros((CHANNELS[m], H, W), np.float32) for m in MODALITIES}
    s["avail"] = np.zeros(len(MODALITIES), np.float32)
    return s


def set_modality(sample: dict, name: str, arr: np.ndarray):
    assert arr.shape[0] == CHANNELS[name], (name, arr.shape)
    sample[name] = arr.astype(np.float32)
    sample["avail"][MODALITIES.index(name)] = 1.0


def random_crop(sample: dict, size: int) -> dict:
    H, W = sample["mask"].shape
    if H <= size and W <= size:
        return sample
    r0, c0 = random.randint(0, max(0, H - size)), random.randint(0, max(0, W - size))
    out = dict(sample)
    for m in MODALITIES:
        out[m] = sample[m][:, r0:r0 + size, c0:c0 + size]
    out["mask"] = sample["mask"][r0:r0 + size, c0:c0 + size]
    return out


def d4_augment(sample: dict) -> dict:
    """Random flips and 90-degree rotations, same for every modality."""
    k, flip = random.randint(0, 3), random.random() < 0.5
    out = dict(sample)
    for m in MODALITIES + ["mask"]:
        a = sample[m]
        a = np.rot90(a, k, axes=(-2, -1))
        if flip:
            a = a[..., ::-1]
        out[m] = np.ascontiguousarray(a)
    return out


def pad_to_multiple(sample: dict, mult: int = 32) -> dict:
    H, W = sample["mask"].shape
    ph, pw = (-H) % mult, (-W) % mult
    if not ph and not pw:
        return sample
    out = dict(sample)
    for m in MODALITIES:
        out[m] = np.pad(sample[m], ((0, 0), (0, ph), (0, pw)))
    out["mask"] = np.pad(sample["mask"], ((0, ph), (0, pw)), constant_values=IGNORE)
    return out


def to_torch(sample: dict) -> dict:
    import torch

    out = {m: torch.from_numpy(np.ascontiguousarray(sample[m], dtype=np.float32)) for m in MODALITIES}
    out["avail"] = torch.from_numpy(sample["avail"].astype(np.float32))
    out["mask"] = torch.from_numpy(np.ascontiguousarray(sample["mask"]).astype(np.int64))
    out["meta"] = sample.get("meta", {})
    return out


def finish(sample: dict, train: bool, crop: int | None) -> dict:
    if train:
        if crop:
            sample = random_crop(sample, crop)
        sample = d4_augment(sample)
    return to_torch(pad_to_multiple(sample))


def collate(batch: list[dict]) -> dict:
    import torch

    out = {k: torch.stack([b[k] for b in batch]) for k in MODALITIES + ["avail", "mask"]}
    out["meta"] = [b["meta"] for b in batch]
    return out
