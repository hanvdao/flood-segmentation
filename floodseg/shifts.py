"""Controlled input shifts applied at test time, on top of the natural domain shifts
(new events, new countries, Vietnam). Each takes and returns a batch dict (torch, on device).

    clean               no change
    drop_<mod>          modality missing (e.g. no cloud-free S2, no pre-event S1)
    only_s1             SAR only (the realistic case during a typhoon)
    s2_clouds           synthetic opaque cloud blobs covering ~`severity` of the S2 image
    s2_clouds_masked    same blobs, but the cloudy pixels are set to the band mean (0 after normalisation),
                        as if a cloud mask had removed them
    <name>@<severity>   any shift at another severity, e.g. s2_clouds@0.8
    s1_speckle          multiplicative gamma speckle on S1 (in linear space)
    misregister         S2 and DEM shifted by `severity` pixels relative to S1
    dem_noise           Gaussian noise of `severity` metres-equivalent on the DEM channels
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .data.common import CHANNELS, MODALITIES, S1_MEAN, S1_STD


def _drop(batch, mods):
    out = dict(batch)
    out["avail"] = batch["avail"].clone()
    for m in mods:
        out[m] = torch.zeros_like(batch[m])
        out["avail"][:, MODALITIES.index(m)] = 0
    return out


def s2_clouds(batch, severity=0.4, seed=0, fill=3.0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    B, _, H, W = batch["s2_pre"].shape
    noise = torch.rand(B, 1, max(2, H // 32), max(2, W // 32), generator=g)
    noise = F.interpolate(noise, size=(H, W), mode="bicubic", align_corners=False).to(batch["s2_pre"].device)
    thr = torch.quantile(noise.flatten(1), 1 - severity, dim=1)[:, None, None, None]
    cloud = (noise > thr).float()
    out = dict(batch)
    out["s2_pre"] = batch["s2_pre"] * (1 - cloud) + fill * cloud  # fill 3.0: bright, flat, all bands
    return out


def s1_speckle(batch, severity=4.0, seed=0):
    """Gamma speckle with `severity` looks (lower = stronger)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = dict(batch)
    mean = torch.as_tensor(S1_MEAN, device=batch["s1_post"].device)
    std = torch.as_tensor(S1_STD, device=batch["s1_post"].device)
    for m in ("s1_post", "s1_pre"):
        x = batch[m]
        gam = torch.distributions.Gamma(torch.full_like(x, severity).cpu(), torch.full_like(x, severity).cpu())
        mult = gam.sample().to(x.device)
        db = x * std + mean
        out[m] = (db + 10 * torch.log10(mult.clamp(min=1e-4)) - mean) / std * (batch[m] != 0)
    return out


def misregister(batch, severity=3.0):
    s = int(severity)
    out = dict(batch)
    for m in ("s2_pre", "dem"):
        out[m] = torch.roll(batch[m], shifts=(s, s), dims=(-2, -1))
    return out


def dem_noise(batch, severity=5.0, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = dict(batch)
    n = torch.randn(batch["dem"].shape, generator=g).to(batch["dem"].device)
    out["dem"] = batch["dem"] + n * (severity / 20.0) * (batch["dem"] != 0)
    return out


def apply_shift(batch: dict, name: str, severity: float | None = None) -> dict:
    if "@" in name:
        name, sev = name.split("@")
        severity = float(sev)
    if name == "clean":
        return batch
    if name.startswith("drop_"):
        return _drop(batch, name[5:].split("+"))
    if name == "only_s1":
        return _drop(batch, [m for m in MODALITIES if not m.startswith("s1")])
    if name == "s2_clouds":
        return s2_clouds(batch, severity or 0.4)
    if name == "s2_clouds_masked":
        return s2_clouds(batch, severity or 0.4, fill=0.0)
    if name == "s1_speckle":
        return s1_speckle(batch, severity or 4.0)
    if name == "misregister":
        return misregister(batch, severity or 3.0)
    if name == "dem_noise":
        return dem_noise(batch, severity or 5.0)
    raise ValueError(name)


DEFAULT_SHIFTS = ["clean", "only_s1", "drop_s2_pre", "drop_dem", "drop_s1_pre", "s2_clouds", "s1_speckle",
                  "misregister", "dem_noise"]
assert set(CHANNELS) == set(MODALITIES)
