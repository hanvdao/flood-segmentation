"""Fit a temperature for the road head on labelled validation pixels.

    python -m floodroute.temperature --ckpt runs/sn8_unet_seed0/best.pt
    -> prints T; pass it to floodroute.predict --temperature T

Fit it on a calibration subset that is not used to report results (--tiles-frac, the first
part of the validation tiles); the remainder is the test part.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from .data.sn8 import IGNORE, load_tile, to_input
from .models.unet import split_heads
from .predict import load_models
from .train import sn8_split
from .uncertainty import TemperatureScaler


@torch.no_grad()
def collect_logits(model, cfg, tiles, device, max_px=50000, seed=0):
    rng = np.random.default_rng(seed)
    L, Y = [], []
    for t in tiles:
        d = load_tile(t)
        x = to_input(d["pre"], d["post"]); H, W = x.shape[1:]
        x = np.pad(x, ((0, 0), (0, (-H) % 32), (0, (-W) % 32)))
        lg = split_heads(model(torch.from_numpy(x)[None].to(device)), cfg["model"]["head_classes"])[0]
        lg = lg[0, :, :H, :W].reshape(lg.shape[1], -1).T.cpu()
        y = torch.from_numpy(d["labels"][0].astype(np.int64).ravel())
        keep = np.flatnonzero(y.numpy() != IGNORE)
        if len(keep) > max_px:
            keep = rng.choice(keep, max_px, replace=False)
        L.append(lg[keep]); Y.append(y[keep])
    return torch.cat(L), torch.cat(Y)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tiles-frac", type=float, default=0.5)
    args = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (model,), cfg = load_models([args.ckpt], device)
    val = sn8_split(cfg)[1]
    calib = val[: max(1, int(len(val) * args.tiles_frac))]
    logits, labels = collect_logits(model, cfg, calib, device)
    T = TemperatureScaler().fit(logits, labels)
    print(f"temperature {T:.4f} fitted on {len(calib)} tiles, {len(labels)} pixels")
    return T


if __name__ == "__main__":
    main()
