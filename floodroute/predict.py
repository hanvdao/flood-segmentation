"""Predict flood probabilities with uncertainty for SpaceNet 8 validation/test tiles.

    # MC dropout with one model, 20 passes
    python -m floodroute.predict --ckpt runs/sn8_unet_seed0/best.pt --mc 20 --out preds/mcd
    # deep ensemble of 5 seeds, one pass each
    python -m floodroute.predict --ckpt runs/sn8_unet_seed{0..4}/best.pt --mc 1 --out preds/ens
    # first fit a temperature on the validation tiles (see floodroute.calibrate) and pass it with --temperature

Writes one <tile>.npz per tile with:
    p_flood   (S, H, W) float16  P(flooded | road) per sample
    p_road    (H, W)    float16  mean P(road)
    transform, annotation path
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .data.sn8 import load_tile, to_input
from .models.unet import build_model
from .train import sn8_split
from .uncertainty import flood_given_road, sample_probs


def load_models(ckpts: list[str], device: str):
    models, cfg = [], None
    for c in ckpts:
        ck = torch.load(c, map_location=device, weights_only=False)
        cfg = ck["cfg"]
        m = cfg["model"]
        net = build_model(m["backbone"], m["in_channels"], m["head_classes"], m.get("dropout", 0.2), False,
                          m.get("width", 32))
        net.load_state_dict(ck["model"])
        models.append(net.to(device).eval())
    return models, cfg


@torch.no_grad()
def predict_tile(models, cfg, npz_path, mc: int, temperature: float, device: str):
    d = load_tile(npz_path)
    x = to_input(d["pre"], d["post"])
    H, W = x.shape[1:]
    x = np.pad(x, ((0, 0), (0, (-H) % 32), (0, (-W) % 32)))
    xt = torch.from_numpy(x)[None].to(device)
    s = sample_probs(models, xt, cfg["model"]["head_classes"], head=0, mc_samples=mc, temperature=temperature)
    s = s[:, 0, :, :H, :W].cpu().numpy()  # (S, 3, H, W)
    return {"p_flood": flood_given_road(s).astype(np.float16),
            "p_road": (1 - s[:, 0].mean(0)).astype(np.float16),
            "transform": d["transform"], "annotation": d["annotation"], "labels": d["labels"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--mc", type=int, default=20, help="MC dropout passes per model (1 = off)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--split", default="val", choices=["val", "train"])
    ap.add_argument("--tiles", nargs="*", help="explicit prepared tiles instead of the split")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models, cfg = load_models(args.ckpt, device)
    tiles = [Path(t) for t in args.tiles] if args.tiles else sn8_split(cfg)[1 if args.split == "val" else 0]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    for t in tqdm(tiles, desc="predict"):
        np.savez_compressed(out / f"{t.stem}.npz", **predict_tile(models, cfg, t, args.mc, args.temperature, device))
    print(f"wrote {len(tiles)} tiles to {out}")


if __name__ == "__main__":
    main()
