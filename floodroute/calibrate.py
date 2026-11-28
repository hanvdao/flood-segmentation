"""Pixel- and edge-level calibration of predicted flood probabilities.

    python -m floodroute.calibrate --pred preds/mcd --out results/calib_mcd.json

Pixel level: on truly road pixels, P(flooded | road) vs the flooded label: ECE, Brier,
reliability table. Edge level: per road-graph edge (from the annotations), mean p_flood vs
the edge's flooded tag, the quantity the router actually consumes.
Also fits temperature scaling for single-pass models (--fit-temperature with --ckpt).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from affine import Affine

from .data.sn8 import DRY, FLOODED
from .graph import attach_probabilities, graph_from_geojson
from .uncertainty import brier_binary, expected_calibration_error


def binary_report(p, y) -> dict:
    p, y = np.asarray(p, float), np.asarray(y, int)
    if len(p) == 0:
        return {"n": 0}
    conf = np.where(p >= 0.5, p, 1 - p)
    correct = (p >= 0.5) == (y == 1)
    ece, table = expected_calibration_error(conf, correct)
    return {"n": int(len(p)), "pos_rate": float(y.mean()), "ece": ece, "brier": brier_binary(p, y),
            "acc": float(correct.mean()), "reliability": table}


def collect(pred_dir: Path, max_pixels_per_tile: int = 20000, seed: int = 0):
    rng = np.random.default_rng(seed)
    px_p, px_y, e_p, e_y = [], [], [], []
    for f in sorted(pred_dir.glob("*.npz")):
        d = np.load(f, allow_pickle=True)
        pf = d["p_flood"].astype(np.float32)  # (S,H,W)
        lab = d["labels"][0]
        m = (lab == DRY) | (lab == FLOODED)
        idx = np.flatnonzero(m)
        if len(idx) > max_pixels_per_tile:
            idx = rng.choice(idx, max_pixels_per_tile, replace=False)
        px_p.append(pf.mean(0).ravel()[idx]); px_y.append((lab.ravel()[idx] == FLOODED).astype(int))
        ann = Path(str(d["annotation"]))
        if ann.exists():
            G = attach_probabilities(graph_from_geojson(ann), pf, Affine(*d["transform"]))
            for _, _, ed in G.edges(data=True):
                if "flooded_true" in ed and not np.isnan(ed["p_flood"]):
                    e_p.append(ed["p_flood"]); e_y.append(int(ed["flooded_true"]))
    cat = lambda a: np.concatenate(a) if a else np.array([])
    return cat(px_p), cat(px_y), np.array(e_p), np.array(e_y)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    px_p, px_y, e_p, e_y = collect(Path(args.pred))
    rep = {"pixel": binary_report(px_p, px_y), "edge": binary_report(e_p, e_y)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=2))
    for k in ("pixel", "edge"):
        r = rep[k]
        print(k, {kk: r[kk] for kk in r if kk != "reliability"})


if __name__ == "__main__":
    main()
