"""Uncertainty and robustness benchmark.

    python -m floodseg.evaluate --config configs/geoid_mid_fusion.yaml \
        --ckpt runs/geoid_mid_seed{0,1,2,3,4}/best.pt --out results/mid

For every uncertainty method x evaluation domain x input shift, computes segmentation
quality (IoU flood / permanent / water) and reliability (ECE, NLL, Brier, AUROC of
uncertainty for detecting errors, AURC, conformal coverage). Temperature and the conformal
threshold are fitted on the in-distribution validation set only, so every other domain tests
whether that calibration transfers.

Methods:  single (first checkpoint) | temp (single + temperature) | mcd (MC dropout on the
first checkpoint, --mc passes) | ensemble (all checkpoints) | ensemble_temp
Writes results.csv (one row per method, domain, shift) and calibration.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from .data.common import set_s2_stats
from .data.registry import build_dataset
from .models.fusion import build_model
from .shifts import DEFAULT_SHIFTS, apply_shift
from .train import load_config, loader, to_device
from .uncertainty import PixelAccumulator, TemperatureScaler, conformal_threshold, predict_samples, scores_from_samples


def load_models(paths, device):
    models, cfg = [], None
    for p in paths:
        ck = torch.load(p, map_location=device, weights_only=False)
        cfg = ck["cfg"]
        cfg["model"]["pretrained"] = False
        m = build_model(cfg)
        m.load_state_dict(ck["model"])
        models.append(m.to(device).eval())
    return models, cfg


def subsample(ds, n, seed=0):
    """Keep a fixed random sample of n chips (sorted, so every run sees the same chips in the same order)."""
    if not n or not hasattr(ds, "samples") or len(ds.samples) <= n:
        return ds
    import numpy as np
    keep = np.sort(np.random.default_rng(seed).choice(len(ds.samples), n, replace=False))
    ds.samples = [ds.samples[i] for i in keep]
    return ds


@torch.no_grad()
def collect_logits(model, dl, device, max_pixels=500_000):
    L, Y, n = [], [], 0
    for b in dl:
        b = to_device(b, device)
        out = model(b)
        C = out.shape[1]
        lg = out.permute(0, 2, 3, 1).reshape(-1, C)
        y = b["mask"].reshape(-1)
        keep = torch.nonzero(y != 255).flatten()
        if len(keep) > 50_000:
            keep = keep[torch.randperm(len(keep), device=keep.device)[:50_000]]
        L.append(lg[keep].cpu()); Y.append(y[keep].cpu()); n += len(keep)
        if n >= max_pixels:
            break
    return torch.cat(L), torch.cat(Y)


def run_domain(models, dl, device, method, T, mc, shift, n_classes, q, max_batches=None):
    acc = PixelAccumulator(n_classes)
    use = models[:1] if method in ("single", "temp", "mcd") else models
    temp = T if method in ("temp", "ensemble_temp") else 1.0
    for i, b in enumerate(dl):
        b = apply_shift(to_device(b, device), shift)
        p = predict_samples(use, b, mc=mc if method == "mcd" else 1, temperature=temp)
        acc.add(scores_from_samples(p), b["mask"])
        if max_batches and i + 1 >= max_batches:
            break
    return acc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="config with data.val (ID calibration) and data.eval domains")
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", nargs="*", default=["single", "temp", "mcd", "ensemble", "ensemble_temp"])
    ap.add_argument("--shifts", nargs="*", default=DEFAULT_SHIFTS)
    ap.add_argument("--mc", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.1, help="conformal miscoverage target")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-batches", type=int, default=None, help="cap per domain (quick runs)")
    ap.add_argument("--max-chips", type=int, default=None,
                    help="evaluate a fixed random sample of at most this many chips per domain (same sample for every "
                         "model, shift and method), spread over all events instead of the first chips")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config(a.config, a.set)
    models, train_cfg = load_models(a.ckpt, device)
    # normalise S2 exactly as the checkpoints were trained (older runs used the built-in defaults)
    if train_cfg["data"].get("s2_stats"):
        set_s2_stats(**train_cfg["data"]["s2_stats"])
    C = cfg["model"].get("n_classes", 3)
    methods = [m for m in a.methods if len(models) > 1 or not m.startswith("ensemble")]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    # calibration on the in-distribution validation set
    val_dl = loader(subsample(build_dataset(cfg["data"]["val"][0], False), a.max_chips), a.batch_size, False,
                    a.num_workers, device)
    T = TemperatureScaler().fit(*collect_logits(models[0], val_dl, device))
    qs = {}
    for meth in methods:
        acc = run_domain(models, val_dl, device, meth, T, a.mc, "clean", C, None, a.max_batches)
        qs[meth] = conformal_threshold(acc.true_class_probs(), a.alpha)
    (out / "calibration.json").write_text(json.dumps({"temperature": T, "conformal_q": qs, "alpha": a.alpha}, indent=2))
    print(f"temperature {T:.3f}; conformal q {qs}")

    rows = []
    for entry in cfg["data"]["eval"]:
        try:
            ds = build_dataset(entry, False)
        except (FileNotFoundError, OSError) as e:
            print(f"skip eval domain {entry.get('domain', entry.get('name'))}: {e}")
            continue
        if len(ds) == 0:
            print(f"skip eval domain {ds.domain}: no chips found")
            continue
        ds = subsample(ds, a.max_chips)
        dl = loader(ds, a.batch_size, False, a.num_workers, device)
        for shift in a.shifts:
            for meth in methods:
                res = run_domain(models, dl, device, meth, T, a.mc, shift, C, qs[meth], a.max_batches).result(qs[meth])
                rows.append({"domain": ds.domain, "shift": shift, "method": meth, "n_chips": len(ds), **res})
                print(f"{ds.domain:28s} {shift:14s} {meth:14s} iou_flood {res.get('iou_flood', float('nan')):.3f} "
                      f"ece {res.get('ece', float('nan')):.3f} auroc_err {res.get('auroc_err_entropy', float('nan')):.3f}",
                      flush=True)
            pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    print(f"wrote {out / 'results.csv'}")


if __name__ == "__main__":
    main()
