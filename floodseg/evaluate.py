"""Uncertainty and robustness benchmark.

    python -m floodseg.evaluate --config configs/geoid_full.yaml \
        --ckpt runs_full/mid_all_seed{0,1,2}/best.pt --out results_full/mid_all

For every uncertainty method x evaluation domain x input shift, computes segmentation quality
(IoU flood / permanent / water), reliability (ECE, NLL, Brier, AUROC of uncertainty for detecting
errors, AURC and selective prediction at fixed coverages, conformal coverage), and per-chip counts
(chips.csv.gz) from which scripts/summarize_results.py computes bootstrap confidence intervals and
per-event IoU. Temperatures and conformal thresholds are fitted on the in-distribution validation set
only, so every other domain tests whether that calibration transfers.

Methods (each batch is loaded once and every model is run once; methods reuse those logits):
    single         each checkpoint on its own (one row per seed)
    temp           single + its own temperature
    mcd            MC dropout (--mc passes) on the first checkpoint
    ensemble       mean of all checkpoints' softmax
    ensemble_temp  same with each member's temperature
    otsu_global / otsu_chip   non-learned SAR baseline (floodseg.baselines), no checkpoint needed
Writes results.csv (one row per method, seed, domain, shift), chips.csv.gz and calibration.json.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .baselines import OtsuBaseline
from .data.common import set_s2_stats
from .data.registry import build_dataset
from .models.fusion import build_model, enable_mc_dropout
from .shifts import DEFAULT_SHIFTS, apply_shift
from .train import load_config, loader, to_device
from .uncertainty import PixelAccumulator, TemperatureScaler, conformal_threshold, scores_from_samples

MODEL_METHODS = ["single", "temp", "mcd", "ensemble", "ensemble_temp"]
BASELINES = ["otsu_global", "otsu_chip"]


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


def sample_key(ds, i):
    """(event activation, tile, x, y) of sample i without loading it (GEOIDFlood or GEOIDChips)."""
    s = ds.samples[i]
    if isinstance(s[0], tuple):          # GEOIDFlood: ((label_id, x, y, size), rows)
        lid, x, y, _ = s[0]
    elif isinstance(s[-1], dict):        # GEOIDChips: (shard, j, meta)
        lid, x, y = s[-1]["label_id"], s[-1]["x"], s[-1]["y"]
    else:
        return ("all", str(i), 0, 0)
    return (lid.split("-")[0], lid.replace("_label", ""), int(x), int(y))


def subsample(ds, n, seed=0, grid=None):
    """Fixed, reproducible chip sample. grid: keep only chips on a non-overlapping grid of that size
    (GEOID-Flood metadata lists 256 px chips at stride 128, so neighbours overlap by half).
    n: at most n chips, spread evenly over CEMS events (water-filling), so per-event results and
    event-level bootstraps have enough chips for small events too."""
    if not hasattr(ds, "samples"):
        return ds
    idx = list(range(len(ds.samples)))
    if grid:
        idx = [i for i in idx if sample_key(ds, i)[2] % grid == 0 and sample_key(ds, i)[3] % grid == 0]
    if n and len(idx) > n:
        rng = np.random.default_rng(seed)
        by_ev = defaultdict(list)
        for i in idx:
            by_ev[sample_key(ds, i)[0]].append(i)
        quota, left, evs = {}, n, sorted(by_ev, key=lambda e: len(by_ev[e]))
        for k, e in enumerate(evs):
            quota[e] = min(len(by_ev[e]), left // (len(evs) - k))
            left -= quota[e]
        idx = sorted(int(j) for e in evs for j in rng.choice(by_ev[e], quota[e], replace=False))
    ds.samples = [ds.samples[i] for i in idx]
    return ds


@torch.no_grad()
def forward_all(models, batch):
    out = []
    for m in models:
        m.eval()
        out.append(m(batch).float())
    return out


@torch.no_grad()
def method_probs(models, logits, batch, temps, method, mc):
    """dict name -> (S, B, C, H, W) probability samples for one method (several names for per-seed rows)."""
    if method == "single":
        return {f"seed{k}": F.softmax(lg, 1)[None] for k, lg in enumerate(logits)}
    if method == "temp":
        return {f"seed{k}": F.softmax(lg / temps[k], 1)[None] for k, lg in enumerate(logits)}
    if method == "ensemble":
        return {"all": torch.stack([F.softmax(lg, 1) for lg in logits])}
    if method == "ensemble_temp":
        return {"all": torch.stack([F.softmax(lg / temps[k], 1) for k, lg in enumerate(logits)])}
    if method == "mcd":
        m = models[0]
        enable_mc_dropout(m)
        p = torch.stack([F.softmax(m(batch).float(), 1) for _ in range(mc)])
        m.eval()
        return {"seed0": p}
    raise ValueError(method)


def chip_rows(scores, mask, meta, tag):
    """Per-chip pixel counts for bootstraps and per-event IoU."""
    pred = scores["mean"].argmax(1)
    y = mask
    valid = y != 255
    rows = []
    ent = scores["entropy"]
    for b in range(y.shape[0]):
        v = valid[b]
        nv = int(v.sum())
        if nv == 0:
            continue
        p, t = pred[b][v], y[b][v]
        pf, tf = p == 2, t == 2
        pw, tw = p > 0, t > 0
        rows.append({**tag, "chip": meta[b].get("chip"), "event": meta[b].get("event", ""),
                     "n_valid": nv, "n_wrong": int((p != t).sum()),
                     "tp_f": int((pf & tf).sum()), "fp_f": int((pf & ~tf).sum()), "fn_f": int((~pf & tf).sum()),
                     "tp_w": int((pw & tw).sum()), "fp_w": int((pw & ~tw).sum()), "fn_w": int((~pw & tw).sum()),
                     "mean_entropy": float(ent[b][v].mean())})
    return rows


HIST_BINS = 500
PIXEL_BUDGET = 2_000_000  # pixels per (domain, shift, method, seed) kept for ECE, AUROC, AURC, conformal


def prob_hists(p, mask, C):
    """Per-chip histograms (B, 2C, HIST_BINS) of predicted probabilities over labelled pixels:
    rows 0..C-1 = probability of the true class, split by true class; rows C..2C-1 = probability of
    class c (all pixels). Enough to recompute conformal coverage and set size offline for any
    threshold and any calibration split (paper/scripts/conformal_resplit.py)."""
    B = p.shape[0]
    out = torch.zeros(B, 2 * C, HIST_BINS, dtype=torch.int32)
    for b in range(B):
        v = mask[b] != 255
        if not v.any():
            continue
        y = mask[b][v].long()
        pb = p[b][:, v]                                   # (C, n)
        bins = (pb.clamp(0, 1 - 1e-7) * HIST_BINS).long()
        pt = bins.gather(0, y[None])[0]
        for c in range(C):
            out[b, c] = torch.bincount(pt[y == c], minlength=HIST_BINS).cpu()
            out[b, C + c] = torch.bincount(bins[c], minlength=HIST_BINS).cpu()
    return out


def evaluate_loader(dl, device, shift, models, methods, temps, mc, otsu, C, max_batches, tag, hists=None):
    """One pass over a loader: every method updates its own accumulator. Returns {(method, seed): acc}, chip rows.
    hists: optional dict; if given, per-chip probability histograms of the ensemble methods are appended to it."""
    accs, chips = {}, []
    # spread the pixel subsample of PixelAccumulator over every batch (it stops sampling once full, so a
    # fixed per-batch quota would leave the last batches, i.e. the last events, out of the pixel metrics)
    n_batches = min(len(dl), max_batches) if max_batches else len(dl)
    per_batch = max(1, PIXEL_BUDGET // max(1, n_batches))
    for i, b in enumerate(dl):
        b = apply_shift(to_device(b, device), shift)
        logits = forward_all(models, b) if models else []
        for meth in methods:
            if meth in BASELINES:
                outs = {"none": otsu.predict(b, per_chip=meth == "otsu_chip")[None]}
            else:
                outs = method_probs(models, logits, b, temps, meth, mc)
            for seed, p in outs.items():
                sc = scores_from_samples(p)
                key = (meth, seed)
                if key not in accs:
                    accs[key] = PixelAccumulator(C, max_pixels=PIXEL_BUDGET, per_batch=per_batch)
                accs[key].add(sc, b["mask"])
                chips += chip_rows(sc, b["mask"], b["meta"], {**tag, "shift": shift, "method": meth, "seed": seed})
                if hists is not None and meth.startswith("ensemble"):
                    h = hists.setdefault(meth, {"hist": [], "chip": [], "event": []})
                    h["hist"].append(prob_hists(sc["mean"], b["mask"], C))
                    h["chip"] += [m.get("chip") for m in b["meta"]]
                    h["event"] += [m.get("event", "") for m in b["meta"]]
        if max_batches and i + 1 >= max_batches:
            break
    return accs, chips


def save_hists(out, domain, hists):
    if not hists:
        return
    arrs = {}
    for meth, h in hists.items():
        arrs[f"{meth}_hist"] = torch.cat(h["hist"]).numpy()
        arrs[f"{meth}_chip"] = np.array([str(c) for c in h["chip"]])
        arrs[f"{meth}_event"] = np.array([str(e) for e in h["event"]])
    np.savez_compressed(out / f"hists_{domain}.npz", **arrs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="config with data.val (ID calibration) and data.eval domains")
    ap.add_argument("--ckpt", nargs="*", default=[], help="checkpoints (seeds of one model); none = baselines only")
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", nargs="*", default=MODEL_METHODS)
    ap.add_argument("--shifts", nargs="*", default=DEFAULT_SHIFTS)
    ap.add_argument("--mc", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.1, help="conformal miscoverage target")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-batches", type=int, default=None, help="cap per domain (quick runs)")
    ap.add_argument("--max-chips", type=int, default=None,
                    help="evaluate a fixed sample of at most this many chips per domain, spread evenly over events "
                         "(same sample for every model, shift and method)")
    ap.add_argument("--grid", type=int, default=None, help="only chips on a non-overlapping grid (e.g. 256)")
    ap.add_argument("--val-chips", type=int, default=1000, help="validation chips for temperature / conformal fits")
    ap.add_argument("--hist", action="store_true",
                    help="also save per-chip probability histograms (clean inputs, ensemble methods) to hists_<domain>.npz")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config(a.config, a.set)
    models, train_cfg = load_models(a.ckpt, device) if a.ckpt else ([], cfg)
    # normalise S2 exactly as the checkpoints were trained (older runs used the built-in defaults)
    if train_cfg["data"].get("s2_stats"):
        set_s2_stats(**train_cfg["data"]["s2_stats"])
    C = cfg["model"].get("n_classes", 3)
    methods = [m for m in a.methods if m in BASELINES or (models and (len(models) > 1 or not m.startswith("ensemble")))]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    # calibration on the in-distribution validation set
    val_ds = subsample(build_dataset(cfg["data"]["val"][0], False), a.val_chips, grid=a.grid)
    val_dl = loader(val_ds, a.batch_size, False, a.num_workers, device)
    temps = []
    for m in models:
        L, Y, n = [], [], 0
        with torch.no_grad():
            for b in val_dl:
                b = to_device(b, device)
                lg = m(b).float().permute(0, 2, 3, 1).reshape(-1, C)
                y = b["mask"].reshape(-1)
                keep = torch.nonzero(y != 255).flatten()
                keep = keep[torch.randperm(len(keep), device=keep.device)[:50_000]]
                L.append(lg[keep].cpu()); Y.append(y[keep].cpu()); n += len(keep)
                if n >= 500_000:
                    break
        temps.append(TemperatureScaler().fit(torch.cat(L), torch.cat(Y)))
    otsu = OtsuBaseline()
    if any(m in BASELINES for m in methods):
        for b in val_dl:
            otsu.update_fit(to_device(b, device))
        otsu.finish_fit()
    hv = {} if a.hist else None
    accs, _ = evaluate_loader(val_dl, device, "clean", models, methods, temps, a.mc, otsu, C, a.max_batches,
                              {"domain": "val"}, hv)
    save_hists(out, "val", hv)
    qs = {f"{m}/{s}": conformal_threshold(acc.true_class_probs(), a.alpha) for (m, s), acc in accs.items()}
    (out / "calibration.json").write_text(json.dumps(
        {"temperatures": temps, "conformal_q": qs, "alpha": a.alpha, "otsu_global_db": otsu.global_t,
         "checkpoints": a.ckpt, "val_chips": len(val_ds)}, indent=2))
    print(f"temperatures {[round(t, 3) for t in temps]}; otsu threshold {otsu.global_t}", flush=True)

    rows, chips = [], []
    for entry in cfg["data"]["eval"]:
        try:
            ds = build_dataset(entry, False)
        except (FileNotFoundError, OSError) as e:
            print(f"skip eval domain {entry.get('domain', entry.get('name'))}: {e}")
            continue
        if len(ds) == 0:
            print(f"skip eval domain {ds.domain}: no chips found")
            continue
        ds = subsample(ds, a.max_chips, grid=a.grid)
        dl = loader(ds, a.batch_size, False, a.num_workers, device)
        for shift in a.shifts:
            hd = {} if (a.hist and shift == "clean") else None
            accs, ch = evaluate_loader(dl, device, shift, models, methods, temps, a.mc, otsu, C, a.max_batches,
                                       {"domain": ds.domain}, hd)
            save_hists(out, ds.domain, hd)
            chips += ch
            for (meth, seed), acc in accs.items():
                res = acc.result(qs.get(f"{meth}/{seed}"))
                rows.append({"domain": ds.domain, "shift": shift, "method": meth, "seed": seed, "n_chips": len(ds), **res})
                print(f"{ds.domain:22s} {shift:12s} {meth:13s} {seed:5s} iou_flood {res.get('iou_flood', float('nan')):.3f} "
                      f"ece {res.get('ece', float('nan')):.3f} auroc_err {res.get('auroc_err_entropy', float('nan')):.3f} "
                      f"iou_flood@80%cov {res.get('iou_flood_cov80', float('nan')):.3f}", flush=True)
            pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
            pd.DataFrame(chips).to_csv(out / "chips.csv.gz", index=False)
    print(f"wrote {out / 'results.csv'} and chips.csv.gz")


if __name__ == "__main__":
    main()
