"""Ablation analyses for the paper revision (Dec 2026), from the per-chip counts of the ablation evaluation.

    python paper/scripts/ablation_level.py        # from the repository root; a few minutes on CPU

Reads docs/results_abl/<run>/chips.csv.gz and results.csv (ablation runs and the *_extra re-evaluations of the
main models) and docs/results_full/<model>/chips.csv.gz (main models), and writes docs/results_abl/summary/:
    ablation_pairs.csv   paired differences under the hierarchical (activation -> tile) bootstrap, single-model
                         predictions averaged over 3 seeds, two-sided bootstrap p, Holm-adjusted over the table:
                           gate      mid_all - mid_ungated          (learned gate vs masked mean, same parameters)
                           capacity  early_r101 - early_all        (deeper early-fusion encoder)
                           capacity  mid_all - early_r101          (mid fusion vs capacity-matched early fusion)
                           dropout   early_all - early_all_nodrop  (modality dropout 0.25 vs 0)
                           dropout   s1_only - s1_only_nodrop
    ablation_iou.csv     pooled flood IoU (seed mean, single) per run x domain x shift, with the 3 seed values
    cloud_severity.csv   ensemble flood IoU per model x domain x cloud severity (0 = clean; masked = clouds filled
                         with zeros as if cloud-masked), from results.csv
The ablation evaluation re-draws the same 1,000-chip sample per domain (fixed seed, --grid 256), so chips are
paired by id; only chips present for both runs and all seeds are used.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from event_level import ci, hier_index, holm, matrices, stats, tile_of  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FULL = ROOT / "docs" / "results_full"
ABL = ROOT / "docs" / "results_abl"
OUT = ABL / "summary"
MAIN = ["s1_only", "early_all", "mid_all"]
ABLS = ["mid_ungated", "early_r101", "early_all_nodrop", "s1_only_nodrop"]
PAIRS = [("gate", "mid_all", "mid_ungated"), ("capacity", "early_r101", "early_all"),
         ("capacity", "mid_all", "early_r101"), ("dropout", "early_all", "early_all_nodrop"),
         ("dropout", "s1_only", "s1_only_nodrop")]
SHIFTS = ["clean", "drop_s1_pre", "drop_s2_pre", "s2_clouds", "drop_dem", "only_s1"]


def load_chips():
    out = []
    for m in MAIN + ABLS:
        p = (FULL if m in MAIN else ABL) / m / "chips.csv.gz"
        c = pd.read_csv(p)
        c = c[c["method"] == "single"].copy()
        c["model"] = m
        out.append(c)
    c = pd.concat(out, ignore_index=True)
    c["tile"] = c["chip"].map(tile_of)
    c["activation"] = c["event"].astype(str).str.split("-").str[0]
    c["seed"] = c["seed"].astype(str)
    return c


def ablation_iou(c):
    rows = []
    for (dom, shift, model), g in c.groupby(["domain", "shift", "model"]):
        per = g.groupby("seed")[["tp_f", "fp_f", "fn_f"]].sum()
        iou = per["tp_f"] / (per["tp_f"] + per["fp_f"] + per["fn_f"])
        rows.append({"domain": dom, "shift": shift, "model": model, "iou_flood_mean": iou.mean(),
                     "iou_flood_sd": iou.std(ddof=1), "seeds": " ".join(f"{v:.4f}" for v in iou)})
    return pd.DataFrame(rows)


def pairs(c):
    rows = []
    for (dom, shift), g in c.groupby(["domain", "shift"]):
        if shift not in SHIFTS:
            continue
        for fam, a, b in PAIRS:
            ga, gb = g[g.model == a], g[g.model == b]
            if ga.empty or gb.empty:
                continue
            ia, act, tile, ma = matrices(ga)
            ib, _, _, mb = matrices(gb)
            common = ia.intersection(ib)
            sa, sb = ia.get_indexer(common), ib.get_indexer(common)
            act, tile = act[sa], tile[sa]
            _, lab0 = np.unique(act, return_inverse=True)

            def diff(r, l):
                x = stats(*(m[sa][r] for m in ma), l)
                y = stats(*(m[sb][r] for m in mb), l)
                return x[0] - y[0], x[1] - y[1]
            est = diff(np.arange(len(common)), lab0)
            bs = np.array([diff(r, l) for r, l in hier_index(act, tile, np.random.default_rng(2))])
            row = {"family": fam, "domain": dom, "shift": shift, "comparison": f"{a} - {b}", "n_chips": len(common),
                   "n_activations": len(np.unique(act))}
            for j, name in enumerate(("pooled", "macro")):
                lo, hi = ci(bs[:, j])
                p = 2 * min(np.mean(bs[:, j] <= 0), np.mean(bs[:, j] >= 0))
                row.update({f"diff_{name}": est[j], f"{name}_lo": lo, f"{name}_hi": hi, f"p_{name}": min(1.0, p)})
            rows.append(row)
            print(row, flush=True)
    d = pd.DataFrame(rows)
    d["p_pooled_holm"] = holm(d["p_pooled"])
    d["p_macro_holm"] = holm(d["p_macro"])
    return d


def cloud_severity():
    rows = []
    runs = {"mid_all": "mid_all_extra", "early_all": "early_all_extra", "mid_ungated": "mid_ungated",
            "early_r101": "early_r101", "early_all_nodrop": "early_all_nodrop"}
    for model, run in runs.items():
        r = pd.read_csv(ABL / run / "results.csv")
        r = r[(r["method"] == "ensemble")]
        for _, x in r.iterrows():
            s = x["shift"]
            if s == "clean":
                sev, kind = 0.0, "clean"
            elif s.startswith("s2_clouds_masked"):
                sev, kind = float(s.split("@")[1]) if "@" in s else 0.4, "masked"
            elif s.startswith("s2_clouds"):
                sev, kind = float(s.split("@")[1]) if "@" in s else 0.4, "clouds"
            else:
                continue
            rows.append({"model": model, "domain": x["domain"], "kind": kind, "severity": sev,
                         "iou_flood": x["iou_flood"], "ece": x["ece"]})
    return pd.DataFrame(rows).sort_values(["domain", "model", "kind", "severity"])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or ["iou", "clouds", "pairs"]
    if "clouds" in which:
        cloud_severity().to_csv(OUT / "cloud_severity.csv", index=False)
    c = load_chips() if ("iou" in which or "pairs" in which) else None
    if "iou" in which:
        ablation_iou(c).to_csv(OUT / "ablation_iou.csv", index=False)
    if "pairs" in which:
        pairs(c).to_csv(OUT / "ablation_pairs.csv", index=False)
