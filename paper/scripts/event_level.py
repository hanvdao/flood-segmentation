"""Event-level and robustness-of-inference analyses for the paper revision, from existing per-chip counts.

    python paper/scripts/event_level.py        # from the repository root; ~5-10 min on CPU

Reads docs/results_full/<model>/chips.csv.gz and writes docs/results_full/event_level/*.csv:
    event_macro.csv     per domain x shift x model x method: pooled IoU, event-macro mean and median IoU,
                        each with a hierarchical (activation -> tile) bootstrap 95% interval
    paired_hier.csv     paired differences (mid - s1, early - s1, mid - early) under the hierarchical bootstrap,
                        two-sided bootstrap p, and Holm-adjusted p over all comparisons in the table
    within_model.csv    shift minus clean, within one model (e.g. mid fusion without DEM - mid fusion clean)
    flood_errors.csv    flood precision, recall, share of misses vs false alarms
    chip_failure_sens.csv  AUROC of chip mean entropy for failed chips at several failure thresholds,
                        and Spearman of chip entropy vs chip flood IoU among flood chips
Hierarchical bootstrap: resample activations with replacement, then tiles with replacement inside each drawn
activation, then keep all chips of the drawn tiles. For domains with few activations (Vietnam: 5) the interval
is wide and itself unstable; it describes variation over events like these, not a population of floods.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "docs" / "results_full"
OUT = RES / "event_level"
B = 1000
MODELS = ["s1_only", "early_all", "mid_all", "otsu"]


def tile_of(chip):
    return str(chip).rsplit("_", 2)[0].replace("_label", "")


def load():
    out = []
    for m in MODELS:
        c = pd.read_csv(RES / m / "chips.csv.gz")
        c["model"] = m
        out.append(c)
    c = pd.concat(out, ignore_index=True)
    c["tile"] = c["chip"].map(tile_of)
    c["activation"] = c["event"].astype(str).str.split("-").str[0]
    c["seed"] = c["seed"].astype(str)
    return c


def hier_index(act, tile, rng, b=B):
    """Return list of row-index arrays. act, tile: arrays per row."""
    acts = np.unique(act)
    by_act = {a: {} for a in acts}
    for i, (a, t) in enumerate(zip(act, tile)):
        by_act[a].setdefault(t, []).append(i)
    by_act = {a: [np.array(v) for v in d.values()] for a, d in by_act.items()}
    out = []
    for _ in range(b):
        rows, labels = [], []
        for k, a in enumerate(rng.choice(acts, len(acts), replace=True)):
            tiles = by_act[a]
            for j in rng.integers(0, len(tiles), len(tiles)):
                rows.append(tiles[j]); labels.append(np.full(len(tiles[j]), k))
        out.append((np.concatenate(rows), np.concatenate(labels)))
    return out


def stats(tp, fp, fn, lab):
    """tp/fp/fn: (n, seeds). lab: event label per row. Returns pooled, macro mean, macro median (mean over seeds)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        pooled = np.nanmean(tp.sum(0) / (tp.sum(0) + fp.sum(0) + fn.sum(0)))
        per = []
        for k in np.unique(lab):
            s = lab == k
            d = tp[s].sum(0) + fp[s].sum(0) + fn[s].sum(0)
            if (tp[s].sum(0) + fn[s].sum(0)).sum() > 0:  # events without reference flood are skipped
                per.append(tp[s].sum(0) / d)
        per = np.array(per)
        return pooled, np.nanmean(np.nanmean(per, 0)), np.nanmean(np.nanmedian(per, 0))


def matrices(sub):
    piv = {k: sub.pivot_table(index="chip", columns="seed", values=f"{k}_f", aggfunc="sum") for k in ("tp", "fp", "fn")}
    idx = piv["tp"].dropna().index
    meta = sub.drop_duplicates("chip").set_index("chip").loc[idx]
    return idx, meta["activation"].to_numpy(), meta["tile"].to_numpy(), [piv[k].loc[idx].to_numpy(float) for k in ("tp", "fp", "fn")]


def ci(a):
    a = np.asarray(a, float)
    return np.nanpercentile(a, 2.5), np.nanpercentile(a, 97.5)


def event_macro(c):
    rows = []
    sel = c[c["method"].isin(["single", "ensemble", "otsu_global", "otsu_chip"])]
    for (dom, shift), g in sel.groupby(["domain", "shift"]):
        if shift not in ("clean", "drop_s1_pre", "s2_clouds", "drop_dem", "only_s1"):
            continue
        for (model, meth), sub in g.groupby(["model", "method"]):
            idx, act, tile, (tp, fp, fn) = matrices(sub)
            _, lab0 = np.unique(act, return_inverse=True)
            est = stats(tp, fp, fn, lab0)
            bs = np.array([stats(tp[r], fp[r], fn[r], l) for r, l in hier_index(act, tile, np.random.default_rng(0))])
            row = {"domain": dom, "shift": shift, "model": model, "method": meth, "n_activations": len(np.unique(act)),
                   "n_tiles": len(np.unique(tile)), "n_chips": len(idx)}
            for j, name in enumerate(("pooled", "macro_mean", "macro_median")):
                lo, hi = ci(bs[:, j])
                row.update({name: est[j], f"{name}_lo": lo, f"{name}_hi": hi})
            rows.append(row)
            print(dom, shift, model, meth, {k: round(v, 3) for k, v in row.items() if isinstance(v, float)}, flush=True)
    return pd.DataFrame(rows)


def paired(c, pairs, sel_fn, label):
    rows = []
    for key, (ga, gb) in sel_fn(c):
        ia, act, tile, ma = matrices(ga)
        ib, _, _, mb = matrices(gb)
        common = ia.intersection(ib)
        sa, sb = ia.get_indexer(common), ib.get_indexer(common)
        act, tile = act[sa], tile[sa]
        _, lab0 = np.unique(act, return_inverse=True)

        def diff(r, l):
            a = stats(*(m[sa][r] for m in ma), l)
            b = stats(*(m[sb][r] for m in mb), l)
            return a[0] - b[0], a[1] - b[1]
        est = diff(np.arange(len(common)), lab0)
        bs = np.array([diff(r, l) for r, l in hier_index(act, tile, np.random.default_rng(1))])
        row = dict(key)
        for j, name in enumerate(("pooled", "macro")):
            lo, hi = ci(bs[:, j])
            p = 2 * min(np.mean(bs[:, j] <= 0), np.mean(bs[:, j] >= 0))
            row.update({f"diff_{name}": est[j], f"{name}_lo": lo, f"{name}_hi": hi, f"p_{name}": min(1.0, p)})
        rows.append(row)
        print(label, row, flush=True)
    return pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def between_models(c):
    single = c[c["method"] == "single"]
    pairs = [("mid_all", "s1_only"), ("early_all", "s1_only"), ("mid_all", "early_all")]
    shifts = ["clean", "drop_s1_pre", "drop_s2_pre", "s2_clouds", "only_s1", "drop_dem"]

    def gen(c):
        for (dom, shift), g in single.groupby(["domain", "shift"]):
            if shift not in shifts:
                continue
            for a, b in pairs:
                yield {"domain": dom, "shift": shift, "comparison": f"{a} - {b}"}, (g[g.model == a], g[g.model == b])
    d = paired(c, pairs, gen, "pair")
    d["p_pooled_holm"] = holm(d["p_pooled"])
    d["p_macro_holm"] = holm(d["p_macro"])
    return d


def within_model(c):
    single = c[c["method"] == "single"]

    def gen(c):
        for dom, g in single.groupby("domain"):
            for model in ("early_all", "mid_all", "s1_only"):
                gm = g[g.model == model]
                for shift in ("drop_dem", "dem_noise", "s2_clouds", "drop_s2_pre", "drop_s1_pre", "only_s1"):
                    if model == "s1_only" and shift != "drop_s1_pre":
                        continue
                    yield ({"domain": dom, "model": model, "comparison": f"{shift} - clean"},
                           (gm[gm["shift"] == shift], gm[gm["shift"] == "clean"]))
    d = paired(c, None, gen, "within")
    d["p_pooled_holm"] = holm(d["p_pooled"])
    return d


def flood_errors(c):
    rows = []
    sel = c[(c["shift"] == "clean") & c["method"].isin(["ensemble", "otsu_global"])]
    for (dom, model, meth), g in sel.groupby(["domain", "model", "method"]):
        tp, fp, fn = g["tp_f"].sum(), g["fp_f"].sum(), g["fn_f"].sum()
        rows.append({"domain": dom, "model": model, "method": meth, "precision": tp / (tp + fp), "recall": tp / (tp + fn),
                     "miss_share_of_errors": fn / (fp + fn)})
    vn = sel[sel.domain.str.contains("vietnam")]
    for (act, model, meth), g in vn.groupby(["activation", "model", "method"]):
        tp, fp, fn = g["tp_f"].sum(), g["fp_f"].sum(), g["fn_f"].sum()
        rows.append({"domain": f"vietnam:{act}", "model": model, "method": meth, "precision": tp / (tp + fp),
                     "recall": tp / (tp + fn), "miss_share_of_errors": fn / (fp + fn)})
    return pd.DataFrame(rows)


def chip_failure_sens(c):
    from scipy.stats import rankdata, spearmanr

    def auroc(score, positive):  # same definition as floodseg.uncertainty.auroc (no torch import needed)
        score, positive = np.asarray(score, float), np.asarray(positive, bool)
        n_pos, n_neg = positive.sum(), (~positive).sum()
        r = rankdata(score)
        return float((r[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    rows = []
    sel = c[(c["shift"] == "clean") & c["method"].isin(["single", "ensemble", "mcd"])]
    for (dom, model, meth), g in sel.groupby(["domain", "model", "method"]):
        g = g[g["seed"].isin(["seed0", "all"])]
        has = (g["tp_f"] + g["fn_f"]) > 0.02 * g["n_valid"]
        ciou = g["tp_f"] / (g["tp_f"] + g["fp_f"] + g["fn_f"]).replace(0, np.nan)
        row = {"domain": dom, "model": model, "method": meth, "n_flood_chips": int(has.sum()),
               "spearman_entropy_vs_flood_iou": spearmanr(g.loc[has, "mean_entropy"], ciou[has]).correlation}
        for t in (0.1, 0.2, 0.3, 0.5):
            f = ciou[has] < t
            row[f"auroc_fail_lt{t}"] = auroc(g.loc[has, "mean_entropy"].to_numpy(), f.to_numpy()) if 0 < f.sum() < len(f) else np.nan
            row[f"share_fail_lt{t}"] = float(f.mean())
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    c = load()
    which = sys.argv[1:] or ["errors", "chip", "macro", "pairs", "within"]
    if "errors" in which:
        flood_errors(c).to_csv(OUT / "flood_errors.csv", index=False)
    if "chip" in which:
        chip_failure_sens(c).to_csv(OUT / "chip_failure_sens.csv", index=False)
    if "macro" in which:
        event_macro(c).to_csv(OUT / "event_macro.csv", index=False)
    if "pairs" in which:
        between_models(c).to_csv(OUT / "paired_hier.csv", index=False)
    if "within" in which:
        within_model(c).to_csv(OUT / "within_model.csv", index=False)
