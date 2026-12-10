"""Inference checks added after the Dec 10 review, from existing per-chip counts (no new model runs).

    python paper/scripts/significance.py        # from the repository root; a few minutes on CPU

1. Bootstrap p-values with finer resolution. The earlier scripts used 1,000-2,000 resamples and
   p = 2 min(P(d <= 0), P(d >= 0)), which can be exactly 0. Here every paired contrast is re-bootstrapped
   with B = 10,000 resamples (same resampling schemes: tiles for the fusion-gain table, activations then
   tiles for the hierarchical tables) and p = min(1, 2 (min(k_le, k_ge) + 1) / (B + 1)), so the smallest
   possible p is 2/10,001. Holm adjustment uses the same families as before. Point estimates and intervals
   in the existing CSVs are unchanged.
2. Vietnam per activation: for each contrast, the difference in pooled IoU within each of the five
   activations (3-seed mean) and an exact two-sided sign-flip test over the five activations
   (all 32 sign patterns). With five events the smallest attainable p is 2/32 = 0.0625.
3. Seed pairs: for the main fusion contrasts, the 9 differences between seed i of one model and seed j of
   the other, as a check that the sign does not depend on the seed.
4. Vietnam without EMSR848: pooled and event-macro flood IoU, and the main contrasts, with EMSR848 removed
   (tile bootstrap, B = 10,000).
5. Chip-level failure scores other than mean entropy that the per-chip counts allow: disagreement between
   the 3 seeds about the chip's predicted flood area (SD as a share of the chip, and coefficient of
   variation), and the predicted flood share itself (low share = many misses). Failure = ensemble chip
   flood IoU < 0.3 among chips with > 2% reference flood, as in the paper.

Writes docs/results_full/event_level/{pvalues_b10k,vn_event_contrasts,seed_pairs,vn_no848,chip_scores}.csv.
pvalues_b10k.csv holds the re-computed p for the rows of fusion_gain_holm.csv (written by make_tables.py, so
run make_tables.py once before this script), paired_hier.csv, within_model.csv and
docs/results_abl/summary/ablation_pairs.csv; make_tables.py uses them for bold type when the file exists.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from event_level import holm, tile_of  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FULL = ROOT / "docs" / "results_full"
ABL = ROOT / "docs" / "results_abl"
EV = FULL / "event_level"
B = 10_000
MAIN = ["s1_only", "early_all", "mid_all"]
ABLS = ["mid_ungated", "early_r101", "early_all_nodrop", "s1_only_nodrop"]
SEEDS = ["seed0", "seed1", "seed2"]


def load(models, methods=("single",)):
    out = []
    for m in models:
        c = pd.read_csv((FULL if m in MAIN + ["otsu"] else ABL) / m / "chips.csv.gz")
        c = c[c["method"].isin(methods)].copy()
        c["model"] = m
        out.append(c)
    c = pd.concat(out, ignore_index=True)
    c["seed"] = c["seed"].astype(str)
    c["tile"] = c["chip"].map(tile_of)
    c["activation"] = c["event"].astype(str).str.split("-").str[0]
    return c


def tile_counts(sub, chips):
    """(n_tiles, n_seeds, 3) tp/fp/fn summed per tile over the given chips; tile and activation labels."""
    s = sub[sub["chip"].isin(chips)]
    g = s.groupby(["tile", "seed"])[["tp_f", "fp_f", "fn_f"]].sum().unstack("seed")
    seeds = sorted(s["seed"].unique())
    arr = np.stack([g[k][seeds].to_numpy(float) for k in ("tp_f", "fp_f", "fn_f")], -1)
    act = s.drop_duplicates("tile").set_index("tile").loc[g.index, "activation"].to_numpy()
    return g.index.to_numpy(), act, arr


def common_chips(ga, gb):
    def full(g):
        n = g.groupby("chip")["seed"].nunique()
        return set(n[n == g["seed"].nunique()].index)
    return sorted(full(ga) & full(gb))


def weights_tile(n, rng, b=B):
    return rng.multinomial(n, np.full(n, 1 / n), size=b).astype(float)


def weights_hier(act, rng, b=B):
    """Activation -> tile bootstrap as tile weights (b, n_tiles). An activation drawn k times contributes
    k independent tile resamples, i.e. a multinomial over its tiles with k * n_tiles draws."""
    acts = np.unique(act)
    k = rng.multinomial(len(acts), np.full(len(acts), 1 / len(acts)), size=b)
    W = np.zeros((b, len(act)))
    for j, a in enumerate(acts):
        t = np.flatnonzero(act == a)
        W[:, t] = rng.multinomial(k[:, j] * len(t), np.full(len(t), 1 / len(t)))
    return W


def pooled_diff(W, A, Bm):
    """W (b, n_tiles); A, Bm (n_tiles, seeds, 3). Mean over seeds of pooled IoU, a minus b."""
    def iou(X):
        s = np.einsum("bt,tsk->bsk", W, X)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.nanmean(s[..., 0] / s.sum(-1), axis=1)
    return iou(A) - iou(Bm)


def boot_p(bs):
    bs = bs[~np.isnan(bs)]
    k = min((bs <= 0).sum(), (bs >= 0).sum())
    return min(1.0, 2 * (k + 1) / (len(bs) + 1))


def iou_of(X):
    s = X.sum(0)
    return np.nanmean(s[:, 0] / s.sum(-1))


def contrast(c, dom, shift, a, b, scheme, rng, drop=None):
    g = c[(c.domain == dom) & (c["shift"] == shift)]
    if drop:
        g = g[g.activation != drop]
    ga, gb = g[g.model == a], g[g.model == b]
    chips = common_chips(ga, gb)
    ta, act, A = tile_counts(ga, chips)
    tb, _, Bm = tile_counts(gb, chips)
    assert (ta == tb).all()
    est = iou_of(A) - iou_of(Bm)
    W = weights_tile(len(ta), rng) if scheme == "tile" else weights_hier(act, rng)
    bs = pooled_diff(W, A, Bm)
    return est, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5), boot_p(bs), (act, A, Bm)


def sign_flip_p(d):
    d = np.asarray(d, float)
    obs = abs(d.mean())
    stats = [abs((np.array(s) * d).mean()) for s in itertools.product([1, -1], repeat=len(d))]
    return float(np.mean(np.array(stats) >= obs - 1e-12))


def per_activation(act, A, Bm):
    out = {}
    for a in np.unique(act):
        s = act == a
        out[a] = iou_of(A[s]) - iou_of(Bm[s])
    return out


def main():
    c = load(MAIN + ABLS)
    rng = np.random.default_rng(10)

    # 1a. fusion-gain table (tile bootstrap) and hierarchical paired table
    fg = pd.read_csv(EV / "fusion_gain_holm.csv")
    ph = pd.read_csv(EV / "paired_hier.csv")
    vn_rows = []
    for df, scheme in ((fg, "tile"), (ph, "hier")):
        ps = []
        for _, r in df.iterrows():
            a, b = r["comparison"].split(" - ")
            est, lo, hi, p, (act, A, Bm) = contrast(c, r["domain"], r["shift"], a, b, scheme, rng)
            ps.append(p)
            if scheme == "hier" and r["domain"] == "vietnam_geoid":
                vn_rows.append(("fusion", r["shift"], r["comparison"], est, act, A, Bm))
        df["p_b10k"] = ps
        df["p_holm_b10k"] = holm(df["p_b10k"].to_numpy())
    pv = [fg.assign(table="fusion_gain_tile")[["table", "domain", "shift", "comparison", "p_b10k", "p_holm_b10k"]],
          ph.assign(table="paired_hier")[["table", "domain", "shift", "comparison", "p_b10k", "p_holm_b10k"]]]
    print("fusion gain: Holm<0.05 old/new", int((fg.p_holm < 0.05).sum()), int((fg.p_holm_b10k < 0.05).sum()),
          "| hier old/new", int((ph.p_pooled_holm < 0.05).sum()), int((ph.p_holm_b10k < 0.05).sum()), flush=True)

    # 1b. within-model shifts (hierarchical)
    wm = pd.read_csv(EV / "within_model.csv")
    ps = []
    for _, r in wm.iterrows():
        shift = r["comparison"].split(" - ")[0]
        g = c[(c.domain == r["domain"]) & (c.model == r["model"])]
        x = g[g["shift"] == shift].assign(model="a")
        y = g[g["shift"] == "clean"].assign(model="b")
        z = pd.concat([x, y]).assign(shift="z")
        ps.append(contrast(z, r["domain"], "z", "a", "b", "hier", rng)[3])
    wm["p_b10k"] = ps
    wm["p_holm_b10k"] = holm(np.array(ps))
    pv.append(wm.assign(table="within_model")[["table", "domain", "model", "comparison", "p_b10k", "p_holm_b10k"]])
    print("within: Holm<0.05 old/new", int((wm.p_pooled_holm < 0.05).sum()), int((wm.p_holm_b10k < 0.05).sum()), flush=True)

    # 1c. ablation contrasts (hierarchical)
    ab = pd.read_csv(ABL / "summary" / "ablation_pairs.csv")
    ps = []
    for _, r in ab.iterrows():
        a, b = r["comparison"].split(" - ")
        est, lo, hi, p, (act, A, Bm) = contrast(c, r["domain"], r["shift"], a, b, "hier", rng)
        ps.append(p)
        if r["domain"] == "vietnam_geoid":
            vn_rows.append((r["family"], r["shift"], r["comparison"], est, act, A, Bm))
    ab["p_b10k"] = ps
    ab["p_holm_b10k"] = holm(np.array(ps))
    pv.append(ab.assign(table="ablation")[["table", "family", "domain", "shift", "comparison", "p_b10k", "p_holm_b10k"]])
    pd.concat(pv, ignore_index=True).to_csv(EV / "pvalues_b10k.csv", index=False)
    print("ablation: Holm<0.05 old/new", int((ab.p_pooled_holm < 0.05).sum()), int((ab.p_holm_b10k < 0.05).sum()), flush=True)

    # 2. Vietnam per-activation differences + exact sign-flip test
    rows = []
    for fam, shift, comp, est, act, A, Bm in vn_rows:
        per = per_activation(act, A, Bm)
        d = np.array(list(per.values()))
        row = {"family": fam, "shift": shift, "comparison": comp, "diff_pooled": est,
               "n_positive": int((d > 0).sum()), "n_events": len(d), "mean_event_diff": d.mean(),
               "p_signflip": sign_flip_p(d)}
        row.update({f"d_{k}": v for k, v in per.items()})
        rows.append(row)
    pd.DataFrame(rows).to_csv(EV / "vn_event_contrasts.csv", index=False)

    # 3. seed pairs for the main fusion contrasts (pooled IoU per seed, all 9 cross pairs)
    rows = []
    for (dom, shift), g in c[c.model.isin(MAIN)].groupby(["domain", "shift"]):
        if shift not in ("clean", "drop_s1_pre", "drop_s2_pre", "s2_clouds", "only_s1", "drop_dem"):
            continue
        for a, b in (("mid_all", "s1_only"), ("early_all", "s1_only"), ("mid_all", "early_all")):
            chips = common_chips(g[g.model == a], g[g.model == b])
            def seed_iou(m):
                s = g[(g.model == m) & g.chip.isin(chips)].groupby("seed")[["tp_f", "fp_f", "fn_f"]].sum()
                return (s.tp_f / s.sum(axis=1)).reindex(SEEDS).to_numpy()
            ia, ib = seed_iou(a), seed_iou(b)
            d = np.array([x - y for x in ia for y in ib])
            rows.append({"domain": dom, "shift": shift, "comparison": f"{a} - {b}", "n_pairs": len(d),
                         "n_positive": int((d > 0).sum()), "min": d.min(), "max": d.max(), "mean": d.mean()})
    pd.DataFrame(rows).to_csv(EV / "seed_pairs.csv", index=False)

    # 4. Vietnam without EMSR848
    rows = []
    allm = load(MAIN + ["otsu"], methods=("single", "ensemble", "otsu_global"))
    vn = allm[(allm.domain == "vietnam_geoid")]
    for drop in (None, "EMSR848", "EMSR754"):
        g0 = vn if drop is None else vn[vn.activation != drop]
        for (shift, model, meth), g in g0.groupby(["shift", "model", "method"]):
            if shift not in ("clean", "drop_s1_pre", "s2_clouds"):
                continue
            seeds = g.groupby("seed")[["tp_f", "fp_f", "fn_f"]].sum()
            pooled = float((seeds.tp_f / seeds.sum(axis=1)).mean())
            ev = g.groupby(["activation", "seed"])[["tp_f", "fp_f", "fn_f"]].sum()
            ev = (ev.tp_f / ev.sum(axis=1)).groupby("activation").mean()
            rows.append({"without": drop or "none", "shift": shift, "model": model, "method": meth,
                         "pooled_iou": pooled, "macro_iou": ev.mean(), "n_events": len(ev)})
    for drop in ("EMSR848",):
        for shift in ("clean", "drop_s1_pre", "s2_clouds"):
            for a, b in (("mid_all", "s1_only"), ("early_all", "s1_only"), ("mid_all", "early_all")):
                est, lo, hi, p, _ = contrast(c, "vietnam_geoid", shift, a, b, "tile", rng, drop=drop)
                rows.append({"without": drop, "shift": shift, "model": f"{a} - {b}", "method": "single",
                             "pooled_iou": est, "ci_lo": lo, "ci_hi": hi, "p_tile_b10k": p})
            for fam, a, b in (("gate", "mid_all", "mid_ungated"), ("capacity", "mid_all", "early_r101"),
                              ("dropout", "early_all", "early_all_nodrop")):
                est, lo, hi, p, _ = contrast(c, "vietnam_geoid", shift, a, b, "tile", rng, drop=drop)
                rows.append({"without": drop, "shift": shift, "model": f"{a} - {b}", "method": "single",
                             "pooled_iou": est, "ci_lo": lo, "ci_hi": hi, "p_tile_b10k": p})
    pd.DataFrame(rows).to_csv(EV / "vn_no848.csv", index=False)

    # 5. chip-level failure scores
    from scipy.stats import rankdata

    def auroc(score, pos):
        score, pos = np.asarray(score, float), np.asarray(pos, bool)
        r = rankdata(score)
        npos, nneg = pos.sum(), (~pos).sum()
        return float((r[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg)) if npos and nneg else np.nan
    ens = load(MAIN, methods=("ensemble",))
    rows = []
    for (dom, model), g in c[(c["shift"] == "clean") & c.model.isin(MAIN)].groupby(["domain", "model"]):
        area = g.assign(pred=g.tp_f + g.fp_f).pivot_table(index="chip", columns="seed", values="pred")
        nv = g.drop_duplicates("chip").set_index("chip")["n_valid"].loc[area.index]
        e = ens[(ens.domain == dom) & (ens["shift"] == "clean") & (ens.model == model)].set_index("chip").loc[area.index]
        has = (e.tp_f + e.fn_f) > 0.02 * e.n_valid
        ciou = e.tp_f / (e.tp_f + e.fp_f + e.fn_f).replace(0, np.nan)
        fail = (ciou < 0.3)[has]
        scores = {"mean_entropy": e.mean_entropy, "seed_area_sd": area.std(axis=1) / nv,
                  "seed_area_cv": area.std(axis=1) / area.mean(axis=1).replace(0, np.nan),
                  "pred_flood_share": (e.tp_f + e.fp_f) / e.n_valid}
        row = {"domain": dom, "model": model, "n_flood_chips": int(has.sum()), "share_failed": float(fail.mean())}
        for k, s in scores.items():
            row[f"auroc_{k}"] = auroc(s[has].fillna(0), fail)
        rows.append(row)
    pd.DataFrame(rows).to_csv(EV / "chip_scores.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
