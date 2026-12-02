"""Tables and figures for the Results section from floodseg.evaluate outputs.

    python scripts/summarize_results.py --results results_full --out results_full/summary

Reads <results>/<model>/results.csv and chips.csv.gz (model = s1_only, early_all, mid_all, otsu, ...).
Confidence intervals: cluster bootstrap over tiles (chips of one 1024 px tile are resampled together,
because neighbouring chips are correlated), 2000 resamples, percentile 95% CI. For seeds, the same
resampled tiles are used for every seed and the statistic is the mean over seeds, so the interval
covers test-set sampling; the seed spread is reported separately (std over seeds).
Writes:
    main_iou.csv           flood IoU (and water IoU) per model, method, domain, shift with CI and seed std
    fusion_gain.csv        paired differences (mid - s1, early - s1, mid - early) with CI
    vietnam_events.csv     flood IoU per Vietnam CEMS activation with CI
    uncertainty.csv        ECE, AUROC(error | entropy), AURC, flood IoU at 80/90% coverage, conformal coverage
    chip_uncertainty.csv   does chip-level mean entropy flag failed chips (Spearman, AUROC)
    fig_*.png              risk-coverage curves, Vietnam per-event IoU, fusion gain forest plot
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
TEXT, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
MODEL_ORDER = ["otsu", "s1_only", "early_all", "mid_all"]
MODEL_LABEL = {"otsu": "Otsu (SAR)", "s1_only": "SAR only", "early_all": "Early fusion", "mid_all": "Mid fusion"}
B = 2000
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def tile_of(chip: str) -> str:
    return str(chip).rsplit("_", 2)[0].replace("_label", "")


def load(results: Path):
    res, chips = [], []
    for d in sorted(p for p in results.iterdir() if p.is_dir() and (p / "results.csv").exists()):
        r = pd.read_csv(d / "results.csv"); r["model"] = d.name; res.append(r)
        if (d / "chips.csv.gz").exists():
            c = pd.read_csv(d / "chips.csv.gz"); c["model"] = d.name; chips.append(c)
    if not res:
        raise SystemExit(f"no results.csv under {results}")
    res = pd.concat(res, ignore_index=True)
    chips = pd.concat(chips, ignore_index=True) if chips else pd.DataFrame()
    if len(chips):
        chips["tile"] = chips["chip"].map(tile_of)
        chips["activation"] = chips["event"].astype(str).str.split("-").str[0]
        chips["seed"] = chips["seed"].astype(str)
    res["seed"] = res["seed"].astype(str)
    return res, chips


def resample_index(tiles: np.ndarray, rng, b=B):
    """List of index arrays, each a cluster bootstrap resample of rows grouped by tile."""
    uniq, inv = np.unique(tiles, return_inverse=True)
    groups = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    out = []
    for _ in range(b):
        pick = rng.integers(0, len(groups), len(groups))
        out.append(np.concatenate([groups[k] for k in pick]))
    return out


def iou(df, kind="f"):
    tp, fp, fn = df[f"tp_{kind}"].sum(), df[f"fp_{kind}"].sum(), df[f"fn_{kind}"].sum()
    return tp / (tp + fp + fn) if tp + fp + fn else np.nan


def seed_matrix(sub: pd.DataFrame, kind="f"):
    """Pivot chips x seeds of (tp, fp, fn) aligned on chip id; returns tiles, arrays (n_chips, n_seeds)."""
    piv = {k: sub.pivot_table(index="chip", columns="seed", values=f"{k}_{kind}", aggfunc="sum")
           for k in ("tp", "fp", "fn")}
    common = piv["tp"].dropna().index
    tiles = np.array([tile_of(c) for c in common])
    return tiles, {k: v.loc[common].to_numpy(float) for k, v in piv.items()}


def boot_iou(tiles, m, idx_list):
    """Point estimate (mean over seeds of pooled IoU) and 95% CI."""
    def stat(ix):
        tp, fp, fn = (m[k][ix].sum(0) for k in ("tp", "fp", "fn"))
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.nanmean(tp / (tp + fp + fn))
    full = stat(np.arange(len(tiles)))
    bs = np.array([stat(ix) for ix in idx_list])
    return full, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)


def main_table(chips, res, rng):
    rows = []
    clean_methods = ["single", "ensemble", "otsu_global", "otsu_chip"]
    for (dom, shift), g in chips[chips["method"].isin(clean_methods)].groupby(["domain", "shift"]):
        tiles_all = np.unique(g["tile"])
        for (model, meth), sub in g.groupby(["model", "method"]):
            for kind in ("f", "w"):
                tiles, m = seed_matrix(sub, kind)
                if not len(tiles):
                    continue
                idx = resample_index(tiles, np.random.default_rng(0))
                est, lo, hi = boot_iou(tiles, m, idx)
                per_seed = [iou(s, kind) for _, s in sub.groupby("seed")]
                rows.append({"domain": dom, "shift": shift, "model": model, "method": meth,
                             "metric": "iou_flood" if kind == "f" else "iou_water", "estimate": est,
                             "ci_lo": lo, "ci_hi": hi, "seed_std": np.std(per_seed, ddof=1) if len(per_seed) > 1 else np.nan,
                             "n_seeds": len(per_seed), "n_chips": len(tiles), "n_tiles": len(np.unique(tiles))})
    return pd.DataFrame(rows)


def fusion_gain(chips):
    rows = []
    pairs = [("mid_all", "s1_only"), ("early_all", "s1_only"), ("mid_all", "early_all")]
    single = chips[chips["method"] == "single"]
    for (dom, shift), g in single.groupby(["domain", "shift"]):
        for a, b in pairs:
            ga, gb = g[g["model"] == a], g[g["model"] == b]
            if ga.empty or gb.empty:
                continue
            ta, ma = seed_matrix(ga); tb, mb = seed_matrix(gb)
            common = sorted(set(ga["chip"]) & set(gb["chip"]))
            if not common:
                continue
            ia = pd.Index(ga.pivot_table(index="chip", columns="seed", values="tp_f", aggfunc="sum").dropna().index)
            ib = pd.Index(gb.pivot_table(index="chip", columns="seed", values="tp_f", aggfunc="sum").dropna().index)
            sa, sb = ia.get_indexer(common), ib.get_indexer(common)
            tiles = np.array([tile_of(c) for c in common])
            idx = resample_index(tiles, np.random.default_rng(1))

            def stat(ix):
                va = ma["tp"][sa][ix].sum(0) / (ma["tp"][sa][ix].sum(0) + ma["fp"][sa][ix].sum(0) + ma["fn"][sa][ix].sum(0))
                vb = mb["tp"][sb][ix].sum(0) / (mb["tp"][sb][ix].sum(0) + mb["fp"][sb][ix].sum(0) + mb["fn"][sb][ix].sum(0))
                return np.nanmean(va) - np.nanmean(vb)
            with np.errstate(invalid="ignore", divide="ignore"):
                est = stat(np.arange(len(common)))
                bs = np.array([stat(ix) for ix in idx])
            rows.append({"domain": dom, "shift": shift, "comparison": f"{a} - {b}", "diff_iou_flood": est,
                         "ci_lo": np.nanpercentile(bs, 2.5), "ci_hi": np.nanpercentile(bs, 97.5),
                         "p_le_0": float(np.mean(bs <= 0)), "n_chips": len(common)})
    return pd.DataFrame(rows)


def vietnam_events(chips):
    rows = []
    vn = chips[(chips["domain"].str.contains("vietnam")) & (chips["shift"] == "clean")
               & chips["method"].isin(["single", "ensemble", "otsu_global", "otsu_chip"])]
    for (act, model, meth), sub in vn.groupby(["activation", "model", "method"]):
        tiles, m = seed_matrix(sub)
        if not len(tiles):
            continue
        idx = resample_index(tiles, np.random.default_rng(2))
        est, lo, hi = boot_iou(tiles, m, idx)
        flood_px = sub[sub["seed"] == sub["seed"].iloc[0]][["tp_f", "fn_f"]].sum().sum()
        rows.append({"activation": act, "model": model, "method": meth, "iou_flood": est, "ci_lo": lo, "ci_hi": hi,
                     "n_chips": len(tiles), "n_tiles": len(np.unique(tiles)), "flood_pixels": int(flood_px)})
    return pd.DataFrame(rows)


def chip_uncertainty(chips):
    """Can a chip's mean predictive entropy flag chips where the model fails?"""
    from scipy.stats import spearmanr

    from floodseg.uncertainty import auroc

    rows = []
    sel = chips[chips["method"].isin(["single", "ensemble", "mcd"]) & (chips["shift"] == "clean")]
    for (dom, model, meth), g in sel.groupby(["domain", "model", "method"]):
        g = g[g["seed"].isin(["seed0", "all"])]
        err = g["n_wrong"] / g["n_valid"]
        has_flood = (g["tp_f"] + g["fn_f"]) > 0.02 * g["n_valid"]
        ciou = g["tp_f"] / (g["tp_f"] + g["fp_f"] + g["fn_f"]).replace(0, np.nan)
        failed = has_flood & (ciou < 0.3)
        rho = spearmanr(g["mean_entropy"], err).correlation if len(g) > 2 else np.nan
        rows.append({"domain": dom, "model": model, "method": meth, "n_chips": len(g),
                     "spearman_entropy_vs_error": rho,
                     "auroc_entropy_flags_failed_chip": auroc(g.loc[has_flood, "mean_entropy"], failed[has_flood])
                     if has_flood.sum() > 2 else np.nan,
                     "share_failed_chips": float(failed[has_flood].mean()) if has_flood.any() else np.nan})
    return pd.DataFrame(rows)


def uncertainty_table(res):
    cols = ["ece", "nll", "brier", "auroc_err_entropy", "auroc_err_mi", "aurc", "risk_cov90", "iou_flood",
            "iou_flood_cov90", "iou_flood_cov80", "conformal_coverage", "conformal_set_size"]
    r = res[~res["method"].str.startswith("otsu")]
    cols = [c for c in cols if c in r.columns]
    g = r.groupby(["domain", "shift", "model", "method"])[cols]
    out = g.mean().add_suffix("")
    sd = g.std()[["ece", "auroc_err_entropy"]].add_suffix("_seed_std") if "ece" in cols else None
    return out.join(sd).reset_index() if sd is not None else out.reset_index()


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)


def figures(res, main, ev, gain, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"s1_only": BLUE, "early_all": ORANGE, "mid_all": AQUA, "otsu": GREY}   # same as make_figures.py
    # 1. risk-coverage per domain (clean): single seed0 vs ensemble vs mcd for mid fusion, single for others
    doms = [d for d in ["geoid_test_id", "geoid_heldout_2026", "vietnam_geoid"] if d in set(res["domain"])]
    if doms and "rc_curve" in res.columns:
        fig, axes = plt.subplots(1, len(doms), figsize=(4.2 * len(doms), 3.4), sharey=True)
        axes = np.atleast_1d(axes)
        cov = np.linspace(0.05, 1.0, 20)
        for ax, d in zip(axes, doms):
            for model, meth, seed, ls in [("s1_only", "single", "seed0", "-"), ("early_all", "single", "seed0", "-"),
                                          ("mid_all", "single", "seed0", "-"), ("mid_all", "ensemble", "all", "--"),
                                          ("mid_all", "mcd", "seed0", ":")]:
                row = res[(res["domain"] == d) & (res["shift"] == "clean") & (res["model"] == model)
                          & (res["method"] == meth) & (res["seed"] == seed)]
                if row.empty or not isinstance(row["rc_curve"].iloc[0], str):
                    continue
                lab = f"{MODEL_LABEL[model]}" + ("" if meth == "single" else f" ({meth})")
                ax.plot(cov, json.loads(row["rc_curve"].iloc[0]), ls, color=colors[model], lw=2, label=lab)
            ax.set_title(d.replace("_", " "), fontsize=10, color=TEXT)
            ax.set_xlabel("coverage (most confident pixels kept)", fontsize=9, color=MUTED)
            _style(ax)
        axes[0].set_ylabel("pixel error rate", fontsize=9, color=MUTED)
        axes[-1].legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(out / "fig_risk_coverage.png", dpi=200); plt.close(fig)
    # 2. Vietnam per-event flood IoU with CI
    if len(ev):
        e = ev[ev["method"].isin(["single", "otsu_global"])]
        acts = sorted(e["activation"].unique())
        models = [m for m in MODEL_ORDER if m in set(e["model"])]
        fig, ax = plt.subplots(figsize=(1.6 + 1.3 * len(acts), 3.4))
        w = 0.8 / max(1, len(models))
        for k, m in enumerate(models):
            sub = e[e["model"] == m].set_index("activation").reindex(acts)
            x = np.arange(len(acts)) + (k - (len(models) - 1) / 2) * w
            ax.bar(x, sub["iou_flood"], w * 0.9, color=colors[m], label=MODEL_LABEL[m])
            ax.errorbar(x, sub["iou_flood"], yerr=[sub["iou_flood"] - sub["ci_lo"], sub["ci_hi"] - sub["iou_flood"]],
                        fmt="none", ecolor=TEXT, elinewidth=0.8, capsize=2)
        n = e.groupby("activation")["n_tiles"].max().reindex(acts)
        ax.set_xticks(np.arange(len(acts)), [f"{a}\n{int(t)} tiles" for a, t in zip(acts, n)], fontsize=8)
        ax.set_ylabel("flood IoU (95% CI)", fontsize=9, color=MUTED); ax.set_ylim(0, 1)
        _style(ax); ax.legend(frameon=False, fontsize=8, ncol=len(models), loc="upper left")
        fig.tight_layout(); fig.savefig(out / "fig_vietnam_events.png", dpi=200); plt.close(fig)
    # 3. main comparison: clean flood IoU with 95% CI per domain (Otsu, three models, mid-fusion ensemble)
    if len(main):
        m = main[(main["shift"] == "clean") & (main["metric"] == "iou_flood")]
        bars = [("otsu", "otsu_global", "Otsu (SAR, global threshold)"), ("s1_only", "single", "SAR only"),
                ("early_all", "single", "Early fusion"), ("mid_all", "single", "Mid fusion"),
                ("mid_all", "ensemble", "Mid fusion, 3-seed ensemble")]
        bars = [b for b in bars if not m[(m["model"] == b[0]) & (m["method"] == b[1])].empty]
        doms = [d for d in ["geoid_test_id", "geoid_heldout_2026", "vietnam_geoid"] if d in set(m["domain"])]
        fig, ax = plt.subplots(figsize=(7.2, 3.2))
        w = 0.8 / max(1, len(bars))
        for k, (mod, meth, lab) in enumerate(bars):
            sub = m[(m["model"] == mod) & (m["method"] == meth)].set_index("domain").reindex(doms)
            x = np.arange(len(doms)) + (k - (len(bars) - 1) / 2) * w
            c = colors[mod]
            ax.bar(x, sub["estimate"], w * 0.9, color=c, label=lab, alpha=0.55 if meth == "ensemble" else 1.0,
                   hatch="//" if meth == "ensemble" else None, edgecolor="white" if meth != "ensemble" else c)
            ax.errorbar(x, sub["estimate"], yerr=[sub["estimate"] - sub["ci_lo"], sub["ci_hi"] - sub["estimate"]],
                        fmt="none", ecolor=TEXT, elinewidth=0.8, capsize=2)
        ax.set_xticks(np.arange(len(doms)), [d.replace("_", " ") for d in doms])
        ax.set_ylabel("flood IoU (95% CI)", fontsize=9, color=MUTED); ax.set_ylim(0, 1)
        _style(ax); ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper left")
        fig.tight_layout(); fig.savefig(out / "fig_main_iou.png", dpi=200); plt.close(fig)
    # 4. calibration and error detection per uncertainty method (clean), one panel per metric
    r = res[(res["shift"] == "clean") & ~res["method"].str.startswith("otsu")]
    if len(r) and "ece" in r.columns:
        meths = [x for x in ["single", "temp", "mcd", "ensemble", "ensemble_temp"] if x in set(r["method"])]
        doms = [d for d in ["geoid_test_id", "geoid_heldout_2026", "vietnam_geoid"] if d in set(r["domain"])]
        metrics = [("ece", "ECE (lower is better)"), ("auroc_err_entropy", "AUROC: entropy flags errors"),
                   ("iou_flood_cov90", "flood IoU on 90% most confident px")]
        metrics = [mm for mm in metrics if mm[0] in r.columns]
        fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics), 3.0))
        axes = np.atleast_1d(axes)
        for ax, (col, title) in zip(axes, metrics):
            for k, d in enumerate(doms):
                sub = r[(r["domain"] == d) & (r["model"] == "mid_all")].groupby("method")[col].mean().reindex(meths)
                x = np.arange(len(meths)) + (k - (len(doms) - 1) / 2) * 0.25
                ax.bar(x, sub.values, 0.23, color=[BLUE, ORANGE, AQUA][k % 3], label=d.replace("_", " "))
            ax.set_xticks(np.arange(len(meths)), [mm.replace("_", "\n") for mm in meths], fontsize=7)
            ax.set_title(title, fontsize=9, color=TEXT); _style(ax)
        axes[0].legend(frameon=False, fontsize=7)
        fig.suptitle("Mid fusion: uncertainty methods (clean inputs)", fontsize=10, color=TEXT)
        fig.tight_layout(); fig.savefig(out / "fig_uncertainty_methods.png", dpi=200); plt.close(fig)
    # 5. fusion gain forest plot (clean + realistic shifts)
    if len(gain):
        g = gain[gain["shift"].isin(["clean", "s2_clouds", "drop_s2_pre", "only_s1"])].copy()
        g["label"] = g["domain"].str.replace("_", " ") + " | " + g["shift"] + " | " + g["comparison"]
        g = g.sort_values(["comparison", "domain", "shift"])
        fig, ax = plt.subplots(figsize=(7, 0.28 * len(g) + 1))
        y = np.arange(len(g))
        col = [AQUA if c.startswith("mid") and c.endswith("s1_only") else ORANGE if c.startswith("early") else GREY
               for c in g["comparison"]]
        ax.errorbar(g["diff_iou_flood"], y, xerr=[g["diff_iou_flood"] - g["ci_lo"], g["ci_hi"] - g["diff_iou_flood"]],
                    fmt="none", ecolor=col, elinewidth=1.5)
        ax.scatter(g["diff_iou_flood"], y, c=col, s=18, zorder=3)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_yticks(y, g["label"], fontsize=7)
        ax.set_xlabel("difference in flood IoU (95% CI)", fontsize=9, color=MUTED)
        _style(ax); ax.yaxis.grid(False); ax.xaxis.grid(True, color=GRID)
        fig.tight_layout(); fig.savefig(out / "fig_fusion_gain.png", dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_full", type=Path)
    ap.add_argument("--out", default=None, type=Path)
    ap.add_argument("--print-csv", action="store_true", help="also print the CSVs (to copy them from a log)")
    a = ap.parse_args()
    out = a.out or a.results / "summary"
    out.mkdir(parents=True, exist_ok=True)
    res, chips = load(a.results)
    rng = np.random.default_rng(0)
    main = main_table(chips, res, rng) if len(chips) else pd.DataFrame()
    gain = fusion_gain(chips) if len(chips) else pd.DataFrame()
    ev = vietnam_events(chips) if len(chips) else pd.DataFrame()
    cu = chip_uncertainty(chips) if len(chips) else pd.DataFrame()
    unc = uncertainty_table(res)
    for name, df in [("main_iou", main), ("fusion_gain", gain), ("vietnam_events", ev), ("chip_uncertainty", cu),
                     ("uncertainty", unc)]:
        df.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
    figures(res, main, ev, gain, out)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_rows", 200):
        if len(main):
            print("== flood IoU, clean (estimate [95% CI], seed std) ==")
            m = main[(main["shift"] == "clean") & (main["metric"] == "iou_flood")]
            print(m[["domain", "model", "method", "estimate", "ci_lo", "ci_hi", "seed_std", "n_chips"]].round(3).to_string(index=False))
        if len(gain):
            print("\n== fusion gain (clean) ==")
            print(gain[gain["shift"] == "clean"].round(3).to_string(index=False))
        if len(ev):
            print("\n== Vietnam per activation (clean) ==")
            print(ev.round(3).to_string(index=False))
        if len(cu):
            print("\n== chip-level uncertainty vs failure ==")
            print(cu.round(3).to_string(index=False))
    if a.print_csv:   # the Kaggle log is the easiest way to copy small tables out of a session
        for name in ("main_iou", "fusion_gain", "vietnam_events", "chip_uncertainty", "uncertainty"):
            print(f"\n===CSV {name}===")
            print((out / f"{name}.csv").read_text())
            print(f"===END {name}===")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
