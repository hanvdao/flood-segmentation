"""Build the LaTeX tables of the paper from the evaluation outputs in docs/results_full.

    python paper/scripts/make_tables.py            # from the repository root

Every number in paper/tables/*.tex comes from these CSVs; rerun after re-evaluating.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "docs" / "results_full"
OUT = ROOT / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

DOMAINS = [("geoid_test_id", "ID test"), ("geoid_heldout_2026", "Held-out 2026"), ("vietnam_geoid", "Vietnam")]
MODELS = [("s1_only", "SAR-only"), ("early_all", "Early fusion"), ("mid_all", "Mid fusion")]
SHIFTS = [("clean", "Clean"), ("drop_s1_pre", "No pre-event S1"), ("drop_s2_pre", "No S2"),
          ("drop_dem", "No DEM"), ("only_s1", "SAR inputs only"), ("s2_clouds", "Clouds on S2 (40\\%)"),
          ("s1_speckle", "Extra S1 speckle"), ("misregister", "Misregistration (3 px)"),
          ("dem_noise", "DEM noise")]


PV_FILE = RES / "event_level" / "pvalues_b10k.csv"
PV = pd.read_csv(PV_FILE) if PV_FILE.exists() else None


def holm_p(table, fallback, **keys):
    """Holm-adjusted p from the 10,000-resample re-run (paper/scripts/significance.py) when available."""
    if PV is None:
        return fallback
    m = PV[PV.table == table]
    for k, v in keys.items():
        m = m[m[k] == v]
    return float(m.p_holm_b10k.iloc[0]) if len(m) == 1 else fallback


def f3(x):
    return "--" if pd.isna(x) else f"{x:.3f}"


def f2(x):
    return "--" if pd.isna(x) else f"{x:.2f}"


def write(name, body):
    (OUT / name).write_text(body)
    print("wrote", OUT / name)


def main_iou():
    d = pd.read_csv(RES / "summary" / "main_iou.csv")
    d = d[(d.metric == "iou_flood") & (d["shift"] == "clean")]
    rows = [("otsu", "otsu_global", "Otsu-inspired, global threshold"), ("otsu", "otsu_chip", "Otsu-inspired, per-chip threshold")]
    for m, lab in MODELS:
        rows += [(m, "single", f"{lab} (single)"), (m, "ensemble", f"{lab} (ensemble)")]
    lines = []
    for m, meth, lab in rows:
        cells = []
        for dom, _ in DOMAINS:
            r = d[(d.domain == dom) & (d.model == m) & (d.method == meth)]
            if r.empty:
                cells.append("--"); continue
            r = r.iloc[0]
            s = f"{r.estimate:.3f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]"
            if meth == "single" and not pd.isna(r.seed_std):
                s = f"{r.estimate:.3f} $\\pm$ {r.seed_std:.3f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]"
            cells.append(s)
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        if meth == "otsu_chip" or meth == "ensemble":
            lines.append("\\midrule")
    lines = lines[:-1]
    body = ("\\begin{tabular}{l" + "c" * len(DOMAINS) + "}\n\\toprule\n"
            "Method & " + " & ".join(n for _, n in DOMAINS) + " \\\\\n\\midrule\n" + "\n".join(lines) +
            "\n\\bottomrule\n\\end{tabular}\n")
    write("main_iou.tex", body)


def robustness(doms=(("geoid_test_id", "ID test"), ("vietnam_geoid", "Vietnam")), name="robustness.tex"):
    d = pd.read_csv(RES / "summary" / "main_iou.csv")
    d = d[(d.metric == "iou_flood") & (d.method.isin(["ensemble", "otsu_global"]))]
    cols = [("otsu", "Otsu-i.")] + [(m, n.replace(" fusion", "")) for m, n in MODELS]
    head = " & ".join(f"\\multicolumn{{{len(cols)}}}{{c}}{{{n}}}" for _, n in doms)
    sub = " & ".join(" & ".join(n for _, n in cols) for _ in doms)
    cmid = " ".join(f"\\cmidrule(lr){{{2 + i * len(cols)}-{1 + (i + 1) * len(cols)}}}" for i in range(len(doms)))
    lines = []
    for s, lab in SHIFTS:
        cells = []
        for dom, _ in doms:
            vals = {}
            for m, _ in cols:
                r = d[(d.domain == dom) & (d["shift"] == s) & (d.model == m)]
                vals[m] = r.estimate.iloc[0] if len(r) else float("nan")
            best = max((v for k, v in vals.items() if k != "otsu" and not pd.isna(v)), default=None)
            for m, _ in cols:
                v = vals[m]
                cells.append(f"\\textbf{{{v:.3f}}}" if (m != "otsu" and v == best) else f3(v))
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    body = ("\\begin{tabular}{l" + "c" * (len(cols) * len(doms)) + "}\n\\toprule\n & " + head + " \\\\\n" + cmid +
            "\nShift & " + sub + " \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write(name, body)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def fusion_gain():
    """Paired differences: tile bootstrap CI; bold if Holm-adjusted p < 0.05 (over all rows shown);
    * if the hierarchical (activation -> tile) 95% interval also excludes zero."""
    d = pd.read_csv(RES / "summary" / "fusion_gain.csv")
    h = pd.read_csv(RES / "event_level" / "paired_hier.csv")
    comps = [("mid_all - s1_only", "Mid $-$ SAR"), ("early_all - s1_only", "Early $-$ SAR"), ("mid_all - early_all", "Mid $-$ Early")]
    shifts = [("clean", "Clean"), ("drop_s1_pre", "No pre-event S1"), ("drop_s2_pre", "No S2"),
              ("s2_clouds", "Clouds on S2"), ("only_s1", "SAR inputs only"), ("drop_dem", "No DEM")]
    d = d[d["shift"].isin([s for s, _ in shifts]) & d.comparison.isin([c for c, _ in comps])].copy()
    d["p2"] = (2 * np.minimum(d.p_le_0, 1 - d.p_le_0)).clip(upper=1)
    d["p_holm"] = holm(d["p2"].to_numpy())
    d.to_csv(RES / "event_level" / "fusion_gain_holm.csv", index=False)
    lines = []
    for dom, dn in DOMAINS:
        lines.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{{dn}}}}} \\\\")
        for s, sl in shifts:
            cells = []
            for c, _ in comps:
                r = d[(d.domain == dom) & (d["shift"] == s) & (d.comparison == c)]
                if r.empty:
                    cells.append("--"); continue
                r = r.iloc[0]
                txt = f"{r.diff_iou_flood:+.3f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]"
                if holm_p("fusion_gain_tile", r.p_holm, domain=dom, shift=s, comparison=c) < 0.05:
                    txt = f"\\textbf{{{txt}}}"
                hr = h[(h.domain == dom) & (h["shift"] == s) & (h.comparison == c)]
                if len(hr) and (hr.pooled_lo.iloc[0] > 0 or hr.pooled_hi.iloc[0] < 0):
                    txt += "$^{*}$"
                cells.append(txt)
            lines.append(f"\\quad {sl} & " + " & ".join(cells) + " \\\\")
    body = ("\\begin{tabular}{lccc}\n\\toprule\nShift & " + " & ".join(n for _, n in comps) +
            " \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("fusion_gain.tex", body)


def event_macro():
    d = pd.read_csv(RES / "event_level" / "event_macro.csv")
    d = d[(d["shift"] == "clean") & d.method.isin(["ensemble", "otsu_global"])]
    rows = [("otsu", "Otsu-inspired (global)")] + [(m, n + " (ensemble)") for m, n in MODELS]
    lines = []
    for m, lab in rows:
        cells = []
        for dom, _ in DOMAINS:
            r = d[(d.domain == dom) & (d.model == m)].iloc[0]
            cells += [f"{r.pooled:.3f} [{r.pooled_lo:.2f}, {r.pooled_hi:.2f}]",
                      f"{r.macro_mean:.3f} [{r.macro_mean_lo:.2f}, {r.macro_mean_hi:.2f}]", f"{r.macro_median:.3f}"]
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    n_act = [int(d[d.domain == dom].n_activations.iloc[0]) for dom, _ in DOMAINS]
    head = " & ".join(f"\\multicolumn{{3}}{{c}}{{{n} ({k} activations)}}" for (_, n), k in zip(DOMAINS, n_act))
    cmid = " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(3))
    body = ("\\begin{tabular}{l" + "c" * 9 + "}\n\\toprule\n & " + head + " \\\\\n" + cmid + "\nMethod & " +
            " & ".join(["Pooled", "Event mean", "Median"] * 3) + " \\\\\n\\midrule\n" + "\n".join(lines) +
            "\n\\bottomrule\n\\end{tabular}\n")
    write("event_macro.tex", body)


def chip_failure_sens():
    d = pd.read_csv(RES / "event_level" / "chip_failure_sens.csv")
    d = d[d.method == "ensemble"]
    ts = ["0.1", "0.2", "0.3", "0.5"]
    lines = []
    for dom, dn in DOMAINS:
        for m, mn in MODELS:
            r = d[(d.domain == dom) & (d.model == m)].iloc[0]
            cells = [f"{r[f'auroc_fail_lt{t}']:.2f} ({100 * r[f'share_fail_lt{t}']:.0f}\\%)" for t in ts]
            lines.append(f"{dn}, {mn} & {int(r.n_flood_chips)} & {r.spearman_entropy_vs_flood_iou:+.2f} & " + " & ".join(cells) + " \\\\")
    body = ("\\begin{tabular}{lrc" + "c" * len(ts) + "}\n\\toprule\n & & & \\multicolumn{4}{c}{AUROC of mean entropy (share failed) at failure threshold} \\\\\n\\cmidrule(lr){4-7}\n"
            "Domain, model (ensemble) & Flood chips & $\\rho$(entropy, IoU) & " + " & ".join(f"IoU $<$ {t}" for t in ts) +
            " \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("chip_failure_sens.tex", body)


def flood_errors():
    d = pd.read_csv(RES / "event_level" / "flood_errors.csv")
    d = d[d.domain.str.startswith("vietnam:") & (d.model.isin(["mid_all", "s1_only"]))]
    lines = []
    for act in sorted(d.domain.unique()):
        cells = []
        for m in ("s1_only", "mid_all"):
            r = d[(d.domain == act) & (d.model == m)].iloc[0]
            cells += [f"{r.precision:.2f}", f"{r.recall:.2f}", f"{100 * r.miss_share_of_errors:.0f}"]
        lines.append(f"{act.split(':')[1]} & " + " & ".join(cells) + " \\\\")
    body = ("\\begin{tabular}{lcccccc}\n\\toprule\n & \\multicolumn{3}{c}{SAR-only (ensemble)} & \\multicolumn{3}{c}{Mid fusion (ensemble)} \\\\\n"
            "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}\nActivation & Precision & Recall & Misses (\\% of errors) & Precision & Recall & Misses (\\% of errors) \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("flood_errors.tex", body)


def vietnam_events():
    d = pd.read_csv(RES / "summary" / "vietnam_events.csv")
    ev = pd.read_csv(RES / "dataset" / "events.csv")
    names = {"EMSR399": "Can Tho, Mekong Delta, Oct 2019", "EMSR450": "TS Sinlaku, N.-central, Aug 2020",
             "EMSR754": "Typhoon Yagi, north, Sep 2024", "EMSR844": "Cau/Thuong rivers, north, Oct 2025",
             "EMSR848": "Central Vietnam, late Oct 2025"}
    cols = [("otsu", "otsu_global", "Otsu-i."), ("s1_only", "ensemble", "SAR"), ("early_all", "ensemble", "Early"),
            ("mid_all", "ensemble", "Mid")]
    lines = []
    for act in sorted(d.activation.unique()):
        g = d[d.activation == act]
        r0 = g.iloc[0]
        cells = []
        vals = []
        for m, meth, _ in cols:
            r = g[(g.model == m) & (g.method == meth)].iloc[0]
            vals.append(r.iou_flood)
            cells.append(f"{r.iou_flood:.3f}")
        best = max(vals[1:])
        cells = [f"\\textbf{{{c}}}" if (i > 0 and vals[i] == best) else c for i, c in enumerate(cells)]
        rm = g[(g.model == "mid_all") & (g.method == "ensemble")].iloc[0]
        ci = f"[{rm.ci_lo:.2f}, {rm.ci_hi:.2f}]"
        lines.append(f"{act} & {names.get(act, '')} & {int(r0.n_tiles)} & {int(r0.n_chips)} & "
                     f"{r0.flood_pixels / 1e6:.2f} & " + " & ".join(cells) + f" & {ci} \\\\")
    body = ("\\begin{tabular}{llrrrccccc}\n\\toprule\nActivation & Event (approx.) & Tiles & Chips & Flood px (M) & "
            + " & ".join(n for *_, n in cols) + " & Mid 95\\% CI \\\\\n\\midrule\n" + "\n".join(lines) +
            "\n\\bottomrule\n\\end{tabular}\n")
    write("vietnam_events.tex", body)


def uncertainty():
    d = pd.read_csv(RES / "summary" / "uncertainty.csv")
    d = d[d["shift"] == "clean"]
    meths = [("single", "Softmax"), ("temp", "+ Temp.\\ scaling"), ("mcd", "MC dropout"), ("ensemble", "Ensemble (3)"),
             ("ensemble_temp", "Ensemble + temp.")]
    lines = []
    for m, mn in MODELS:
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{mn}}}}} \\\\")
        for meth, ml in meths:
            cells = []
            for dom, _ in DOMAINS:
                r = d[(d.domain == dom) & (d.model == m) & (d.method == meth)]
                if r.empty:
                    cells += ["--", "--"]; continue
                r = r.iloc[0]
                cells += [f"{100 * r.ece:.2f}", f"{r.auroc_err_entropy:.3f}"]
            r = d[(d.domain == "vietnam_geoid") & (d.model == m) & (d.method == meth)].iloc[0]
            lines.append(f"\\quad {ml} & " + " & ".join(cells) + f" & {r.nll:.3f} \\\\")
    head = " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in DOMAINS)
    cmid = " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(3))
    body = ("\\begin{tabular}{lccccccc}\n\\toprule\n & " + head + " & Vietnam \\\\\n" + cmid +
            "\nMethod & " + " & ".join(["ECE (\\%)", "AUROC"] * 3) + " & NLL \\\\\n\\midrule\n" + "\n".join(lines) +
            "\n\\bottomrule\n\\end{tabular}\n")
    write("uncertainty.tex", body)


def conformal_selective():
    d = pd.read_csv(RES / "summary" / "uncertainty.csv")
    d = d[(d.method == "ensemble")]
    lines = []
    for s, sl in [("clean", "Clean"), ("s2_clouds", "Clouds on S2")]:
        lines.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{{sl} inputs}}}} \\\\")
        for m, mn in MODELS:
            if s != "clean" and m == "s1_only":
                continue
            cells = []
            for key, fmt in (("conformal_coverage", "{:.3f}"), ("conformal_set_size", "{:.2f}"), ("aurc", "{:.1f}")):
                for dom, _ in DOMAINS:
                    r = d[(d.domain == dom) & (d.model == m) & (d["shift"] == s)].iloc[0]
                    v = r[key] * (1000 if key == "aurc" else 1)
                    cells.append(fmt.format(v))
            lines.append(f"\\quad {mn} & " + " & ".join(cells) + " \\\\")
    head = ("\\multicolumn{3}{c}{Empirical coverage (nominal 0.90)} & \\multicolumn{3}{c}{Mean set size} & "
            "\\multicolumn{3}{c}{AURC ($\\times 10^{-3}$)}")
    short = ["ID", "2026", "VN"]
    body = ("\\begin{tabular}{l" + "c" * 9 + "}\n\\toprule\n & " + head + " \\\\\n\\cmidrule(lr){2-4} \\cmidrule(lr){5-7} \\cmidrule(lr){8-10}\nModel & "
            + " & ".join(short * 3) + " \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("conformal.tex", body)


def chip_failure():
    d = pd.read_csv(RES / "summary" / "chip_uncertainty.csv")
    lines = []
    for m, mn in MODELS:
        for meth, ml in [("single", "single"), ("mcd", "MC dropout"), ("ensemble", "ensemble")]:
            cells = []
            for dom, _ in DOMAINS:
                r = d[(d.domain == dom) & (d.model == m) & (d.method == meth)].iloc[0]
                cells += [f"{r.spearman_entropy_vs_error:.2f}", f"{r.auroc_entropy_flags_failed_chip:.2f}",
                          f"{100 * r.share_failed_chips:.0f}"]
            lines.append(f"{mn}, {ml} & " + " & ".join(cells) + " \\\\")
    head = " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for _, n in DOMAINS)
    cmid = " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(3))
    body = ("\\begin{tabular}{lccccccccc}\n\\toprule\n & " + head + " \\\\\n" + cmid + "\nModel & " +
            " & ".join(["$\\rho$", "AUROC", "Fail \\%"] * 3) + " \\\\\n\\midrule\n" + "\n".join(lines) +
            "\n\\bottomrule\n\\end{tabular}\n")
    write("chip_failure.tex", body)


def dataset():
    d = pd.read_csv(RES / "dataset" / "dataset_summary.csv")
    names = {"train": "Train (GEOID-Flood, VN excluded)", "val": "Validation",
             "geoid_test_id (eval sample)": "ID test (eval sample)",
             "geoid_heldout_2026 (eval sample)": "Held-out 2026 (eval sample)",
             "vietnam_geoid (eval sample)": "Vietnam (eval sample)"}
    lines = []
    for _, r in d.iterrows():
        chips, tiles = int(r.chips), int(r.tiles)
        if r.split == "train":
            chips, tiles = "$\\approx$14{,}370$^\\dagger$", "7{,}191"
        elif r.split == "val":
            chips, tiles = "$\\approx$2{,}010$^\\dagger$", "1{,}006"
        else:
            chips, tiles = f"{chips:,}".replace(",", "{,}"), f"{tiles:,}".replace(",", "{,}")
        lines.append(f"{names.get(r.split, r.split)} & {tiles} & {chips} & {int(r.activations)} & "
                     f"{100 * r.px_background:.1f} & {100 * r.px_permanent_water:.1f} & {100 * r.px_flood:.1f} & "
                     f"{100 * r.px_no_label:.1f} & {100 * r.chips_with_flood:.0f} & {100 * r.has_s2_pre:.1f} \\\\")
    body = ("\\begin{tabular}{lrrrrrrrrr}\n\\toprule\n & & & & \\multicolumn{4}{c}{Pixel share (\\%)} & & \\\\\n"
            "\\cmidrule(lr){5-8}\nSplit & Tiles & Chips & Activ. & Bg. & Perm. & Flood & No label & Chips w/ flood (\\%) & S2 avail. (\\%) \\\\\n"
            "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("dataset.tex", body)


def within_model():
    d = pd.read_csv(RES / "event_level" / "within_model.csv")
    names = {"drop_s1_pre - clean": "No pre-event S1", "drop_s2_pre - clean": "No S2", "s2_clouds - clean": "Clouds on S2",
             "only_s1 - clean": "SAR inputs only", "drop_dem - clean": "No DEM", "dem_noise - clean": "DEM noise"}
    lines = []
    for m, mn in MODELS:
        g = d[d.model == m]
        for c, cn in names.items():
            cells = []
            for dom, _ in DOMAINS:
                r = g[(g.domain == dom) & (g.comparison == c)]
                if r.empty:
                    cells.append("--"); continue
                r = r.iloc[0]
                txt = f"{r.diff_pooled:+.3f} [{r.pooled_lo:+.2f}, {r.pooled_hi:+.2f}]"
                p = holm_p("within_model", r.p_pooled_holm, domain=dom, model=m, comparison=c)
                cells.append(f"\\textbf{{{txt}}}" if p < 0.05 else txt)
            if all(x == "--" for x in cells):
                continue
            lines.append(f"{mn} & {cn} & " + " & ".join(cells) + " \\\\")
    body = ("\\begin{tabular}{llccc}\n\\toprule\nModel & Condition $-$ clean & " + " & ".join(n for _, n in DOMAINS) +
            " \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("within_model.tex", body)


ABL = ROOT / "docs" / "results_abl"


def ablation():
    """Ablation contrasts (seed-mean single models, pooled flood IoU): hierarchical (activation -> tile) 95% interval;
    bold if the Holm-adjusted p (over every contrast in docs/results_abl/summary/ablation_pairs.csv) is below 0.05."""
    d = pd.read_csv(ABL / "summary" / "ablation_pairs.csv")
    comps = [("mid_all - mid_ungated", "Gate: gated $-$ ungated mid"),
             ("early_r101 - early_all", "Capacity: R101 $-$ R18 early"),
             ("mid_all - early_r101", "Mid (R18) $-$ early (R101)"),
             ("early_all - early_all_nodrop", "Dropout: early, with $-$ without"),
             ("s1_only - s1_only_nodrop", "Dropout: SAR-only, with $-$ without")]
    shifts = [("clean", "Clean"), ("drop_s1_pre", "No pre-event S1"), ("only_s1", "SAR inputs only"),
              ("s2_clouds", "Clouds on S2")]
    lines = []
    for c, cn in comps:
        lines.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{{cn}}}}} \\\\")
        for s_, sl in shifts:
            cells = []
            for dom, _ in DOMAINS:
                r = d[(d.comparison == c) & (d["shift"] == s_) & (d.domain == dom)]
                if r.empty:
                    cells.append("--"); continue
                r = r.iloc[0]
                txt = f"{r.diff_pooled:+.3f} [{r.pooled_lo:+.2f}, {r.pooled_hi:+.2f}]"
                p = holm_p("ablation", r.p_pooled_holm, domain=dom, shift=s_, comparison=c)
                cells.append(f"\\textbf{{{txt}}}" if p < 0.05 else txt)
            if all(x == "--" for x in cells):
                continue
            lines.append(f"\\quad {sl} & " + " & ".join(cells) + " \\\\")
    body = ("\\begin{tabular}{lccc}\n\\toprule\nContrast and input condition & " + " & ".join(n for _, n in DOMAINS) +
            " \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("ablation.tex", body)


def ablation_iou():
    d = pd.read_csv(ABL / "summary" / "ablation_iou.csv")
    d = d[d["shift"] == "clean"]
    models = [("s1_only", "SAR-only"), ("s1_only_nodrop", "SAR-only, no modality dropout"), ("early_all", "Early fusion"),
              ("early_all_nodrop", "Early fusion, no modality dropout"), ("early_r101", "Early fusion, ResNet-101"),
              ("mid_all", "Gated mid fusion"), ("mid_ungated", "Ungated mid fusion")]
    lines = []
    for m, mn in models:
        cells = []
        for dom, _ in DOMAINS:
            r = d[(d.model == m) & (d.domain == dom)]
            cells.append("--" if r.empty else f"{r.iloc[0].iou_flood_mean:.3f} $\\pm$ {r.iloc[0].iou_flood_sd:.3f}")
        lines.append(f"{mn} & " + " & ".join(cells) + " \\\\")
    body = ("\\begin{tabular}{lccc}\n\\toprule\nModel & " + " & ".join(n for _, n in DOMAINS) + " \\\\\n\\midrule\n" +
            "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("ablation_iou.tex", body)


def cloud_severity():
    d = pd.read_csv(ABL / "summary" / "cloud_severity.csv")
    models = [("early_all", "Early fusion"), ("early_r101", "Early, ResNet-101"), ("early_all_nodrop", "Early, no dropout"),
              ("mid_all", "Gated mid fusion"), ("mid_ungated", "Ungated mid fusion")]
    cols = [("clean", 0.0)] + [("clouds", v) for v in (0.1, 0.2, 0.4, 0.6, 0.8)] + [("masked", 0.4)]
    lines = []
    for dom, dn in DOMAINS:
        lines.append(f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\emph{{{dn}}}}} \\\\")
        for m, mn in models:
            cells = []
            for k, v in cols:
                r = d[(d.domain == dom) & (d.model == m) & (d.kind == k) & (np.isclose(d.severity, v))]
                cells.append("--" if r.empty else f"{r.iloc[0].iou_flood:.3f}")
            lines.append(f"\\quad {mn} & " + " & ".join(cells) + " \\\\")
    head = "Model & Clean & 10\\% & 20\\% & 40\\% & 60\\% & 80\\% & 40\\%, masked"
    body = ("\\begin{tabular}{l" + "c" * len(cols) + "}\n\\toprule\n" + head + " \\\\\n\\midrule\n" + "\n".join(lines) +
            "\n\\bottomrule\n\\end{tabular}\n")
    write("cloud_severity.tex", body)


def conformal_resplit():
    """Coverage of ensemble conformal sets (all pixels, from the probability histograms) under three calibrations."""
    d = pd.read_csv(ABL / "conformal" / "conformal_splits.csv")
    d = d[d.method == "ensemble"]
    dmap = {"geoid_test_id": "geoid_test_id_rest"}
    lines = []
    for m, mn in MODELS:
        lines.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{{mn}}}}} \\\\")
        for cal, cn in (("val", "Validation"), ("id_split", "Half of ID activations"), ("mondrian", "Validation, per class")):
            cells = []
            for key in ("coverage", "coverage_flood", "set_size"):
                for dom, _ in DOMAINS:
                    dd = dmap.get(dom, dom) if cal == "id_split" else dom
                    r = d[(d.model == m) & (d.calibration == cal) & (d.domain == dd)]
                    if r.empty:
                        cells.append("--"); continue
                    r = r.iloc[0]
                    cells.append(f"{r[key]:.3f}" if key != "set_size" else f"{r[key]:.2f}")
            lines.append(f"\\quad {cn} & " + " & ".join(cells) + " \\\\")
    head = ("\\multicolumn{3}{c}{Coverage, all pixels} & \\multicolumn{3}{c}{Coverage, flood pixels} & "
            "\\multicolumn{3}{c}{Mean set size}")
    short = ["ID", "2026", "VN"]
    body = ("\\begin{tabular}{l" + "c" * 9 + "}\n\\toprule\n & " + head +
            " \\\\\n\\cmidrule(lr){2-4} \\cmidrule(lr){5-7} \\cmidrule(lr){8-10}\nCalibration data & " +
            " & ".join(short * 3) + " \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("conformal_resplit.tex", body)


def vn_event_contrasts():
    """Vietnam: difference in pooled flood IoU within each activation (seed-mean single models) and the exact
    two-sided sign-flip p over the five activations (smallest attainable value 0.0625)."""
    d = pd.read_csv(RES / "event_level" / "vn_event_contrasts.csv")
    rows = [("clean", "mid_all - s1_only", "Mid $-$ SAR, clean"), ("clean", "early_all - s1_only", "Early $-$ SAR, clean"),
            ("clean", "mid_all - early_all", "Mid $-$ early, clean"),
            ("drop_s1_pre", "mid_all - s1_only", "Mid $-$ SAR, no pre-event S1"),
            ("drop_s1_pre", "early_all - s1_only", "Early $-$ SAR, no pre-event S1"),
            ("s2_clouds", "mid_all - s1_only", "Mid $-$ SAR, clouds"), ("s2_clouds", "early_all - s1_only", "Early $-$ SAR, clouds"),
            ("s2_clouds", "mid_all - early_all", "Mid $-$ early, clouds"),
            ("s2_clouds", "mid_all - early_r101", "Mid $-$ early R101, clouds"),
            ("clean", "mid_all - mid_ungated", "Gated $-$ ungated mid, clean"),
            ("drop_s1_pre", "early_all - early_all_nodrop", "Early dropout effect, no pre-event S1"),
            ("drop_s2_pre", "early_all - early_all_nodrop", "Early dropout effect, no S2"),
            ("only_s1", "early_all - early_all_nodrop", "Early dropout effect, SAR inputs only"),
            ("drop_s1_pre", "s1_only - s1_only_nodrop", "SAR-only dropout effect, no pre-event S1")]
    acts = ["EMSR399", "EMSR450", "EMSR754", "EMSR844", "EMSR848"]
    lines = []
    for s, c, name in rows:
        r = d[(d["shift"] == s) & (d.comparison == c)].iloc[0]
        cells = [f"{r[f'd_{a}']:+.3f}" for a in acts]
        lines.append(f"{name} & {r.diff_pooled:+.3f} & " + " & ".join(cells) + f" & {int(r.n_positive)}/5 & {r.p_signflip:.3f} \\\\")
    body = ("\\begin{tabular}{lccccccrr}\n\\toprule\n & & \\multicolumn{5}{c}{Within activation} & & \\\\\n"
            "\\cmidrule(lr){3-7}\nContrast & Pooled & " + " & ".join(a.replace("EMSR", "") for a in acts) +
            " & $>0$ & $p_{\\text{sign}}$ \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("vn_event_contrasts.tex", body)


def vn_without():
    """Vietnam flood IoU with all five activations, without EMSR848 and without EMSR754 (pooled / event mean)."""
    d = pd.read_csv(RES / "event_level" / "vn_no848.csv")
    models = [("otsu", "otsu_global", "Otsu-inspired (global)"), ("s1_only", "ensemble", "SAR-only"),
              ("early_all", "ensemble", "Early fusion"), ("mid_all", "ensemble", "Mid fusion")]
    lines = []
    for s, sl in [("clean", "Clean"), ("drop_s1_pre", "No pre-event S1"), ("s2_clouds", "Clouds on S2")]:
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{sl}}}}} \\\\")
        for m, meth, mn in models:
            cells = []
            for w in ("none", "EMSR848", "EMSR754"):
                r = d[(d.without == w) & (d["shift"] == s) & (d.model == m) & (d.method == meth)]
                cells += ["--", "--"] if r.empty else [f"{r.iloc[0].pooled_iou:.3f}", f"{r.iloc[0].macro_iou:.3f}"]
            lines.append(f"\\quad {mn} & " + " & ".join(cells) + " \\\\")
    head = ("\\multicolumn{2}{c}{All five} & \\multicolumn{2}{c}{Without EMSR848} & \\multicolumn{2}{c}{Without EMSR754}")
    body = ("\\begin{tabular}{lcccccc}\n\\toprule\n & " + head + " \\\\\n\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}\n"
            "Model & Pooled & Mean & Pooled & Mean & Pooled & Mean \\\\\n\\midrule\n" + "\n".join(lines) +
            "\n\\bottomrule\n\\end{tabular}\n")
    write("vn_without.tex", body)
    c = d[(d.without == "EMSR848") & d.model.str.contains(" - ")]
    names = {"mid_all - s1_only": "Mid $-$ SAR", "early_all - s1_only": "Early $-$ SAR", "mid_all - early_all": "Mid $-$ early",
             "mid_all - mid_ungated": "Gated $-$ ungated mid", "mid_all - early_r101": "Mid $-$ early R101",
             "early_all - early_all_nodrop": "Early, dropout $-$ no dropout"}
    lines = []
    for comp, cn in names.items():
        cells = []
        for s in ("clean", "drop_s1_pre", "s2_clouds"):
            r = c[(c.model == comp) & (c["shift"] == s)].iloc[0]
            cells.append(f"{r.pooled_iou:+.3f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]")
        lines.append(f"{cn} & " + " & ".join(cells) + " \\\\")
    body = ("\\begin{tabular}{lccc}\n\\toprule\nContrast & Clean & No pre-event S1 & Clouds on S2 \\\\\n\\midrule\n" +
            "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("vn_no848_contrasts.tex", body)


def chip_scores():
    d = pd.read_csv(RES / "event_level" / "chip_scores.csv")
    lines = []
    for dom, dn in DOMAINS:
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{dn}}}}} \\\\")
        for m, mn in MODELS:
            r = d[(d.domain == dom) & (d.model == m)].iloc[0]
            lines.append(f"\\quad {mn} & {100 * r.share_failed:.0f} & {r.auroc_mean_entropy:.2f} & {r.auroc_seed_area_sd:.2f} & "
                         f"{r.auroc_seed_area_cv:.2f} & {1 - r.auroc_pred_flood_share:.2f} \\\\")
    body = ("\\begin{tabular}{lccccc}\n\\toprule\nModel & Failed (\\%) & Mean entropy & Seed SD of area & "
            "Seed CV of area & Low predicted flood \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("chip_scores.tex", body)


if __name__ == "__main__":
    main_iou(); robustness(); robustness((("geoid_heldout_2026", "Held-out 2026"),), "robustness_heldout.tex"); fusion_gain(); vietnam_events(); uncertainty(); conformal_selective(); chip_failure(); dataset(); event_macro(); chip_failure_sens(); flood_errors(); within_model()
    ablation(); ablation_iou(); cloud_severity(); conformal_resplit()
    if PV is not None:
        vn_event_contrasts(); vn_without(); chip_scores()
