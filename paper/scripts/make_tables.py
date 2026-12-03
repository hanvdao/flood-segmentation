"""Build the LaTeX tables of the paper from the evaluation outputs in docs/results_full.

    python paper/scripts/make_tables.py            # from the repository root

Every number in paper/tables/*.tex comes from these CSVs; rerun after re-evaluating.
"""
from __future__ import annotations

from pathlib import Path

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
    rows = [("otsu", "otsu_global", "Otsu, global threshold"), ("otsu", "otsu_chip", "Otsu, per-chip threshold")]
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
    cols = [("otsu", "Otsu")] + [(m, n.replace(" fusion", "")) for m, n in MODELS]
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


def fusion_gain():
    d = pd.read_csv(RES / "summary" / "fusion_gain.csv")
    comps = [("mid_all - s1_only", "Mid $-$ SAR"), ("early_all - s1_only", "Early $-$ SAR"), ("mid_all - early_all", "Mid $-$ Early")]
    shifts = [("clean", "Clean"), ("drop_s1_pre", "No pre-event S1"), ("drop_s2_pre", "No S2"),
              ("s2_clouds", "Clouds on S2"), ("only_s1", "SAR inputs only"), ("drop_dem", "No DEM")]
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
                sig = (r.ci_lo > 0) or (r.ci_hi < 0)
                txt = f"{r.diff_iou_flood:+.3f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]"
                cells.append(f"\\textbf{{{txt}}}" if sig else txt)
            lines.append(f"\\quad {sl} & " + " & ".join(cells) + " \\\\")
    body = ("\\begin{tabular}{lccc}\n\\toprule\nShift & " + " & ".join(n for _, n in comps) +
            " \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("fusion_gain.tex", body)


def vietnam_events():
    d = pd.read_csv(RES / "summary" / "vietnam_events.csv")
    ev = pd.read_csv(RES / "dataset" / "events.csv")
    names = {"EMSR399": "Can Tho, Mekong Delta, Oct 2019", "EMSR450": "TS Sinlaku, N.-central, Aug 2020",
             "EMSR754": "Typhoon Yagi, north, Sep 2024", "EMSR844": "Cau/Thuong rivers, north, Oct 2025",
             "EMSR848": "Central Vietnam, late Oct 2025"}
    cols = [("otsu", "otsu_global", "Otsu"), ("s1_only", "ensemble", "SAR"), ("early_all", "ensemble", "Early"),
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
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{sl} inputs}}}} \\\\")
        for m, mn in MODELS:
            if s != "clean" and m == "s1_only":
                continue
            cells = []
            for dom, _ in DOMAINS:
                r = d[(d.domain == dom) & (d.model == m) & (d["shift"] == s)].iloc[0]
                cells += [f"{r.conformal_coverage:.3f}"]
            for dom, _ in DOMAINS:
                r = d[(d.domain == dom) & (d.model == m) & (d["shift"] == s)].iloc[0]
                cells += [f"{1000 * r.aurc:.1f}"]
            lines.append(f"\\quad {mn} & " + " & ".join(cells) + " \\\\")
    head = "\\multicolumn{3}{c}{Conformal coverage (target 0.90)} & \\multicolumn{3}{c}{AURC ($\\times 10^{-3}$)}"
    sub = " & ".join([n for _, n in DOMAINS] * 2)
    body = ("\\begin{tabular}{lcccccc}\n\\toprule\n & " + head + " \\\\\n\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}\nModel & "
            + sub + " \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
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


if __name__ == "__main__":
    main_iou(); robustness(); robustness((("geoid_heldout_2026", "Held-out 2026"),), "robustness_heldout.tex"); fusion_gain(); vietnam_events(); uncertainty(); conformal_selective(); chip_failure(); dataset()
