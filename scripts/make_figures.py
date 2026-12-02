"""Report figures: dataset samples, segmentation predictions, and a robustness example.

Needs the data tiles (scripts/make_subset.py) and the trained checkpoints in runs/.
Writes PNGs to --out:
  dataset_<domain>.png      S1 VV before/after, S2 true colour (before), DEM, reference label
  predictions_<domain>.png  label vs SAR-only, early fusion, mid fusion (3-seed ensemble), ensemble
                            uncertainty (entropy) and the mid-fusion error map
  shift_vietnam.png         one Vietnam chip under clean / cloudy optical / no DEM, early vs mid fusion
  metrics_*.png             summary charts from docs/eval/kaggle_v2_summary.csv (no GPU or data needed)

    python scripts/make_figures.py --out figures            # everything
    python scripts/make_figures.py --out figures --metrics-only
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Palette (validated reference palette, light mode): categorical slots 1-3 for the three models,
# class colours chosen so flood and permanent water stay apart under colour-vision deficiency.
MODEL_COLOURS = {"s1_only": "#257de0", "early_all": "#f47230", "mid_all": "#00b894"}
MODEL_NAMES = {"s1_only": "SAR only", "early_all": "Early fusion", "mid_all": "Mid fusion"}
DOMAIN_NAMES = {"geoid_test_id": "GEOID test", "geoid_heldout_2026": "Held-out 2026", "vietnam_geoid": "Vietnam"}
CLASS_COLOURS = ["#f4f4f4", "#1757ac", "#f47230"]  # background, permanent water, flood
IGNORE_COLOUR = "#ffffff"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"
SHIFT_NAMES = {"clean": "Clean", "only_s1": "SAR only input", "drop_s2_pre": "No optical",
               "drop_dem": "No DEM", "drop_s1_pre": "No pre-flood SAR", "s2_clouds": "Clouds on optical",
               "s1_speckle": "SAR speckle", "misregister": "Misregistration", "dem_noise": "DEM noise"}


def style(plt):
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
        "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "figure.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
    })


# ---------------------------------------------------------------- metric charts (CSV only)
def metric_charts(csv: Path, out: Path):
    import matplotlib.pyplot as plt
    import pandas as pd

    style(plt)
    df = pd.read_csv(csv)
    models = ["s1_only", "early_all", "mid_all"]
    domains = ["geoid_test_id", "geoid_heldout_2026", "vietnam_geoid"]

    # 1. clean flood IoU per domain, grouped bars
    d = df[(df["shift"] == "clean") & (df.method == "single")]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    w = 0.26
    for i, m in enumerate(models):
        vals = [d[(d.model == m) & (d.domain == dm)].iou_flood.iloc[0] for dm in domains]
        x = np.arange(len(domains)) + (i - 1) * (w + 0.02)
        bars = ax.bar(x, vals, w, color=MODEL_COLOURS[m], label=MODEL_NAMES[m], zorder=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=7.5, color=TEXT)
    ax.set_xticks(np.arange(len(domains)), [DOMAIN_NAMES[x] for x in domains])
    ax.set_ylabel("Flood IoU")
    ax.set_ylim(0, 0.75)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.13))
    fig.savefig(out / "metrics_clean_iou.png")
    plt.close(fig)

    # 2. robustness on Vietnam: one row per shift, dot per model (dot plot keeps it readable)
    shifts = list(SHIFT_NAMES)
    v = df[(df.domain == "vietnam_geoid") & (df.method == "single")]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    y = np.arange(len(shifts))[::-1]
    for m in models:
        vals = [v[(v.model == m) & (v["shift"] == s)].iou_flood.iloc[0] for s in shifts]
        ax.scatter(vals, y, s=36, color=MODEL_COLOURS[m], label=MODEL_NAMES[m], zorder=3,
                   edgecolors="white", linewidths=1.2)
    ax.set_yticks(y, [SHIFT_NAMES[s] for s in shifts])
    ax.set_xlabel("Flood IoU on Vietnam")
    ax.set_xlim(0.15, 0.7)
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.12))
    fig.savefig(out / "metrics_vietnam_robustness.png")
    plt.close(fig)

    # 3. calibration: ECE per method for mid fusion, per domain
    methods = ["single", "temp", "mcd", "ensemble", "ensemble_temp"]
    mnames = {"single": "Single", "temp": "Temp. scaling", "mcd": "MC dropout", "ensemble": "Ensemble",
              "ensemble_temp": "Ensemble + temp."}
    c = df[(df.model == "mid_all") & (df["shift"] == "clean")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, metric, label in ((axes[0], "ece", "ECE (lower is better)"),
                              (axes[1], "auroc_err_entropy", "Error-detection AUROC (higher is better)")):
        for i, dm in enumerate(domains):
            vals = [c[(c.domain == dm) & (c.method == me)][metric].iloc[0] for me in methods]
            x = np.arange(len(methods)) + (i - 1) * 0.27
            ax.bar(x, vals, 0.25, color=["#9dc8f7", "#338ced", "#1757ac"][i], label=DOMAIN_NAMES[dm], zorder=2)
        ax.set_xticks(np.arange(len(methods)), [mnames[m] for m in methods], rotation=25, ha="right")
        ax.set_title(label, loc="left", fontsize=9)
        ax.grid(axis="x", visible=False)
        if metric == "auroc_err_entropy":
            ax.set_ylim(0.85, 0.96)
    axes[0].legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "metrics_calibration_mid.png")
    plt.close(fig)
    print("wrote metric charts")


def training_curves(curves: Path, out: Path):
    """curves: text file, one line per run: name loss,iou loss,iou ... (parsed from the Kaggle log)."""
    import matplotlib.pyplot as plt

    style(plt)
    runs = {}
    if curves.is_dir():   # runs_full/<model>_seed<k>/metrics.csv written by floodseg.train
        import pandas as pd
        for f in sorted(curves.glob("*_seed*/metrics.csv")):
            d = pd.read_csv(f).drop_duplicates("epoch", keep="last").sort_values("epoch")
            runs[f.parent.name] = d[["loss", "iou_flood"]].to_numpy(float)
    else:
        for line in curves.read_text().splitlines():
            if line.strip():
                name, *pairs = line.split()
                name = name if "_seed" in name else name + "_seed0"
                runs[name] = np.array([[float(v) for v in p.split(",")] for p in pairs])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for name, a in runs.items():
        key, seed = name.rsplit("_seed", 1)
        if key not in MODEL_NAMES:
            continue
        ls = {"0": "-", "1": (0, (4, 2)), "2": (0, (1, 1.5))}.get(seed, "-")
        lbl = MODEL_NAMES[key] + f" (seed {seed})"
        ep = np.arange(1, len(a) + 1)
        axes[0].plot(ep, a[:, 0], color=MODEL_COLOURS[key], lw=1.6, ls=ls, label=lbl)
        axes[1].plot(ep, a[:, 1], color=MODEL_COLOURS[key], lw=1.6, ls=ls)
    axes[0].set_title("Training loss", loc="left", fontsize=9)
    axes[1].set_title("Validation flood IoU", loc="left", fontsize=9)
    for ax in axes:
        ax.set_xlabel("Epoch")
    axes[0].set_ylim(0, 0.9)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png")
    plt.close(fig)
    print("wrote training_curves.png")


# ---------------------------------------------------------------- image panels (data + models)
def to_rgb(s2_norm):
    from floodseg.data.common import S2_MEAN, S2_STD

    refl = s2_norm * S2_STD + S2_MEAN  # bands B02..B12; true colour = B04, B03, B02
    rgb = np.stack([refl[2], refl[1], refl[0]], -1)
    lo, hi = np.percentile(rgb, 2), np.percentile(rgb, 98)
    return np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1)


def to_vv(s1_norm):
    from floodseg.data.common import S1_MEAN, S1_STD

    db = s1_norm[0] * S1_STD[0, 0, 0] + S1_MEAN[0, 0, 0]
    return np.clip((db + 25) / 25, 0, 1)  # -25 dB (water, dark) .. 0 dB (bright)


def to_dem(dem_feat):
    from floodseg.data.common import DEM_MEAN, DEM_STD

    return dem_feat[0] * DEM_STD + DEM_MEAN


def colour_mask(mask):
    from matplotlib.colors import to_rgb as c

    lut = np.array([c(x) for x in CLASS_COLOURS])
    img = np.ones(mask.shape + (3,))
    ok = mask != 255
    img[ok] = lut[np.clip(mask[ok], 0, 2)]
    img[~ok] = c(IGNORE_COLOUR)
    return img


def pick_chips(ds, n, seed=0):
    """Chips with all four inputs, 10-60% labelled flood, at most one per CEMS activation first."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ds))
    picked, events = [], set()
    for pass_ in (0, 1):
        for i in order:
            if len(picked) >= n:
                return picked
            s = ds.load(int(i))
            m = s["mask"]
            valid = (m != 255).mean()
            flood = (m == 2).sum() / max((m != 255).sum(), 1)
            ev = str(s["meta"]["event"]).split("-")[0]   # one chip per CEMS activation first
            if s["avail"].min() < 1 or valid < 0.8 or not 0.10 <= flood <= 0.6:
                continue
            if pass_ == 0 and ev in events:
                continue
            if int(i) in [p[0] for p in picked]:
                continue
            picked.append((int(i), s))
            events.add(ev)
            if len(picked) >= 4 * n and pass_ == 0:
                break
    return picked


def predict(models, sample, device, shift="clean"):
    import torch

    from floodseg.data.common import collate, finish
    from floodseg.shifts import apply_shift
    from floodseg.train import to_device
    from floodseg.uncertainty import predict_samples

    b = to_device(collate([finish(dict(sample), False, None)]), device)
    b = apply_shift(b, shift)
    with torch.no_grad():
        p = predict_samples(models, b).mean(0)[0].cpu().numpy()  # (C, H, W)
    ent = -(p * np.log(p + 1e-8)).sum(0)
    H, W = sample["mask"].shape
    return p.argmax(0)[:H, :W], ent[:H, :W]


def otsu_predict(otsu, sample, device):
    from floodseg.data.common import collate, finish
    from floodseg.train import to_device

    b = to_device(collate([finish(dict(sample), False, None)]), device)
    p = otsu.predict(b, per_chip=False)[0].cpu().numpy()
    H, W = sample["mask"].shape
    return p.argmax(0)[:H, :W], np.zeros((H, W))


def panels(args, out: Path):
    import matplotlib.pyplot as plt
    import torch
    from matplotlib.patches import Patch

    from floodseg.data.registry import build_dataset
    from floodseg.evaluate import load_models
    from floodseg.train import load_config

    style(plt)
    plt.rcParams["axes.grid"] = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config(args.config, args.set)
    R = Path(args.runs)
    from floodseg.baselines import OtsuBaseline
    otsu = OtsuBaseline()
    otsu.global_t = args.otsu_threshold
    cal = Path(args.otsu_calibration)
    if cal.exists():
        import json
        otsu.global_t = json.loads(cal.read_text()).get("otsu_global_db") or otsu.global_t
    print("Otsu threshold (dB):", otsu.global_t)
    M = {"s1_only": load_models([R / "s1_only_seed0/best.pt"], device)[0],
         "early_all": load_models([R / "early_all_seed0/best.pt"], device)[0],
         "mid_all": load_models([R / f"mid_all_seed{s}/best.pt" for s in (0, 1, 2)], device)[0]}
    legend = [Patch(color=CLASS_COLOURS[1], label="Permanent water"), Patch(color=CLASS_COLOURS[2], label="Flood"),
              Patch(facecolor=CLASS_COLOURS[0], edgecolor=GRID, label="Background"),
              Patch(facecolor=IGNORE_COLOUR, edgecolor=GRID, label="No label")]
    entries = {e.get("domain"): e for e in cfg["data"]["eval"]}
    for dom in args.domains:
        ds = build_dataset(entries[dom], False)
        if len(ds) == 0:
            print("skip", dom, "(no chips)")
            continue
        chips = pick_chips(ds, args.n)
        print(dom, "chips:", [s["meta"]["chip"] for _, s in chips])
        name = DOMAIN_NAMES.get(dom, dom)

        # dataset samples
        cols = ["Sentinel-1 VV, before", "Sentinel-1 VV, after", "Sentinel-2, before (RGB)", "Elevation (m)", "Reference label"]
        fig, axes = plt.subplots(len(chips), len(cols), figsize=(2.0 * len(cols), 2.0 * len(chips)))
        for r, (_, s) in enumerate(chips):
            row = axes[r]
            row[0].imshow(to_vv(s["s1_pre"]), cmap="gray", vmin=0, vmax=1)
            row[1].imshow(to_vv(s["s1_post"]), cmap="gray", vmin=0, vmax=1)
            row[2].imshow(to_rgb(s["s2_pre"]))
            im = row[3].imshow(to_dem(s["dem"]), cmap="Blues_r")
            cb = fig.colorbar(im, ax=row[3], fraction=0.046, pad=0.02)
            cb.ax.tick_params(labelsize=6)
            row[4].imshow(colour_mask(s["mask"]), interpolation="nearest")
            row[0].set_ylabel(s["meta"]["event"], fontsize=8, color=TEXT2)
            for a in row:
                a.set_xticks([]), a.set_yticks([])
        for a, t in zip(axes[0], cols):
            a.set_title(t, fontsize=8)
        fig.legend(handles=legend, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01), fontsize=8)
        fig.suptitle(f"{name}: input modalities and reference labels (256 x 256 px, 10 m)", fontsize=10, y=1.0)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(out / f"dataset_{dom}.png")
        plt.close(fig)

        # predictions
        cols = ["Sentinel-2 (RGB)", "Sentinel-1 VV, after", "Reference", "Otsu (SAR)", "SAR only", "Early fusion",
                "Mid fusion (ensemble)", "Uncertainty (entropy)", "Mid fusion errors"]
        fig, axes = plt.subplots(len(chips), len(cols), figsize=(1.75 * len(cols), 1.85 * len(chips)))
        for r, (_, s) in enumerate(chips):
            row = axes[r]
            preds = {k: predict(m, s, device) for k, m in M.items()}
            preds = {"otsu": otsu_predict(otsu, s, device), **preds}
            row[0].imshow(to_rgb(s["s2_pre"]))
            row[1].imshow(to_vv(s["s1_post"]), cmap="gray", vmin=0, vmax=1)
            row[2].imshow(colour_mask(s["mask"]), interpolation="nearest")
            for j, k in enumerate(["otsu", "s1_only", "early_all", "mid_all"]):
                p = preds[k][0].copy()
                p[s["mask"] == 255] = 255
                row[3 + j].imshow(colour_mask(p), interpolation="nearest")
                y, pr = s["mask"], preds[k][0]
                ok = y != 255
                inter = ((y == 2) & (pr == 2) & ok).sum()
                union = (((y == 2) | (pr == 2)) & ok).sum()
                row[3 + j].text(4, 14, f"IoU {inter / max(union, 1):.2f}", fontsize=6.5, color=TEXT,
                                bbox=dict(facecolor="white", alpha=0.8, lw=0, pad=1.5))
            row[7].imshow(preds["mid_all"][1], cmap="magma", vmin=0, vmax=np.log(3))
            y, pr = s["mask"], preds["mid_all"][0]
            err = np.full(y.shape + (3,), 0.96)
            err[(y == 2) & (pr == 2)] = (0.0, 0.72, 0.58)      # hit: aqua
            err[(y == 2) & (pr != 2) & (y != 255)] = (0.93, 0.27, 0.28)  # missed flood: red
            err[(y != 2) & (pr == 2) & (y != 255)] = (0.95, 0.65, 0.0)   # false alarm: yellow
            row[8].imshow(err, interpolation="nearest")
            row[0].set_ylabel(s["meta"]["event"], fontsize=8, color=TEXT2)
            for a in row:
                a.set_xticks([]), a.set_yticks([])
        for a, t in zip(axes[0], cols):
            a.set_title(t, fontsize=7.5)
        err_legend = [Patch(color=(0.0, 0.72, 0.58), label="Flood hit"),
                      Patch(color=(0.93, 0.27, 0.28), label="Missed flood"),
                      Patch(color=(0.95, 0.65, 0.0), label="False alarm")]
        fig.legend(handles=legend + err_legend, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.01), fontsize=7)
        fig.suptitle(f"{name}: predictions (uncertainty: dark = confident, bright = uncertain)", fontsize=10, y=1.0)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(out / f"predictions_{dom}.png")
        plt.close(fig)

        # robustness example on Vietnam
        if dom == "vietnam_geoid":
            _, s = chips[0]
            shifts = ["clean", "s2_clouds", "drop_dem", "only_s1"]
            fig, axes = plt.subplots(2, len(shifts) + 1, figsize=(2.0 * (len(shifts) + 1), 4.2))
            for r, k in enumerate(["early_all", "mid_all"]):
                axes[r, 0].imshow(colour_mask(s["mask"]), interpolation="nearest")
                axes[r, 0].set_ylabel(MODEL_NAMES[k], fontsize=9)
                for j, sh in enumerate(shifts):
                    p = predict(M[k], s, device, sh)[0].copy()
                    p[s["mask"] == 255] = 255
                    axes[r, j + 1].imshow(colour_mask(p), interpolation="nearest")
                    if r == 0:
                        axes[r, j + 1].set_title(SHIFT_NAMES[sh], fontsize=8)
            axes[0, 0].set_title("Reference", fontsize=8)
            for a in axes.flat:
                a.set_xticks([]), a.set_yticks([])
            fig.legend(handles=legend[:2], loc="lower center", ncol=2, fontsize=8)
            fig.suptitle(f"Vietnam ({s['meta']['event']}): degraded inputs, early vs mid fusion", fontsize=10)
            fig.tight_layout(rect=(0, 0.04, 1, 1))
            fig.savefig(out / "shift_vietnam.png")
            plt.close(fig)
    print("wrote image panels to", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/geoid_fusion.yaml")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--csv", default="docs/eval/kaggle_v2_summary.csv")
    ap.add_argument("--curves", default="docs/eval/training_curves_v1.txt")
    ap.add_argument("--domains", nargs="*", default=["vietnam_geoid", "geoid_test_id"])
    ap.add_argument("--n", type=int, default=4, help="chips per figure")
    ap.add_argument("--metrics-only", action="store_true")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, as in floodseg.train")
    ap.add_argument("--otsu-threshold", type=float, default=-15.0, help="VV dB, used if no calibration file")
    ap.add_argument("--otsu-calibration", default="results_full/otsu/calibration.json")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if Path(a.csv).exists():
        metric_charts(Path(a.csv), out)
    if Path(a.curves).exists():   # a text file (first Kaggle runs) or a runs directory with metrics.csv
        training_curves(Path(a.curves), out)
    if not a.metrics_only:
        panels(a, out)


if __name__ == "__main__":
    main()
