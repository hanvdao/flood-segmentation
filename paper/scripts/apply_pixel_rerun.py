"""Replace the pixel-sampled reliability metrics in docs/results_full/<model>/results.csv with the
re-run in docs/results_pix (Kaggle floodseg-ablations V6, MODE pix_eval, pixel sample spread over all
1,000 chips). Only rows present in results_pix (clean and s2_clouds) change, and only pixel-level
columns: IoU columns keep the original evaluation. The original file is kept as results_v7.csv.

    python paper/scripts/apply_pixel_rerun.py && python scripts/summarize_results.py \
        --results docs/results_full --out docs/results_full/summary
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KEY = ["domain", "shift", "method", "seed"]
PIX = ["ece", "nll", "brier", "auroc_err_entropy", "auroc_err_mi", "auroc_err_maxprob", "aurc", "risk_at_90cov",
       "risk_cov50", "iou_flood_cov50", "risk_cov70", "iou_flood_cov70", "risk_cov80", "iou_flood_cov80",
       "risk_cov90", "iou_flood_cov90", "risk_cov95", "iou_flood_cov95", "rc_curve", "conformal_coverage",
       "conformal_set_size"]

for m in ["mid_all", "early_all", "s1_only"]:
    d = ROOT / "docs" / "results_full" / m
    orig = d / "results_v7.csv"
    if not orig.exists():
        (d / "results.csv").rename(orig)
    old = pd.read_csv(orig)
    new = pd.read_csv(ROOT / "docs" / "results_pix" / m / "results.csv").set_index(KEY)
    out = old.set_index(KEY)
    idx = out.index.intersection(new.index)
    cols = [c for c in PIX if c in out.columns and c in new.columns]
    out.loc[idx, cols] = new.loc[idx, cols]
    out.reset_index()[old.columns].to_csv(d / "results.csv", index=False)
    print(f"{m}: replaced {len(idx)} rows x {len(cols)} columns")
