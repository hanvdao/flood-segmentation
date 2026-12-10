"""Figure 1 of the paper: Vietnamese flood IoU of the ensembles and the baseline under each input condition.

    python paper/scripts/make_teaser.py      # from the repository root; reads docs/results_full/summary/main_iou.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"   # same as scripts/summarize_results.py
TEXT, MUTED, GRID = "#191919", "#666666", "#e7e7e7"

d = pd.read_csv(ROOT / "docs" / "results_full" / "summary" / "main_iou.csv")
d = d[(d.domain == "vietnam_geoid") & (d.metric == "iou_flood")]
shifts = [("clean", "Clean"), ("drop_s1_pre", "No pre-event\nS1"), ("drop_s2_pre", "No S2"), ("s2_clouds", "Clouds on S2\n(40%)"),
          ("only_s1", "SAR inputs\nonly"), ("drop_dem", "No DEM")]
models = [("otsu", "otsu_global", "Otsu-inspired baseline", GREY), ("s1_only", "ensemble", "SAR-only", BLUE),
          ("early_all", "ensemble", "Early fusion", ORANGE), ("mid_all", "ensemble", "Mid fusion", AQUA)]
fig, ax = plt.subplots(figsize=(7.2, 2.9))
w = 0.19
for k, (m, meth, name, col) in enumerate(models):
    sub = d[(d.model == m) & (d.method == meth)].set_index("shift").reindex([s for s, _ in shifts])
    x = np.arange(len(shifts)) + (k - 1.5) * (w + 0.012)
    ax.bar(x, sub.estimate, w, color=col, label=name, linewidth=0)
    ax.errorbar(x, sub.estimate, yerr=[sub.estimate - sub.ci_lo, sub.ci_hi - sub.estimate], fmt="none",
                ecolor=TEXT, elinewidth=0.7, capsize=1.5)
ax.set_xticks(np.arange(len(shifts)), [s for _, s in shifts], fontsize=8, color=TEXT)
ax.set_ylabel("Flood IoU, Vietnam", fontsize=9, color=MUTED)
ax.set_ylim(0, 0.75)
ax.tick_params(axis="y", labelsize=8, colors=MUTED)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(GRID)
ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
fig.tight_layout()
out = ROOT / "paper" / "figures" / "teaser_vietnam.png"
fig.savefig(out, dpi=250)
print("wrote", out)
