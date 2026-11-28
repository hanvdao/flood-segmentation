"""Per-band S2 reflectance mean/std over training chips, printed as the YAML block to paste
into a config under data.s2_stats (GEOID-Flood is L2A, Sen1Floods11 is L1C: compute on the
dataset you train on).

    python scripts/compute_stats.py --config configs/geoid_mid_fusion.yaml --n 300
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from floodseg.data import common  # noqa: E402
from floodseg.data.registry import build_many  # noqa: E402
from floodseg.train import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    cfg = load_config(a.config)
    # undo the default normalisation to get raw reflectance back
    ds = build_many(cfg["data"]["train"], train=False)
    rng = np.random.default_rng(0)
    vals = []
    for i in rng.choice(len(ds), min(a.n, len(ds)), replace=False):
        d = ds.datasets[0] if hasattr(ds, "datasets") else ds
        s = d.load(int(i)) if not hasattr(ds, "datasets") else ds.datasets[0].load(int(i) % len(ds.datasets[0]))
        if s["avail"][2] < 0.5:
            continue
        x = s["s2_pre"] * common.S2_STD + common.S2_MEAN
        ok = (s["s2_pre"] != 0).any(0)
        vals.append(x[:, ok][:, ::50])
    v = np.concatenate(vals, 1)
    print("  s2_stats:")
    print("    mean: [" + ", ".join(f"{m:.4f}" for m in v.mean(1)) + "]")
    print("    std:  [" + ", ".join(f"{s:.4f}" for s in v.std(1)) + "]")


if __name__ == "__main__":
    main()
