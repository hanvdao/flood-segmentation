"""Dataset statistics for the report (Data section): counts, class balance and modality availability.

    python scripts/dataset_stats.py --config configs/geoid_full.yaml --out results_full/dataset

For the training and validation chips (data.train / data.val) and for every evaluation domain
(data.eval, the same fixed sample as floodseg.evaluate with --max-chips/--grid), writes:
    dataset_summary.csv   per split/domain: tiles, chips, CEMS activations, AOIs, pixel share of
                          background / permanent water / flood / no label, share of chips with each
                          modality present (S2 is absent when cloud cover > 50%), chips with any flood
    events.csv            per split/domain and CEMS activation: tiles and chips
    countries.csv         tiles per country and split, from tile_catalog.parquet (if present)
Pixel statistics use at most --pixel-chips chips per split (random, fixed seed); counts use all chips.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from floodseg.data.common import MODALITIES  # noqa: E402
from floodseg.data.registry import build_dataset  # noqa: E402
from floodseg.evaluate import sample_key, subsample  # noqa: E402
from floodseg.train import load_config  # noqa: E402


def describe(name, ds, pixel_chips, seed=0):
    keys = [sample_key(ds, i) for i in range(len(ds))]
    acts = Counter(k[0] for k in keys)
    tiles = {k[1] for k in keys}
    aoi = {k[1].rsplit("-", 1)[0] for k in keys}
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), min(pixel_chips, len(ds)), replace=False)
    cls = np.zeros(4)
    avail = np.zeros(len(MODALITIES))
    any_flood = 0
    for i in idx:
        s = ds.load(int(i))
        m = s["mask"]
        cls += [(m == 0).sum(), (m == 1).sum(), (m == 2).sum(), (m == 255).sum()]
        avail += s["avail"]
        any_flood += bool((m == 2).any())
    cls = cls / max(1, cls.sum())
    row = {"split": name, "chips": len(ds), "tiles": len(tiles), "aois": len(aoi), "activations": len(acts),
           "pixel_chips": len(idx), "px_background": cls[0], "px_permanent_water": cls[1], "px_flood": cls[2],
           "px_no_label": cls[3], "chips_with_flood": any_flood / max(1, len(idx))}
    labelled = cls[:3].sum()
    row["flood_share_of_labelled"] = cls[2] / labelled if labelled else np.nan
    for j, m in enumerate(MODALITIES):
        row[f"has_{m}"] = avail[j] / max(1, len(idx))
    ev = [{"split": name, "activation": a, "chips": c,
           "tiles": len({k[1] for k in keys if k[0] == a})} for a, c in sorted(acts.items())]
    return row, ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/geoid_full.yaml")
    ap.add_argument("--out", default="results_full/dataset")
    ap.add_argument("--max-chips", type=int, default=1000, help="eval sample, as in floodseg.evaluate")
    ap.add_argument("--grid", type=int, default=256)
    ap.add_argument("--pixel-chips", type=int, default=2000)
    ap.add_argument("--catalog", default="data/geoid-flood/tile_catalog.parquet")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    if cfg["data"].get("s2_stats"):
        from floodseg.data.common import set_s2_stats
        set_s2_stats(**cfg["data"]["s2_stats"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, events = [], []
    for name, entry, is_eval in ([("train", e, False) for e in cfg["data"]["train"]]
                                 + [("val", e, False) for e in cfg["data"]["val"]]
                                 + [(e.get("domain", e["name"]), e, True) for e in cfg["data"]["eval"]]):
        try:
            ds = build_dataset(entry, False)
        except (FileNotFoundError, OSError) as err:
            print("skip", name, err)
            continue
        if len(ds) == 0:
            print("skip", name, "(empty)")
            continue
        if is_eval:
            ds = subsample(ds, a.max_chips, grid=a.grid)
            name = f"{name} (eval sample)"
        r, ev = describe(name, ds, a.pixel_chips)
        rows.append(r)
        events += ev
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    pd.DataFrame(rows).to_csv(out / "dataset_summary.csv", index=False, float_format="%.4f")
    pd.DataFrame(events).to_csv(out / "events.csv", index=False)
    if Path(a.catalog).exists():
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from make_subset import countries, tile_names

        cat = pd.read_parquet(a.catalog)
        cat["tile"], cat["country"] = tile_names(cat), countries(cat)
        c = cat.assign(country=cat["country"].str.split(",")).explode("country")
        tab = c.groupby(["country", "split"]).size().unstack(fill_value=0)
        tab["total"] = tab.sum(1)
        tab.sort_values("total", ascending=False).to_csv(out / "countries.csv")
        print(f"{len(tab)} countries; catalog tiles {len(cat)}")
    print("wrote", out)


if __name__ == "__main__":
    main()
