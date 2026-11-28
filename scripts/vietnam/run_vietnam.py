"""Vietnam experiment: Sentinel-1 flood probabilities -> OSM road graph -> routing comparison.

    python scripts/vietnam/run_vietnam.py --aoi hanoi_yagi \
        --s1 data/raw/vietnam/s1/hanoi_yagi_post_2024XXXX.tif \
        --roads data/raw/vietnam/osm/hanoi_yagi.geojson \
        --reference data/raw/vietnam/reference/yagi_hanoi_flood_extent.shp \
        --ckpt runs/s1_unet_seed0/best.pt --mc 20 --out results/vietnam/hanoi_yagi

Without --ckpt, the Otsu baseline gives a deterministic water map (p in {0,1}) and only the
certainty-equivalent planners are meaningful. Without --reference, routes cannot be scored, so
the script stops after writing the probability raster and road graph statistics.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from floodroute.graph import attach_probabilities, attach_truth_from_mask, graph_from_geojson, largest_component  # noqa: E402
from floodroute.predict import load_models  # noqa: E402
from floodroute.route_experiment import DEFAULT_PARAMS, run_pairs, summarise  # noqa: E402
from floodroute.routing import PLANNERS  # noqa: E402
from floodroute.vietnam import otsu_water, predict_scene, reference_mask  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aoi", required=True)
    ap.add_argument("--s1", required=True)
    ap.add_argument("--roads", required=True)
    ap.add_argument("--reference")
    ap.add_argument("--ckpt", nargs="*")
    ap.add_argument("--mc", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--pairs", type=int, default=300)
    ap.add_argument("--road-halfwidth-px", type=int, default=1, help="corridor sampled around each 10 m road")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with rasterio.open(a.s1) as src:
        db, transform, profile = src.read().astype(np.float32), src.transform, src.profile
    if a.ckpt:
        models, cfg = load_models(a.ckpt, device)
        ps = predict_scene(models, cfg, db, mc=a.mc, temperature=a.temperature, device=device)
        method = "unet_mcd" if len(models) == 1 else "unet_ensemble"
    else:
        water, thr = otsu_water(db[0])
        ps = water[None].astype(np.float32)
        method = f"otsu_vv_{thr:.2f}dB"
    profile.update(count=2, dtype="float32")
    with rasterio.open(out / "p_water.tif", "w", **profile) as dst:
        dst.write(np.stack([ps.mean(0), ps.std(0)]).astype(np.float32))

    G = largest_component(graph_from_geojson(a.roads))
    attach_probabilities(G, ps, transform, agg="q90", halfwidth_px=a.road_halfwidth_px)
    G.remove_edges_from([(u, v) for u, v, e in G.edges(data=True) if np.isnan(e["p_flood"])])
    stats = {"method": method, "nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
             "mean_p_flood": float(np.mean([e["p_flood"] for *_, e in G.edges(data=True)]))}
    if not a.reference:
        (out / "stats.json").write_text(json.dumps(stats, indent=2))
        print(stats, "\nno --reference given: wrote p_water.tif and stats.json only")
        return
    ref = reference_mask(a.reference, transform, db.shape[1:])
    attach_truth_from_mask(G, ref, transform)
    stats["flooded_edges_true"] = int(sum(e.get("flooded_true", False) for *_, e in G.edges(data=True)))
    rows = run_pairs(G, a.aoi, a.pairs, list(PLANNERS), DEFAULT_PARAMS, np.random.default_rng(0))
    df = pd.DataFrame(rows); df["method"] = method
    df.to_csv(out / "rows.csv", index=False)
    summarise(df).to_csv(out / "summary.csv", index=False)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(summarise(df).to_string(index=False))


if __name__ == "__main__":
    main()
