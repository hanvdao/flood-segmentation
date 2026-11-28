"""Routing experiment: certainty-equivalent vs uncertainty-aware planners on road graphs with
ground-truth flood tags.

    python -m floodroute.route_experiment --pred preds/mcd --out results/routes_mcd --pairs 300

Steps
 1. Group predicted tiles by AOI, stitch their annotation road graphs, attach per-edge
    P(flooded) samples from each tile, drop edges no tile covers.
 2. Fit the conformal threshold on edges of a calibration subset of tiles (--calib-frac).
 3. On the remaining graph, sample origin-destination pairs that the oracle can connect.
 4. Run every planner: static evaluation (is the planned route truly dry? how long?) and
    execution with replanning (distance actually driven when flooded roads are discovered).
Writes rows.csv (one row per pair x planner) and summary.csv.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from affine import Affine
from tqdm import tqdm

from .graph import attach_probabilities, graph_from_geojson
from .routing import PLANNERS, evaluate_route, path_length, plan_oracle, simulate_with_replanning
from .uncertainty import conformal_threshold

DEFAULT_PARAMS = {
    "deterministic": {"tau": 0.5},
    "expected_cost": {"detour_m": 2000.0},
    "chance_constrained": {"alpha": 0.1},
    "cvar": {"beta": 0.9, "detour_m": 2000.0, "n_scenarios": 300},
    "conformal": {},
}


def build_graph(pred_files: list[Path], agg: str = "q90") -> nx.Graph:
    G = nx.Graph()
    loaded = []
    for f in pred_files:
        d = np.load(f, allow_pickle=True)
        ann = Path(str(d["annotation"]))
        if ann.exists():
            G = nx.compose(G, graph_from_geojson(ann))
            loaded.append(d)
    for d in loaded:
        attach_probabilities(G, d["p_flood"].astype(np.float32), Affine(*d["transform"]), agg=agg)
    drop = [(u, v) for u, v, e in G.edges(data=True) if np.isnan(e.get("p_flood", np.nan)) or "flooded_true" not in e]
    G.remove_edges_from(drop)
    G.remove_nodes_from([n for n in list(G) if G.degree(n) == 0])
    return G


def sample_pairs(G, n, rng, min_len_m=200.0, min_nodes=10, flooded_share=0.5, max_tries_factor=200):
    """Sample OD pairs the oracle can connect. About `flooded_share` of them are pairs whose
    naive shortest route crosses a truly flooded edge (the informative cases); the rest are
    'easy' pairs, kept to check that uncertainty-aware planners do not add needless detours."""
    comps = [list(c) for c in nx.connected_components(G) if len(c) >= min_nodes]
    if not comps:
        return []
    w = np.array([len(c) for c in comps], float); w /= w.sum()
    want = {True: int(round(n * flooded_share)), False: n - int(round(n * flooded_share))}
    got = {True: 0, False: 0}
    pairs, seen = [], set()
    for _ in range(n * max_tries_factor):
        if sum(got.values()) >= n:
            break
        c = comps[rng.choice(len(comps), p=w)]
        s, t = (c[i] for i in rng.choice(len(c), 2, replace=False))
        if (s, t) in seen:
            continue
        seen.add((s, t))
        op = plan_oracle(G, s, t)
        if op is None or path_length(G, op) < min_len_m:
            continue
        sp = PLANNERS["shortest"](G, s, t)
        crosses = any(G[u][v]["flooded_true"] for u, v in zip(sp[:-1], sp[1:]))
        if got[crosses] >= want[crosses]:
            continue
        got[crosses] += 1
        pairs.append((s, t, crosses))
    return pairs


def run_pairs(G, aoi: str, n_pairs: int, planners: list[str], params: dict, rng) -> list[dict]:
    """Sample OD pairs on G (edges need length_m, p_flood, p_samples, flooded_true) and run planners."""
    pairs = sample_pairs(G, n_pairs, rng)
    print(f"{aoi}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges, "
          f"{sum(e['flooded_true'] for *_, e in G.edges(data=True))} flooded edges, {len(pairs)} pairs")
    rows = []
    for i, (s, t, crosses) in enumerate(tqdm(pairs, desc=aoi)):
        oracle_len = path_length(G, plan_oracle(G, s, t))
        for name in planners:
            fn, pp = PLANNERS[name], params.get(name, {})
            res = evaluate_route(G, fn(G, s, t, **pp), oracle_len)
            ex = simulate_with_replanning(G, s, t, fn, **pp)
            rows.append({"aoi": aoi, "pair": i, "planner": name,
                         "stratum": "shortest_flooded" if crosses else "shortest_dry", **res,
                         "exec_reached": ex["reached"], "exec_replans": ex["replans"],
                         "exec_ratio": ex["travelled_m"] / oracle_len if ex["reached"] else np.nan})
    return rows


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["planner", "stratum"])
    return g.agg(n=("found", "size"), found=("found", "mean"), safe=("truly_dry", "mean"),
                 length_ratio=("length_ratio", "median"), pred_dry_prob=("pred_dry_prob", "mean"),
                 reached=("exec_reached", "mean"), exec_ratio=("exec_ratio", "median"),
                 replans=("exec_replans", "mean")).reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", type=int, default=300)
    ap.add_argument("--calib-frac", type=float, default=0.3)
    ap.add_argument("--conformal-alpha", type=float, default=0.1)
    ap.add_argument("--agg", default="q90", choices=["mean", "max", "q90"])
    ap.add_argument("--params", default=None, help="JSON dict overriding planner parameters")
    ap.add_argument("--planners", nargs="*", default=list(PLANNERS))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    params = {k: dict(v) for k, v in DEFAULT_PARAMS.items()}
    for k, v in (json.loads(args.params) if args.params else {}).items():
        params.setdefault(k, {}).update(v)

    files = sorted(Path(args.pred).glob("*.npz"))
    by_aoi = defaultdict(list)
    for f in files:
        by_aoi[f.stem.split("__")[0]].append(f)
    calib, test = [], []
    for aoi, fs in by_aoi.items():
        k = int(len(fs) * args.calib_frac)
        calib += fs[:k]; test.append((aoi, fs[k:]))

    if calib:
        Gc = build_graph(calib, args.agg)
        p_true = [e["p_flood"] if e["flooded_true"] else 1 - e["p_flood"] for _, _, e in Gc.edges(data=True)]
        q = conformal_threshold(np.array(p_true), args.conformal_alpha) if p_true else 0.5
    else:
        q = 0.5
    params["conformal"]["q"] = q
    print(f"conformal q = {q:.4f} (flood possible when p >= {1 - q:.4f})")

    rows = []
    for aoi, fs in test:
        rows += run_pairs(build_graph(fs, args.agg), aoi, args.pairs // max(1, len(test)), args.planners, params, rng)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "rows.csv", index=False)
    if len(df):
        summ = summarise(df)
        summ.to_csv(out / "summary.csv", index=False)
        print(summ.to_string(index=False))
    (out / "params.json").write_text(json.dumps({"params": params, "args": vars(args)}, indent=2, default=str))


if __name__ == "__main__":
    main()
