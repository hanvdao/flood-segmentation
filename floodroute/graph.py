"""Road graphs with per-edge flood probabilities.

Graph sources:
  * SpaceNet 8 annotation GeoJSON (roads carry the ground-truth `flooded` tag), and
  * OpenStreetMap ways for Vietnam (from scripts/vietnam/download_osm.py, same GeoJSON shape).

Each consecutive vertex pair of a LineString becomes an undirected edge, so OSM ways that share
a node are connected. Edge attributes:
    length_m      great-circle length
    coords        polyline [(lon, lat), ...]
    flooded_true  ground truth (bool) when known
    p_flood       mean predicted P(flooded)            (after attach_probabilities)
    p_samples     per-sample P(flooded), shape (S,)    (MC dropout passes / ensemble members)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import networkx as nx
import numpy as np

ROAD_TYPES_EXCLUDED = {"footway", "path", "steps", "cycleway", "pedestrian", "bridleway", "corridor", "proposed",
                       "construction", "platform"}


def haversine_m(lon1, lat1, lon2, lat2) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _key(lon, lat, nd=7):
    return (round(lon, nd), round(lat, nd))


def graph_from_geojson(geojson: dict | str | Path, drivable_only: bool = True, simplify: bool = True) -> nx.Graph:
    """Build the road graph. With simplify=True (default), chains of degree-2 nodes are merged
    so an edge is a road segment between junctions (or between changes of flood tag). This
    matters for risk: with one edge per OSM vertex, a route's P(all dry) under independence
    would depend on how densely the road was digitised."""
    if not isinstance(geojson, dict):
        geojson = json.loads(Path(geojson).read_text())
    G = nx.Graph()
    for feat in geojson.get("features", []):
        geom = feat.get("geometry") or {}
        props = feat.get("properties") or {}
        if geom.get("type") not in ("LineString", "MultiLineString"):
            continue
        if drivable_only and str(props.get("highway")) in ROAD_TYPES_EXCLUDED:
            continue
        lines = geom["coordinates"] if geom["type"] == "MultiLineString" else [geom["coordinates"]]
        flooded = props.get("flooded")
        flooded = None if flooded is None and "flooded" not in props else str(flooded).lower() in ("yes", "true", "1")
        for line in lines:
            for (x1, y1, *_), (x2, y2, *_) in zip(line[:-1], line[1:]):
                u, v = _key(x1, y1), _key(x2, y2)
                if u == v:
                    continue
                G.add_node(u, x=u[0], y=u[1]); G.add_node(v, x=v[0], y=v[1])
                attrs = dict(length_m=haversine_m(x1, y1, x2, y2), coords=[(x1, y1), (x2, y2)],
                             highway=props.get("highway"), osm_id=props.get("id"))
                if flooded is not None:
                    attrs["flooded_true"] = flooded
                if G.has_edge(u, v):  # duplicate segment: flooded if any copy is flooded
                    attrs["flooded_true"] = G[u][v].get("flooded_true", False) or attrs.get("flooded_true", False)
                G.add_edge(u, v, **attrs)
    return simplify_graph(G) if simplify else G


def _oriented(coords, start):
    return coords if _key(*coords[0][:2]) == start else coords[::-1]


def simplify_graph(G: nx.Graph) -> nx.Graph:
    """Merge degree-2 chains; edges keep the full polyline in `coords`."""
    G = G.copy()
    for n in list(G.nodes):
        if n not in G or G.degree(n) != 2:
            continue
        a, b = list(G.neighbors(n))
        if a == b or G.has_edge(a, b):
            continue
        e1, e2 = G[a][n], G[n][b]
        if e1.get("flooded_true") != e2.get("flooded_true"):
            continue  # keep the boundary between flooded and dry parts
        coords = _oriented(e1["coords"], a)[:-1] + _oriented(e2["coords"], n)
        attrs = dict(e1, length_m=e1["length_m"] + e2["length_m"], coords=coords)
        G.remove_node(n)
        G.add_edge(a, b, **attrs)
    return G


def largest_component(G: nx.Graph) -> nx.Graph:
    if G.number_of_nodes() == 0:
        return G
    return G.subgraph(max(nx.connected_components(G), key=len)).copy()


def _edge_pixels(coords, inv_transform, step_px: float = 2.0):
    """Sample (row, col) points every ~step_px along a polyline given in lon/lat."""
    rows, cols = [], []
    for (x1, y1, *_), (x2, y2, *_) in zip(coords[:-1], coords[1:]):
        c1, r1 = inv_transform * (x1, y1)
        c2, r2 = inv_transform * (x2, y2)
        n = max(2, int(math.hypot(c2 - c1, r2 - r1) / step_px) + 1)
        t = np.linspace(0, 1, n)
        rows.append(r1 + t * (r2 - r1)); cols.append(c1 + t * (c2 - c1))
    return np.concatenate(rows), np.concatenate(cols)


def attach_probabilities(G: nx.Graph, p_samples: np.ndarray, transform, agg: str = "q90",
                         halfwidth_px: int = 0) -> nx.Graph:
    """p_samples: (S, H, W) per-sample P(flooded) on the raster grid given by `transform`
    (an affine.Affine). For each edge, values along the centreline are aggregated per sample:
    'mean', 'max' or 'q90' (90th percentile, robust to a few bad pixels).
    Can be called once per tile on a graph spanning many tiles: edges outside the raster keep
    the value from an earlier tile, or NaN if no tile covers them."""
    S, H, W = p_samples.shape
    inv = ~transform
    for u, v, d in G.edges(data=True):
        rr, cc = _edge_pixels(d["coords"], inv)
        if halfwidth_px > 0:  # widen the sampling corridor
            offs = np.arange(-halfwidth_px, halfwidth_px + 1)
            rr = (rr[:, None] + offs[None]).ravel(); cc = np.repeat(cc, len(offs))
        rr, cc = np.round(rr).astype(int), np.round(cc).astype(int)
        ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        if not ok.any():
            if "p_flood" not in d:
                d["p_samples"], d["p_flood"] = np.full(S, np.nan, dtype=np.float32), float("nan")
            continue  # outside this raster: keep any value set from another tile
        vals = p_samples[:, rr[ok], cc[ok]]  # (S, n)
        if agg == "mean":
            ps = vals.mean(1)
        elif agg == "max":
            ps = vals.max(1)
        else:
            ps = np.quantile(vals, 0.9, axis=1)
        d["p_samples"] = ps.astype(np.float32)
        d["p_flood"] = float(ps.mean())
    return G


def attach_truth_from_mask(G: nx.Graph, water_mask: np.ndarray, transform, min_frac: float = 0.3) -> nx.Graph:
    """Ground truth from a flood-extent raster (Vietnam): an edge is flooded when at least
    `min_frac` of its centreline samples fall on water."""
    H, W = water_mask.shape
    inv = ~transform
    for u, v, d in G.edges(data=True):
        rr, cc = (np.round(a).astype(int) for a in _edge_pixels(d["coords"], inv))
        ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        if ok.any():
            d["flooded_true"] = bool(water_mask[rr[ok], cc[ok]].mean() >= min_frac)
    return G
