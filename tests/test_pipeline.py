"""Fast tests on synthetic data (no downloads): labels, graph, uncertainty, routing, model."""
import math

import networkx as nx
import numpy as np
import pytest
import torch
from affine import Affine

from floodroute.data.sn8 import FLOODED, rasterize_labels, split_tiles
from floodroute.graph import attach_probabilities, attach_truth_from_mask, graph_from_geojson
from floodroute.models.unet import build_model, enable_mc_dropout
from floodroute.routing import (PLANNERS, cvar, evaluate_route, path_dry_prob, path_length,
                                simulate_with_replanning)
from floodroute.uncertainty import (TemperatureScaler, conformal_threshold, expected_calibration_error,
                                    predictive_summary)
from floodroute.vietnam import otsu_water

# 100 x 100 px grid, 1e-5 deg per pixel, origin at (lon 10.0, lat 50.0)
T = Affine(1e-5, 0, 10.0, 0, -1e-5, 50.0)


def px(c, r):
    return [10.0 + c * 1e-5, 50.0 - r * 1e-5]


def grid_geojson(flooded_cols=(50,)):
    """3 horizontal roads (rows 10, 50, 90) joined by vertical roads at cols 10, 50, 90.
    The middle horizontal road is flooded between cols 10 and 90 when 50 in flooded_cols."""
    feats = []
    for r in (10, 50, 90):
        for c0, c1 in ((10, 50), (50, 90)):
            fl = "yes" if (r == 50 and 50 in flooded_cols) else None
            feats.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": [px(c0, r), px(c1, r)]},
                          "properties": {"highway": "residential", "lanes": "2", "flooded": fl}})
    for c in (10, 50, 90):
        for r0, r1 in ((10, 50), (50, 90)):
            feats.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": [px(c, r0), px(c, r1)]},
                          "properties": {"highway": "residential", "lanes": "2", "flooded": None}})
    return {"type": "FeatureCollection", "features": feats}


def test_rasterize_labels_marks_flooded_road():
    lab = rasterize_labels(grid_geojson(), T, (100, 100))
    assert lab.shape == (2, 100, 100)
    assert lab[0, 50, 30] == FLOODED and lab[0, 10, 30] == 1 and lab[0, 30, 30] == 0


def test_graph_and_probabilities():
    G = graph_from_geojson(grid_geojson())
    assert nx.is_connected(G)
    flooded = [e for *_, e in G.edges(data=True) if e["flooded_true"]]
    assert len(flooded) == 2
    p = np.zeros((4, 100, 100), np.float32)
    p[:, 45:56, :] = 0.9  # model thinks the middle road is flooded
    attach_probabilities(G, p, T, agg="mean")
    for *_, e in G.edges(data=True):
        assert (e["p_flood"] > 0.5) == e["flooded_true"]
    mask = np.zeros((100, 100), bool); mask[48:53, :] = True
    attach_truth_from_mask(G, mask, T)
    assert sum(e["flooded_true"] for *_, e in G.edges(data=True)) == 2


def _graph_with_probs(p_mid, samples=None):
    G = graph_from_geojson(grid_geojson())
    for *_, e in G.edges(data=True):
        e["p_flood"] = p_mid if e["flooded_true"] else 0.02
        e["p_samples"] = np.array(samples if (samples is not None and e["flooded_true"]) else [e["p_flood"]] * 4)
    return G


def _ends():
    return tuple(px(10, 50)), tuple(px(90, 50))


def test_planners_avoid_confident_flood():
    G = _graph_with_probs(0.95)
    s, t = (round(v, 7) for v in _ends()[0]), (round(v, 7) for v in _ends()[1])
    s, t = tuple(s), tuple(t)
    oracle = PLANNERS["oracle"](G, s, t)
    assert evaluate_route(G, oracle, path_length(G, oracle))["truly_dry"]
    assert not evaluate_route(G, PLANNERS["shortest"](G, s, t), None)["truly_dry"]
    for name in ("deterministic", "expected_cost", "chance_constrained", "cvar", "conformal", "min_risk"):
        r = evaluate_route(G, PLANNERS[name](G, s, t), path_length(G, oracle))
        assert r["truly_dry"], name


def test_uncertain_flood_separates_planners():
    """p = 0.4 on the flooded road: thresholding at 0.5 takes it (unsafe); risk-aware ones do not."""
    G = _graph_with_probs(0.4, samples=[0.05, 0.1, 0.7, 0.75])
    s, t = (tuple(round(v, 7) for v in e) for e in _ends())
    assert not evaluate_route(G, PLANNERS["deterministic"](G, s, t), None)["truly_dry"]
    assert evaluate_route(G, PLANNERS["chance_constrained"](G, s, t, alpha=0.1), None)["truly_dry"]
    assert evaluate_route(G, PLANNERS["cvar"](G, s, t, beta=0.9, detour_m=500), None)["truly_dry"]
    sim = simulate_with_replanning(G, s, t, PLANNERS["deterministic"])
    assert sim["reached"] and sim["replans"] == 1
    assert 0 < path_dry_prob(G, PLANNERS["shortest"](G, s, t)) < 1


def test_uncertainty_utils():
    rng = np.random.default_rng(0)
    samples = rng.dirichlet([1, 1, 1], size=(10, 4, 4)).transpose(0, 3, 1, 2)  # (S, C, H, W)
    s = predictive_summary(samples)
    assert np.all(s["mutual_info"] >= -1e-6)
    y = rng.random(1000) < 0.3
    q = conformal_threshold(np.where(y, 0.3, 0.7), alpha=0.1)
    assert 0 <= q <= 1
    ece, _ = expected_calibration_error(np.full(1000, 0.7), rng.random(1000) < 0.7)
    assert ece < 0.05
    logits = torch.randn(2000, 3) * 5
    labels = torch.distributions.Categorical(logits=logits / 5).sample()
    assert 3 < TemperatureScaler().fit(logits, labels) < 8
    assert math.isclose(cvar(np.arange(10.0), 0.8), 8.5)


@pytest.mark.parametrize("backbone", ["unet_small"])
def test_model_mc_dropout_varies(backbone):
    m = build_model(backbone, 6, [3, 3], dropout=0.5, pretrained=False, width=8)
    x = torch.randn(1, 6, 64, 64)
    assert m(x).shape == (1, 6, 64, 64)
    enable_mc_dropout(m)
    with torch.no_grad():
        assert not torch.allclose(m(x), m(x))


def test_spatial_split_keeps_blocks_together(tmp_path):
    files = [tmp_path / f"AOI__0_{x}_{y}.npz" for x in range(8) for y in range(8)]
    tr, va = split_tiles(files, 0.25, seed=0, block=4)
    assert len(va) == 16 and not set(tr) & set(va)


def test_otsu_separates_water():
    rng = np.random.default_rng(0)
    vv = np.where(np.arange(10000).reshape(100, 100) < 3000, rng.normal(-22, 1.5, (100, 100)),
                  rng.normal(-8, 2, (100, 100)))
    water, thr = otsu_water(vv)
    assert -20 < thr < -10 and abs(water.mean() - 0.3) < 0.02
