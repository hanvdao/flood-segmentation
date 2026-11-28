"""Route planners that use flood predictions, from "treat predictions as certain" to
uncertainty-aware, plus an execution simulator with replanning.

Every planner has signature  plan(G, s, t, **params) -> list[node] | None.
Edge attributes used: length_m, p_flood (mean prediction), p_samples (S samples).

Planners
  oracle            shortest path on truly dry edges (upper bound, uses ground truth)
  shortest          ignores floods entirely
  deterministic     thresholds p_flood at tau, deletes "flooded" edges (predictions as certain)
  expected_cost     minimises sum L_e + p_e * D  (D = detour penalty in metres)
  chance_constrained  min length s.t. P(route fully dry) >= 1 - alpha (independent edges),
                    solved by Lagrangian relaxation + bisection
  cvar              picks, among candidate routes, the one with the lowest CVaR_beta of cost
                    over correlated scenarios drawn from the MC/ensemble samples
  conformal         deletes edges whose conformal prediction set contains "flooded"
  min_risk          maximises P(route fully dry), ignoring length
"""
from __future__ import annotations

import itertools
import math
from typing import Callable

import networkx as nx
import numpy as np

P_CLIP = 1e-6


def _p(d) -> float:
    p = d.get("p_flood", 0.0)
    return 0.0 if p is None or math.isnan(p) else float(p)


def path_edges(path):
    return list(zip(path[:-1], path[1:]))


def path_length(G, path) -> float:
    return float(sum(G[u][v]["length_m"] for u, v in path_edges(path)))


def path_dry_prob(G, path) -> float:
    """P(all edges dry) assuming independence."""
    return float(np.exp(sum(math.log(max(1 - _p(G[u][v]), P_CLIP)) for u, v in path_edges(path))))


def path_truly_dry(G, path) -> bool:
    return not any(G[u][v].get("flooded_true", False) for u, v in path_edges(path))


def _sp(G, s, t, weight):
    try:
        return nx.shortest_path(G, s, t, weight=weight)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


# ----------------------------------------------------------------------------- planners
def plan_oracle(G, s, t, **_):
    H = nx.subgraph_view(G, filter_edge=lambda u, v: not G[u][v].get("flooded_true", False))
    return _sp(H, s, t, "length_m")


def plan_shortest(G, s, t, **_):
    return _sp(G, s, t, "length_m")


def plan_deterministic(G, s, t, tau: float = 0.5, fallback: bool = True, **_):
    """Certainty-equivalent: an edge is flooded iff p >= tau, and that is taken as fact.
    If every route looks flooded, falls back to the plain shortest route (fallback=True)."""
    H = nx.subgraph_view(G, filter_edge=lambda u, v: _p(G[u][v]) < tau)
    p = _sp(H, s, t, "length_m")
    return p if p is not None or not fallback else plan_shortest(G, s, t)


def plan_expected_cost(G, s, t, detour_m: float = 2000.0, **_):
    return _sp(G, s, t, lambda u, v, d: d["length_m"] + _p(d) * detour_m)


def plan_min_risk(G, s, t, **_):
    """Route with the highest P(all dry) (ties broken by length). Fallback when a planner's
    reliability target cannot be met: a driver still has to go somewhere."""
    return _sp(G, s, t, lambda u, v, d: -math.log(max(1 - _p(d), P_CLIP)) + 1e-6 * d["length_m"])


def plan_chance_constrained(G, s, t, alpha: float = 0.1, iters: int = 30, fallback: bool = True, **_):
    """min length  s.t.  sum_e -log(1 - p_e) <= -log(1 - alpha).
    If no route meets the target: the min-risk route (fallback=True) or None."""
    budget = -math.log(1 - alpha)

    def risk(d):
        return -math.log(max(1 - _p(d), P_CLIP))

    def path_risk(path):
        return sum(risk(G[u][v]) for u, v in path_edges(path))

    best = _sp(G, s, t, "length_m")
    if best is None or path_risk(best) <= budget:
        return best
    lo, hi, feasible = 0.0, 1.0, None
    # grow hi until the Lagrangian path is feasible (or give up)
    for _ in range(40):
        p = _sp(G, s, t, lambda u, v, d, lam=hi: d["length_m"] + lam * risk(d))
        if p is not None and path_risk(p) <= budget:
            feasible = p
            break
        hi *= 4
    if feasible is None:  # no route meets the reliability target
        return plan_min_risk(G, s, t) if fallback else None
    for _ in range(iters):
        mid = (lo + hi) / 2
        p = _sp(G, s, t, lambda u, v, d, lam=mid: d["length_m"] + lam * risk(d))
        if p is not None and path_risk(p) <= budget:
            hi, feasible = mid, (p if path_length(G, p) < path_length(G, feasible) else feasible)
        else:
            lo = mid
    return feasible


def sample_scenarios(G, edges, n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, len(edges)) boolean flooded draws. Each scenario first picks one model sample
    (MC pass / ensemble member) so edges are correlated through the shared model error, then
    draws each edge as Bernoulli(p) from that sample."""
    P = np.stack([np.nan_to_num(np.asarray(G[u][v].get("p_samples", [_p(G[u][v])]), float)) for u, v in edges], 1)
    idx = rng.integers(0, P.shape[0], n)
    return rng.random((n, len(edges))) < P[idx]


def cvar(costs: np.ndarray, beta: float) -> float:
    q = np.quantile(costs, beta)
    tail = costs[costs >= q]
    return float(tail.mean())


def plan_cvar(G, s, t, beta: float = 0.9, detour_m: float = 2000.0, n_scenarios: int = 500,
              k_candidates: int = 8, seed: int = 0, **_):
    cands = []
    for lam in (0.0, 0.25, 1.0, 4.0):
        p = plan_expected_cost(G, s, t, detour_m=detour_m * lam) if lam else plan_shortest(G, s, t)
        if p:
            cands.append(p)
    for a in (0.01, 0.05, 0.2):
        p = plan_chance_constrained(G, s, t, alpha=a)
        if p:
            cands.append(p)
    try:
        w = lambda u, v, d: d["length_m"] + _p(d) * detour_m
        cands += list(itertools.islice(nx.shortest_simple_paths(G, s, t, weight=w), k_candidates))
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        pass
    uniq = {tuple(p): p for p in cands}
    if not uniq:
        return None
    rng = np.random.default_rng(seed)
    best, best_val = None, float("inf")
    for p in uniq.values():
        es = path_edges(p)
        L = np.array([G[u][v]["length_m"] for u, v in es])
        flooded = sample_scenarios(G, es, n_scenarios, rng)
        cost = L.sum() + detour_m * flooded.any(1)  # one detour if any edge is flooded
        val = cvar(cost, beta)
        if val < best_val:
            best, best_val = p, val
    return best


def plan_conformal(G, s, t, q: float = 0.5, fallback: bool = True, **_):
    """q from uncertainty.conformal_threshold on calibration edges. 'Flooded' is in an edge's
    prediction set iff 1 - p <= q, i.e. p >= 1 - q; those edges are removed (robust route).
    If that disconnects s and t: the min-risk route (fallback=True) or None."""
    H = nx.subgraph_view(G, filter_edge=lambda u, v: _p(G[u][v]) < 1 - q)
    p = _sp(H, s, t, "length_m")
    return p if p is not None or not fallback else plan_min_risk(G, s, t)


PLANNERS: dict[str, Callable] = {
    "oracle": plan_oracle,
    "shortest": plan_shortest,
    "deterministic": plan_deterministic,
    "expected_cost": plan_expected_cost,
    "chance_constrained": plan_chance_constrained,
    "cvar": plan_cvar,
    "conformal": plan_conformal,
    "min_risk": plan_min_risk,
}


# ----------------------------------------------------------------------------- execution
def simulate_with_replanning(G, s, t, planner: Callable, max_replans: int = 50, **params) -> dict:
    """Drive along the plan. On reaching the start of a truly flooded edge, the driver sees it,
    marks it blocked (p=1) and replans from there. Traversed edges are marked dry (p=0).
    Returns travelled distance, number of replans, and whether t was reached."""
    H = G.copy()
    cur, travelled, replans, visited = s, 0.0, 0, [s]
    path = planner(H, cur, t, **params)
    while path is not None and cur != t and replans <= max_replans:
        moved = False
        for u, v in path_edges(path):
            d = H[u][v]
            if d.get("flooded_true", False):
                d["p_flood"], d["p_samples"] = 1.0, np.ones_like(np.atleast_1d(d.get("p_samples", [1.0])))
                H.remove_edge(u, v)  # known impassable
                replans += 1
                break
            travelled += d["length_m"]
            d["p_flood"], d["p_samples"] = 0.0, np.zeros_like(np.atleast_1d(d.get("p_samples", [0.0])))
            cur = v
            visited.append(v)
            moved = True
        if cur == t:
            break
        path = planner(H, cur, t, **params)
        if path is None and not moved:
            break
    return {"reached": cur == t, "travelled_m": travelled, "replans": replans}


def evaluate_route(G, path, oracle_len: float | None) -> dict:
    if path is None:
        return {"found": False, "truly_dry": False, "length_m": np.nan, "pred_dry_prob": np.nan,
                "length_ratio": np.nan}
    L = path_length(G, path)
    return {"found": True, "truly_dry": path_truly_dry(G, path), "length_m": L,
            "pred_dry_prob": path_dry_prob(G, path),
            "length_ratio": L / oracle_len if oracle_len else np.nan}
