"""Conformal coverage under different calibration splits, from the per-chip probability histograms
written by `floodseg.evaluate --hist` (hists_<domain>.npz, clean inputs, ensemble methods).

    python paper/scripts/conformal_resplit.py --results docs/results_abl --out docs/results_abl/conformal

For each model (results/<model>/hists_*.npz) and ensemble method:
  * val       calibrate on the validation chips (as in the main evaluation; these chips were also
              used for checkpoint selection and temperature fitting);
  * id_split  calibrate on a random half of the ID-test activations, which played no part in training
              or model selection, and test on the other half (grouped by activation, repeated --reps times);
  * mondrian  class-conditional (per true class) thresholds fitted on the validation chips.
Reports marginal coverage, coverage per true class (background, permanent water, flood), mean set
size, per test domain and, for Vietnam, per activation.
Thresholds are on a grid of 1/HIST_BINS; the set includes the whole threshold bin, so coverage is
slightly conservative compared with exact split conformal.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["background", "permanent", "flood"]
C = 3


def load(path):
    z = np.load(path)
    out = {}
    for k in z.files:
        if k.endswith("_hist"):
            m = k[:-5]
            out[m] = {"hist": z[k].astype(np.int64), "chip": z[f"{m}_chip"], "event": z[f"{m}_event"]}
    return out


def act(event):
    return str(event).split("_")[0].split("-")[0]


def threshold_bin(true_hist, alpha):
    """Smallest bin index k such that the calibration pixels with p_true in bins >= k number at least
    ceil((n+1)(1-alpha)); sets {c : bin(p_c) >= k}. true_hist: (bins,) counts of p_true."""
    n = true_hist.sum()
    need = math.ceil((n + 1) * (1 - alpha))
    if need > n:
        return 0
    tail = np.cumsum(true_hist[::-1])[::-1]       # tail[k] = count with bin >= k
    return int(np.nonzero(tail >= need)[0].max())


def evaluate(h, k):
    """h: (2C, bins) summed histogram; k: scalar bin threshold or per-class array (Mondrian)."""
    ks = np.broadcast_to(np.asarray(k), (C,))
    n_c = h[:C].sum(1)
    cov_c = np.array([h[c, ks[c]:].sum() for c in range(C)]) / np.maximum(n_c, 1)
    n = n_c.sum()
    size = sum(h[C + c, ks[c]:].sum() for c in range(C)) / max(n, 1)
    return {"coverage": float((cov_c * n_c).sum() / max(n, 1)), "set_size": float(size),
            **{f"coverage_{CLASSES[c]}": float(cov_c[c]) if n_c[c] else np.nan for c in range(C)},
            "n_pixels": int(n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="folder with one subfolder per model holding hists_*.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--id-domain", default="geoid_test_id")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, ev_rows = [], []
    for mdir in sorted(p for p in Path(a.results).iterdir() if (p / "hists_val.npz").exists()):
        model = mdir.name.replace("_extra", "")
        doms = {f.stem[6:]: load(f) for f in mdir.glob("hists_*.npz")}
        for meth in doms["val"]:
            val = doms["val"][meth]["hist"].sum(0)
            k_val = threshold_bin(val[:C].sum(0), a.alpha)
            k_mon = np.array([threshold_bin(val[c], a.alpha) for c in range(C)])
            for dom, d in doms.items():
                if dom == "val" or meth not in d:
                    continue
                H = d[meth]["hist"]
                for split, k in (("val", k_val), ("mondrian", k_mon)):
                    rows.append({"model": model, "method": meth, "calibration": split, "domain": dom,
                                 **evaluate(H.sum(0), k)})
                    if split == "val":
                        acts = np.array([act(e) for e in d[meth]["event"]])
                        for ev in sorted(set(acts)):
                            ev_rows.append({"model": model, "method": meth, "domain": dom, "event": ev,
                                            **evaluate(H[acts == ev].sum(0), k)})
            # calibration on half of the ID-test activations, test on the rest (and on the other domains)
            if a.id_domain in doms and meth in doms[a.id_domain]:
                d = doms[a.id_domain][meth]
                acts = np.array([act(e) for e in d["event"]])
                uniq = np.array(sorted(set(acts)))
                rng = np.random.default_rng(0)
                reps = []
                for r in range(a.reps):
                    cal = set(rng.choice(uniq, len(uniq) // 2, replace=False))
                    m = np.isin(acts, list(cal))
                    k = threshold_bin(d["hist"][m][:, :C].sum((0, 1)), a.alpha)
                    rep = {"rep": r, f"{a.id_domain}_rest": evaluate(d["hist"][~m].sum(0), k)}
                    for dom, dd in doms.items():
                        if dom not in ("val", a.id_domain) and meth in dd:
                            rep[dom] = evaluate(dd[meth]["hist"].sum(0), k)
                    reps.append(rep)
                for dom in reps[0]:
                    if dom == "rep":
                        continue
                    df = pd.DataFrame([r[dom] for r in reps])
                    row = {"model": model, "method": meth, "calibration": "id_split", "domain": dom}
                    for c in df.columns:
                        row[c] = float(df[c].mean())
                    row["coverage_p05"] = float(df["coverage"].quantile(0.05))
                    row["coverage_p95"] = float(df["coverage"].quantile(0.95))
                    rows.append(row)
    pd.DataFrame(rows).to_csv(out / "conformal_splits.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(out / "conformal_events.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    main()
