"""Tests on synthetic data written in the GEOID-Flood layout (no downloads)."""
import numpy as np
import pytest
import torch
from rasterio.transform import from_origin

from floodseg.data.common import CHANNELS, MODALITIES, collate
from floodseg.data.geoid import GEOIDFlood
from floodseg.data.vietnam import make_label, write_geoid_layout
from floodseg.models.fusion import FUSION, modality_dropout
from floodseg.shifts import DEFAULT_SHIFTS, apply_shift
from floodseg.uncertainty import auroc, conformal_threshold, ece, risk_coverage


def synth_scene(rng, H=520, W=520):
    yy, xx = np.mgrid[:H, :W]
    river = np.abs(yy - H / 2 - 40 * np.sin(xx / 60)) < 12
    flood = (np.abs(yy - H / 2 - 40 * np.sin(xx / 60)) < 60) & ~river
    vv = np.where(river | flood, 10 ** (-2.2), 10 ** (-0.8)) * rng.gamma(5, 1 / 5, (H, W))
    post = np.stack([vv, vv * 0.2]).astype(np.float32)
    pre_vv = np.where(river, 10 ** (-2.2), 10 ** (-0.8)) * rng.gamma(5, 1 / 5, (H, W))
    pre = np.stack([pre_vv, pre_vv * 0.2]).astype(np.float32)
    s2 = (rng.random((12, H, W)) * 3000 + 500).astype(np.float32)
    s2[:, river] = 300
    dem = (5 + 0.02 * np.abs(yy - H / 2) + rng.normal(0, 0.3, (H, W)))[None].astype(np.float32)
    occ = np.where(river, 95.0, 0.0)
    label = make_label(flood | river, occ, np.ones((H, W), bool))
    layers = {"s1grd_post": post, "s1grd_pre": pre, "s2l2a_pre": s2, "dem": dem}
    return layers, label


@pytest.fixture(scope="module")
def geoid_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("geoid")
    rng = np.random.default_rng(0)
    tr = from_origin(105.8, 21.1, 0.0000898, 0.0000898)
    for i, split in enumerate(["train", "train", "val", "test"]):
        layers, label = synth_scene(rng)
        write_geoid_layout(root, f"a{i}", tr, "EPSG:4326", layers, label, tile=512, chip=128, split=split)
    return root


def test_make_label():
    lab = make_label(np.array([[1, 1, 0]], bool), np.array([[90.0, 10, 0]]), np.array([[1, 1, 0]], bool))
    assert lab.tolist() == [[1, 2, 255]]


def test_geoid_loader(geoid_root):
    ds = GEOIDFlood(geoid_root, "train", crop=96)
    assert len(ds) > 0
    s = ds.load(0)
    assert s["avail"].tolist() == [1, 1, 1, 1]
    assert set(np.unique(s["mask"])) <= {0, 1, 2, 255}
    t = ds[0]
    assert t["s1_post"].shape == (2, 96, 96) and t["s2_pre"].shape == (10, 96, 96) and t["dem"].shape == (3, 96, 96)
    # Vietnam-style filtering by activation id
    assert len(GEOIDFlood(geoid_root, "all", exclude_events=["VNA0"])) < len(GEOIDFlood(geoid_root, "all"))


@pytest.mark.parametrize("fusion", ["early", "mid", "late"])
def test_fusion_models_handle_missing(fusion):
    b = {m: torch.randn(2, CHANNELS[m], 64, 64) for m in MODALITIES}
    b["avail"] = torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0.0]])
    m = FUSION[fusion](MODALITIES, 3, "resnet18", False, 0.2).eval()
    with torch.no_grad():
        y = m(b)
    assert y.shape == (2, 3, 64, 64) and torch.isfinite(y).all()


def test_modality_dropout_keeps_one():
    b = {m: torch.ones(64, CHANNELS[m], 4, 4) for m in MODALITIES}
    b["avail"] = torch.ones(64, 4)
    d = modality_dropout(b, MODALITIES, 0.9)
    assert (d["avail"].sum(1) >= 1).all()
    for j, m in enumerate(MODALITIES):
        assert torch.equal(d[m].flatten(1).abs().sum(1) > 0, d["avail"][:, j] > 0)


def test_shifts_run(geoid_root):
    ds = GEOIDFlood(geoid_root, "val")
    b = collate([ds[0], ds[1]])
    for s in DEFAULT_SHIFTS:
        out = apply_shift(b, s)
        assert all(torch.isfinite(out[m]).all() for m in MODALITIES), s
    assert apply_shift(b, "only_s1")["avail"][:, 2:].sum() == 0


def test_metrics():
    rng = np.random.default_rng(0)
    wrong = rng.random(5000) < 0.2
    score = wrong + rng.normal(0, 0.5, 5000)
    assert auroc(score, wrong) > 0.8
    assert abs(ece(np.full(10000, 0.8), rng.random(10000) < 0.8)) < 0.03
    aurc, r90 = risk_coverage(score, wrong)
    assert aurc < 0.2 and r90 < 0.2
    q = conformal_threshold(rng.random(1000), 0.1)
    assert 0 < q <= 1


def test_train_and_evaluate_end_to_end(geoid_root, tmp_path):
    from floodseg import evaluate, train

    root = str(geoid_root)
    sets = [f"data.train=[{{name: geoid, root: {root}, split: train}}]",
            f"data.val=[{{name: geoid, root: {root}, split: val}}]",
            f"data.eval=[{{name: geoid, root: {root}, split: test, domain: synth_test}}]",
            f"out_dir={tmp_path}/runs"]
    runs = []
    for seed in (0, 1):
        runs.append(train.main(["--config", "configs/smoke.yaml", "--seed", str(seed), "--set", *sets]))
    # resume path: a second call with the same seed loads last.pt and finishes immediately
    train.main(["--config", "configs/smoke.yaml", "--seed", "0", "--set", *sets])
    out = tmp_path / "res"
    evaluate.main(["--config", "configs/smoke.yaml", "--ckpt", str(runs[0] / "best.pt"), str(runs[1] / "best.pt"),
                   "--out", str(out), "--mc", "2", "--batch-size", "2", "--num-workers", "0", "--max-batches", "2",
                   "--shifts", "clean", "only_s1", "s2_clouds", "--set", *sets])
    import pandas as pd

    df = pd.read_csv(out / "results.csv")
    assert set(df["method"]) == {"single", "temp", "mcd", "ensemble", "ensemble_temp"}
    # single and temp give one row per seed: (2 + 2 + 1 + 1 + 1) rows per shift
    assert len(df) == 3 * 7 and df["ece"].between(0, 1).all()
    assert {"iou_flood_cov80", "risk_cov90", "rc_curve"} <= set(df.columns)
    ch = pd.read_csv(out / "chips.csv.gz")
    assert {"tp_f", "fp_f", "fn_f", "event", "mean_entropy", "seed"} <= set(ch.columns) and len(ch) > 0
    # Otsu baseline runs without checkpoints
    evaluate.main(["--config", "configs/smoke.yaml", "--out", str(tmp_path / "otsu"), "--methods", "otsu_global",
                   "otsu_chip", "--batch-size", "2", "--num-workers", "0", "--max-batches", "2", "--shifts", "clean",
                   "--set", *sets])
    df = pd.read_csv(tmp_path / "otsu" / "results.csv")
    assert set(df["method"]) == {"otsu_global", "otsu_chip"} and df["iou_flood"].notna().all()


def test_ablations_and_histograms(geoid_root, tmp_path):
    """Ungated mid fusion and no-modality-dropout train; cloud severities and probability histograms evaluate."""
    import numpy as np
    import pandas as pd

    from floodseg import evaluate, train

    root = str(geoid_root)
    sets = [f"data.train=[{{name: geoid, root: {root}, split: train}}]",
            f"data.val=[{{name: geoid, root: {root}, split: val}}]",
            f"data.eval=[{{name: geoid, root: {root}, split: test, domain: synth_test}}]",
            f"out_dir={tmp_path}/runs", "model.fusion=mid", "model.gate=false", "train.modality_dropout=0"]
    runs = [train.main(["--config", "configs/smoke.yaml", "--seed", str(s), "--set", f"run_name=ug", *sets])
            for s in (0, 1)]
    out = tmp_path / "res"
    evaluate.main(["--config", "configs/smoke.yaml", "--ckpt", *[str(r / "best.pt") for r in runs], "--out", str(out),
                   "--methods", "ensemble", "--batch-size", "2", "--num-workers", "0", "--max-batches", "2", "--hist",
                   "--shifts", "clean", "s2_clouds@0.8", "s2_clouds_masked@0.4", "--set", *sets])
    df = pd.read_csv(out / "results.csv")
    assert set(df["shift"]) == {"clean", "s2_clouds@0.8", "s2_clouds_masked@0.4"}
    for dom in ("val", "synth_test"):
        z = np.load(out / f"hists_{dom}.npz")
        h = z["ensemble_hist"]
        assert h.shape[1:] == (6, evaluate.HIST_BINS) and len(z["ensemble_chip"]) == len(h)
        # every labelled pixel appears once among the true-class rows and once per class row
        assert (h[:, :3].sum((1, 2)) == h[:, 3].sum(1)).all() and (h[:, 3].sum(1) == h[:, 5].sum(1)).all()


def test_chip_shards_match_tiles(geoid_root, tmp_path):
    from floodseg.data.chips import GEOIDChips, write_shard

    ds = GEOIDFlood(geoid_root, "train", train=False)
    write_shard(tmp_path / "train_0000.npz", [ds.raw(i) for i in range(3)])
    ch = GEOIDChips(str(tmp_path), "train", train=False)
    assert len(ch) == 3
    for i in range(3):
        a, b = ds.load(i), ch.load(i)
        assert a["meta"]["chip"] == b["meta"]["chip"] and np.array_equal(a["mask"], b["mask"])
        assert a["avail"].tolist() == b["avail"].tolist()
        for m in MODALITIES:
            assert np.allclose(a[m], b[m], atol=2e-2), m
    assert ch[0]["s1_post"].shape[0] == 2
    # glob over several inputs, duplicates by name counted once
    write_shard(tmp_path / "copy" / "train_0000.npz", [ds.raw(i) for i in range(3)])
    assert len(GEOIDChips(str(tmp_path) + "/**/*.npz", "train")) == 3


def test_subsample_spreads_events(geoid_root):
    from floodseg.evaluate import subsample

    ds = subsample(GEOIDFlood(geoid_root, "all", train=False), 4, grid=128)
    assert 0 < len(ds) <= 4 and all(k[0][1] % 128 == 0 and k[0][2] % 128 == 0 for k in ds.samples)


def test_pixel_sample_covers_all_batches():
    """The pixel subsample for ECE/AUROC/conformal must include the last batches (regression: a fixed
    per-batch quota filled the buffer after ~100 batches and silently dropped the remaining chips)."""
    import torch
    from floodseg import evaluate as ev
    from floodseg.uncertainty import PixelAccumulator
    n_batches, budget = 50, 1000
    acc = PixelAccumulator(3, max_pixels=budget, per_batch=budget // n_batches)
    for i in range(n_batches):
        p = torch.full((1, 3, 8, 8), 1 / 3)
        sc = {"mean": p, "entropy": torch.full((1, 8, 8), float(i)), "mi": torch.zeros(1, 8, 8),
              "maxprob": torch.zeros(1, 8, 8)}
        acc.add(sc, torch.zeros(1, 8, 8, dtype=torch.long))
    seen = set(float(x) for x in np.concatenate(acc.buf["entropy"]))
    assert seen == set(float(i) for i in range(n_batches))
    assert ev.PIXEL_BUDGET >= 1_000_000
