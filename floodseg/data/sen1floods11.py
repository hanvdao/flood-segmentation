"""Sen1Floods11 (Bonafilia et al. 2020, CC BY 4.0), hand-labelled split, used as a
cross-dataset and cross-region shift test (and optionally extra training data).

Per chip (512x512, 10 m): S1Hand (VV, VH sigma0 dB, post-event), S2Hand (13 bands L1C,
same date), LabelHand (-1 no data, 0 dry, 1 water), JRCWaterHand (permanent water), and the DEM
we add with scripts/add_dem.py (DEMHand/<chip>_DEM.tif, Copernicus GLO-30).

Differences from GEOID-Flood worth reporting: no pre-event S1; S2 is L1C (top of atmosphere)
and acquired near the flood date, not before; labels have no permanent/flood split, so we
derive it: water & JRC permanent -> 1, other water -> 2.
Splits: train / valid / test (random chips) and bolivia (an unseen country: OOD).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import FLOOD, IGNORE, PERM, dem_features, empty_sample, finish, norm_s1_db, norm_s2, set_modality

BASE = "data/flood_events/HandLabeled"
SPLIT_FILES = {"train": "flood_train_data.csv", "val": "flood_valid_data.csv", "test": "flood_test_data.csv",
               "bolivia": "flood_bolivia_data.csv"}
S2_SELECT = [1, 2, 3, 4, 5, 6, 7, 8, 11, 12]  # B02..B08, B8A, B11, B12 from 13 L1C bands


def chip_ids(root: Path, split: str) -> list[str]:
    rows = (root / "splits/flood_handlabeled" / SPLIT_FILES[split]).read_text().strip().splitlines()
    return [r.split(",")[0].strip().replace("_S1Hand.tif", "") for r in rows if r.strip()]


def _read(path: Path) -> np.ndarray:
    import rasterio

    with rasterio.open(path) as src:
        return src.read().astype(np.float32)


class Sen1Floods11:
    def __init__(self, root: str | Path, split: str = "test", train: bool | None = None, crop: int | None = None,
                 use_s2: bool = True, use_dem: bool = True, limit: int | None = None):
        self.root, self.split, self.crop = Path(root), split, crop
        self.train = (split == "train") if train is None else train
        self.use_s2, self.use_dem = use_s2, use_dem
        self.ids = chip_ids(self.root, split)[:limit] if limit else chip_ids(self.root, split)
        self.domain = "sen1floods11_bolivia" if split == "bolivia" else f"sen1floods11_{split}"

    def __len__(self):
        return len(self.ids)

    def load(self, i: int) -> dict:
        cid, b = self.ids[i], self.root / BASE
        s1 = _read(b / "S1Hand" / f"{cid}_S1Hand.tif")
        H, W = s1.shape[1:]
        s = empty_sample(H, W)
        set_modality(s, "s1_post", norm_s1_db(s1, ~np.isfinite(s1).all(0)[None].repeat(2, 0)))
        p = b / "S2Hand" / f"{cid}_S2Hand.tif"
        if self.use_s2 and p.exists():
            set_modality(s, "s2_pre", norm_s2(_read(p)[S2_SELECT]))
        p = b / "DEMHand" / f"{cid}_DEM.tif"
        if self.use_dem and p.exists():
            set_modality(s, "dem", dem_features(_read(p)[0]))
        lab = _read(b / "LabelHand" / f"{cid}_LabelHand.tif")[0]
        p = b / "JRCWaterHand" / f"{cid}_JRCWaterHand.tif"
        perm = _read(p)[0] > 0 if p.exists() else np.zeros_like(lab, bool)
        mask = np.full(lab.shape, IGNORE, np.int64)
        mask[lab == 0] = 0
        mask[(lab == 1) & perm] = PERM
        mask[(lab == 1) & ~perm] = FLOOD
        s["mask"] = mask
        s["meta"] = {"dataset": "sen1floods11", "domain": self.domain, "event": cid.split("_")[0], "chip": cid}
        return s

    def __getitem__(self, i):
        return finish(self.load(i), self.train, self.crop)
