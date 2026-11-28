"""Sen1Floods11 (Bonafilia et al. 2020) hand-labelled Sentinel-1 flood chips.

This is the 10 m track of the study: the same model code trained on Sentinel-1 VV/VH so it
can be applied to Vietnam (Typhoon Yagi 2024, HCMC), where no very-high-resolution labelled
imagery is available. Public bucket gs://sen1floods11 (no account needed).

Chips: 512x512, S1Hand = 2 bands (VV, VH) in dB, LabelHand = -1 (no data), 0 (dry), 1 (water).
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np

BASE_URL = "https://storage.googleapis.com/sen1floods11/v1.1"
SPLITS = {
    "train": "splits/flood_handlabeled/flood_train_data.csv",
    "val": "splits/flood_handlabeled/flood_valid_data.csv",
    "test": "splits/flood_handlabeled/flood_test_data.csv",
    "bolivia": "splits/flood_handlabeled/flood_bolivia_data.csv",  # held-out country
}
S1_DIR = "data/flood_events/HandLabeled/S1Hand"
LABEL_DIR = "data/flood_events/HandLabeled/LabelHand"

# Clip and scale dB values to roughly [0, 1]. The same function is used for Vietnam scenes.
DB_MIN = np.array([-30.0, -35.0], dtype=np.float32)[:, None, None]
DB_MAX = np.array([5.0, 0.0], dtype=np.float32)[:, None, None]
IGNORE = 255


def normalise_s1_db(vv_vh_db: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(vv_vh_db.astype(np.float32), nan=-30.0)
    x = np.clip(x, DB_MIN, DB_MAX)
    return (x - DB_MIN) / (DB_MAX - DB_MIN)


def read_split(root: Path, split: str) -> list[tuple[Path, Path]]:
    rows = (root / SPLITS[split]).read_text().strip().splitlines()
    out = []
    for r in rows:
        s1, lab = [c.strip() for c in r.split(",")[:2]]
        out.append((root / S1_DIR / s1, root / LABEL_DIR / lab))
    return out


class Sen1FloodsDataset:
    def __init__(self, pairs: list[tuple[Path, Path]], crop: int = 256, train: bool = True):
        self.pairs, self.crop, self.train = pairs, crop, train

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        import rasterio
        import torch

        s1p, lp = self.pairs[i]
        with rasterio.open(s1p) as s:
            x = normalise_s1_db(s.read())
        with rasterio.open(lp) as s:
            y = s.read(1).astype(np.int64)
        y[y < 0] = IGNORE
        if self.train:
            c = self.crop
            r0, c0 = random.randint(0, y.shape[0] - c), random.randint(0, y.shape[1] - c)
            x, y = x[:, r0:r0 + c, c0:c0 + c], y[r0:r0 + c, c0:c0 + c]
            if random.random() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
            if random.random() < 0.5:
                x, y = x[:, ::-1], y[::-1]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))[None]
