"""Compact GEOID-Flood chips written by scripts/prep_chips.py.

The full GEOID-Flood training split (~200 GB of 1024 px tiles) does not fit a free Kaggle disk, so a
CPU session downloads the tiles chunk by chunk, keeps a few non-overlapping 256 px chips per tile
(raw values: S1 linear float16, S2 x10000, DEM metres, label) and deletes the tiles. Each shard is one
.npz holding many chips; samples go through the same from_raw() as GEOIDFlood, so normalisation is
identical to reading the tiles directly.

    {name: chips, root: "/kaggle/input/**/chips/train", domain: geoid_train}
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

from .common import finish
from .geoid import from_raw

RAW_KEYS = ("s1_post", "s1_pre", "s2_pre", "dem", "mask")


def shard_files(root: str) -> list[str]:
    root = str(root)
    pat = root if root.endswith(".npz") else str(Path(root) / "*.npz")
    files = sorted(glob.glob(pat, recursive=True))
    # the same shard can be attached twice (two notebook versions as input): keep one copy per name
    seen, out = set(), []
    for f in files:
        if Path(f).name not in seen:
            seen.add(Path(f).name)
            out.append(f)
    return out


def write_shard(path: Path, chips: list[dict]):
    arrays, meta = {}, []
    for j, c in enumerate(chips):
        meta.append({k: c[k] for k in ("label_id", "x", "y", "size", "event")})
        for k in RAW_KEYS:
            a = c.get(k)
            if a is None:
                continue
            if k in ("s1_post", "s1_pre"):
                a = np.asarray(a, np.float32).astype(np.float16)
            elif k == "s2_pre":
                a = np.clip(np.nan_to_num(a), 0, 65535).astype(np.uint16)
            elif k == "dem":
                a = np.asarray(a, np.float32)
            else:
                a = np.asarray(a).astype(np.uint8)
            arrays[f"{j}_{k}"] = a
    arrays["meta"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.rename(path)


def read_meta(path: str) -> list[dict]:
    with np.load(path) as z:
        return json.loads(bytes(z["meta"]).decode())


class GEOIDChips:
    def __init__(self, root: str, split: str = "train", train: bool | None = None, crop: int | None = None,
                 domain: str | None = None, limit: int | None = None,
                 include_events: list[str] | None = None, exclude_events: list[str] | None = None,
                 exclude_tiles: str | None = None, **_):
        self.train = (split == "train") if train is None else train
        self.crop, self.domain = crop, domain or f"geoid_{split}"
        drop = set()
        if exclude_tiles and Path(exclude_tiles).exists():
            drop = {t.strip() for t in Path(exclude_tiles).read_text().split() if t.strip()}
        self.samples = []  # (shard, index in shard, meta)
        for f in shard_files(root):
            for j, m in enumerate(read_meta(f)):
                act = m["label_id"].split("-")[0]
                if include_events and act not in include_events:
                    continue
                if exclude_events and act in exclude_events:
                    continue
                if m["label_id"].replace("_label", "") in drop:
                    continue
                self.samples.append((f, j, m))
        if limit:
            self.samples = self.samples[:limit]
        if not self.samples:
            raise FileNotFoundError(f"no chips under {root}")

    def __len__(self):
        return len(self.samples)

    def raw(self, i: int) -> dict:
        f, j, m = self.samples[i]
        r = dict(m)
        with np.load(f) as z:
            for k in RAW_KEYS:
                key = f"{j}_{k}"
                r[k] = z[key] if key in z.files else None
        return r

    def load(self, i: int) -> dict:
        return from_raw(self.raw(i), self.domain)

    def __getitem__(self, i):
        return finish(self.load(i), self.train, self.crop)
