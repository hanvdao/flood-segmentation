"""GEOID-Flood loader (Chiriaco et al., ECCV 2026 workshops; data CC BY 4.0).

Written against the layout of github.com/links-ads/geoid-flood (datasets/geoid.py, v1.1):

    <root>/data_tiles_s256_st128.csv          one row per 256x256 chip per modality and time:
        label_id, tile_id, modality (s1grd|s1rtc|s2l2a|dem), image_time (pre|post|NaN),
        x, y, size, split (train|val|test), cloud_cover, positive_proportion, valid_proportion
    <root>/<EVENT-AOI>/<modality>/<tile_id>.tif   1024x1024 rasters, 10 m
    <root>/<EVENT-AOI>/label/<label_id>.tif       0 bg, 1 permanent water, 2 flood, 255 invalid
    S1 values are linear backscatter (converted to dB here); S2 L2A has 12 bands
    B01-B08, B8A, B09, B11, B12; DEM is Copernicus GLO-30 in metres.

The held-out tree (geoid-flood-heldout, CEMS EMSR857-871, Feb-Mar 2026) has the same layout and
is used as the temporal out-of-distribution test set.

NOTE: the window convention (x = column offset, y = row offset) follows the official loader's
read_raster(window=...) usage but has not been checked against downloaded files yet; run
`python -m floodseg.data.geoid --root data/geoid-flood --check` on the sample once.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import (IGNORE, dem_features, empty_sample, finish, linear_to_db, norm_s1_db, norm_s2,
                     set_modality)

S2_SELECT = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11]  # B02..B08, B8A, B11, B12 from the 12 stored bands


def event_folder(label_id: str) -> str:
    return label_id.replace("_label", "").rsplit("-", 1)[0]


def read_window(path: Path, x: int, y: int, size: int) -> np.ndarray:
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(path) as src:
        return src.read(window=Window(x, y, size, size), boundless=True, fill_value=0).astype(np.float32)


def from_raw(r: dict, domain: str) -> dict:
    """Model sample (normalised modalities, avail flags, mask, meta) from raw() arrays."""
    size = r["size"]
    s = empty_sample(size, size)
    for name in ("s1_post", "s1_pre"):
        if r.get(name) is not None:
            db, bad = linear_to_db(np.asarray(r[name], np.float32))
            set_modality(s, name, norm_s1_db(db, bad))
    if r.get("s2_pre") is not None:
        set_modality(s, "s2_pre", norm_s2(np.asarray(r["s2_pre"], np.float32)))
    if r.get("dem") is not None:
        set_modality(s, "dem", dem_features(np.asarray(r["dem"], np.float32)))
    if r.get("mask") is not None:
        mask = np.asarray(r["mask"]).astype(np.int64)
    else:
        mask = np.full((size, size), IGNORE, np.int64)
    mask[(mask < 0) | (mask > 2)] = IGNORE
    s["mask"] = mask
    s["meta"] = {"dataset": "geoid", "domain": domain, "event": r["event"],
                 "chip": f"{r['label_id']}_{r['x']}_{r['y']}"}
    return s


class GEOIDFlood:
    def __init__(self, root: str | Path, split: str = "train", s1_product: str = "s1grd",
                 metadata: str = "data_tiles_s256_st128.csv", min_valid: float = 0.05,
                 max_s2_cloud: float = 0.5, train: bool | None = None, crop: int | None = None,
                 domain: str | None = None, limit: int | None = None,
                 include_events: list[str] | None = None, exclude_events: list[str] | None = None,
                 include_tiles: str | None = None, exclude_tiles: str | None = None):
        """include/exclude_events: CEMS activation prefixes, e.g. ["EMSR754"] (Typhoon Yagi,
        Vietnam). Excluding Vietnam events from training keeps the Vietnam test truly unseen.
        include/exclude_tiles: a text file of tile ids (EMSR399-1-3), e.g. data/subset/vietnam_tiles.txt
        from scripts/make_subset.py; a missing file is ignored."""
        import pandas as pd

        self.root, self.s1, self.crop = Path(root), s1_product, crop
        self.train = (split == "train") if train is None else train
        self.domain = domain or f"geoid_{split}"
        # metadata: file name under root, or an already loaded DataFrame (scripts/prep_chips.py reuses one)
        md = metadata if isinstance(metadata, pd.DataFrame) else pd.read_csv(self.root / metadata)
        if split != "all":
            md = md[md["split"] == split]
        md = md[md["modality"].isin([s1_product, "s2l2a", "dem"])]
        act = md["label_id"].str.split("-").str[0]
        if include_events:
            md = md[act.isin(include_events)]
        if exclude_events:
            md = md[~act.reindex(md.index).isin(exclude_events)]
        tile = md["label_id"].str.replace("_label", "", regex=False)
        for path, keep in ((include_tiles, True), (exclude_tiles, False)):
            if path and Path(path).exists():
                ids = {t.strip() for t in Path(path).read_text().split() if t.strip()}
                md = md[tile.reindex(md.index).isin(ids) == keep]
        groups: dict[tuple, dict] = defaultdict(dict)
        for r in md.itertuples(index=False):
            key = (r.label_id, int(r.x), int(r.y), int(r.size))
            t = r.image_time if isinstance(r.image_time, str) else "static"
            groups[key][(r.modality, t)] = r
        self.samples = []
        label_ok: dict[str, bool] = {}  # with a partial download (subset), skip chips whose files are absent
        for key, rows in groups.items():
            lid = key[0]
            if lid not in label_ok:
                label_ok[lid] = (self.root / event_folder(lid) / "label" / f"{lid}.tif").exists()
            if not label_ok[lid]:
                continue
            post = rows.get((s1_product, "post"))
            if post is None:
                continue
            if "valid_proportion" in post._fields and post.valid_proportion < min_valid:
                continue
            self.samples.append((key, rows))
        self.samples.sort(key=lambda kv: kv[0])
        if limit:
            self.samples = self.samples[:limit]
        self.max_s2_cloud = max_s2_cloud

    def __len__(self):
        return len(self.samples)

    def _path(self, label_id, modality, tile_id):
        return self.root / event_folder(label_id) / modality / f"{tile_id}.tif"

    def raw(self, i: int) -> dict:
        """Unnormalised arrays of chip i, exactly as stored (S1 linear, S2 x10000, DEM metres, label).
        A modality that is absent (or S2 above max_s2_cloud) is None. scripts/prep_chips.py saves these
        to compact shards; from_raw() turns them into a model sample, so both paths match."""
        (label_id, x, y, size), rows = self.samples[i]
        out = {"label_id": label_id, "x": x, "y": y, "size": size, "event": event_folder(label_id)}
        for t, name in (("post", "s1_post"), ("pre", "s1_pre")):
            r = rows.get((self.s1, t))
            p = self._path(label_id, self.s1, r.tile_id) if r is not None else None
            out[name] = read_window(p, x, y, size)[:2] if p is not None and p.exists() else None
        out["s2_pre"] = None
        r = rows.get(("s2l2a", "pre"))
        if r is not None and getattr(r, "cloud_cover", 0) <= self.max_s2_cloud:
            p = self._path(label_id, "s2l2a", r.tile_id)
            if p.exists():
                a = read_window(p, x, y, size)
                out["s2_pre"] = a[S2_SELECT] if a.shape[0] == 12 else a
        out["dem"] = None
        r = rows.get(("dem", "static")) or rows.get(("dem", "pre")) or rows.get(("dem", "post"))
        if r is not None and self._path(label_id, "dem", r.tile_id).exists():
            out["dem"] = read_window(self._path(label_id, "dem", r.tile_id), x, y, size)[0]
        lp = self.root / event_folder(label_id) / "label" / f"{label_id}.tif"
        out["mask"] = read_window(lp, x, y, size)[0] if lp.exists() else None
        return out

    def load(self, i: int) -> dict:
        return from_raw(self.raw(i), self.domain)

    def __getitem__(self, i):
        return finish(self.load(i), self.train, self.crop)


def main():
    ap = argparse.ArgumentParser(description="Inspect a GEOID-Flood download")
    ap.add_argument("--root", required=True)
    ap.add_argument("--check", action="store_true", help="load a few chips and print stats")
    ap.add_argument("--countries", action="store_true", help="list countries per split from tile_catalog.parquet")
    a = ap.parse_args()
    if a.countries:
        import pandas as pd

        cat = pd.read_parquet(Path(a.root) / "tile_catalog.parquet")
        col = next(c for c in cat.columns if "countr" in c.lower())
        ex = cat.explode(col) if cat[col].map(lambda v: isinstance(v, (list, np.ndarray))).any() else cat
        print(ex.groupby([col, "split"]).size().unstack(fill_value=0).sort_index().to_string())
        vn = ex[ex[col].astype(str).str.contains("Viet|VNM|VN", case=False, regex=True)]
        print(f"\nVietnam tiles: {len(vn)}")
        if len(vn):
            ev = None
            for c in vn.columns:  # first text column holding EMSR ids (skip binary geometry columns)
                v = vn[c].dropna()
                if len(v) and isinstance(v.iloc[0], str) and v.str.match(r"EMSR\d+").mean() > 0.9:
                    ev = v.str.extract(r"^(EMSR\d+)")[0]
                    break
            print("Vietnam events (exclude them from training for a clean OOD test):")
            if ev is None:
                print("  no EMSR id column found; run scripts/inspect_geoid.py")
            else:
                print(ev.groupby(vn["split"]).apply(lambda s: sorted(set(s))).to_string())
    if a.check:
        for split in ("train", "val", "test"):
            try:
                ds = GEOIDFlood(a.root, split, train=False, limit=5)
            except Exception as e:  # noqa: BLE001
                print(split, "->", e)
                continue
            print(f"{split}: {len(ds)} chips (first 5 loaded)")
            for i in range(min(3, len(ds))):
                s = ds.load(i)
                print("  ", s["meta"]["chip"], "avail", s["avail"].tolist(),
                      "mask classes", np.unique(s["mask"]).tolist(),
                      "s1_post mean", float(s["s1_post"].mean()).__round__(3))


if __name__ == "__main__":
    main()
