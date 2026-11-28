"""SpaceNet 8 (flooded roads and buildings) loading, label rasterisation and PyTorch dataset.

Layout of one AOI after download (e.g. Germany_Training_Public/):
    PRE-event/<pre_id>_<tile>.tif         3-band uint8, EPSG:4326, ~0.3-0.5 m
    POST-event/<post_id>_<tile>.tif       3-band uint8, different grid and resolution
    annotations/<tile>.geojson            OSM roads (LineString) + buildings (Polygon), CRS84,
                                          properties: highway, lanes, flooded ("yes" or null), ...
    <AOI>_label_image_mapping.csv         label, pre-event image, post-event image 1, post-event image 2

`prepare_tile` warps the post image onto the pre-event grid and rasterises labels into
class maps with values 0 = background, 1 = not flooded, 2 = flooded, one map for roads and
one for buildings. Prepared tiles are stored either as compressed .npz (small, ~5 MB/tile)
or as uncompressed .npy + .json (fmt="npy", ~13 MB/tile) that is memory-mapped, so random
crops are read without decompressing the whole tile. Use npy for training on a GPU machine.
"""
from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BG, DRY, FLOODED = 0, 1, 2
LANE_WIDTH_M = 3.0  # metres per lane; the road is buffered by lanes * width / 2 on each side
IGNORE = 255


@dataclass
class TileRecord:
    aoi: str
    tile: str
    pre: Path
    posts: list[Path]
    annotation: Path


def read_mapping(aoi_dir: str | Path) -> list[TileRecord]:
    aoi_dir = Path(aoi_dir)
    csvs = list(aoi_dir.glob("*_label_image_mapping.csv"))
    if not csvs:
        raise FileNotFoundError(f"No *_label_image_mapping.csv in {aoi_dir}")
    out = []
    with open(csvs[0], newline="") as fh:
        for row in csv.DictReader(fh):
            label = row["label"].strip()
            posts = [row[k].strip() for k in ("post-event image 1", "post-event image 2") if row.get(k, "").strip()]
            out.append(
                TileRecord(
                    aoi=aoi_dir.name,
                    tile=label.replace(".geojson", ""),
                    pre=aoi_dir / "PRE-event" / row["pre-event image"].strip(),
                    posts=[aoi_dir / "POST-event" / p for p in posts],
                    annotation=aoi_dir / "annotations" / label,
                )
            )
    return out


def road_half_width_m(props: dict) -> float:
    try:
        lanes = int(str(props.get("lanes") or "2").split(";")[0])
    except ValueError:
        lanes = 2
    lanes = min(max(lanes, 1), 6)
    return lanes * LANE_WIDTH_M / 2.0


def _is_flooded(props: dict) -> bool:
    return str(props.get("flooded") or "").lower() in ("yes", "true", "1")


def metres_per_pixel(transform, lat: float) -> float:
    """Approximate ground sampling distance for an EPSG:4326 grid."""
    deg = abs(transform.a)
    return deg * 111_320.0 * math.cos(math.radians(lat))


def rasterize_labels(geojson: dict, transform, shape: tuple[int, int]) -> np.ndarray:
    """Return uint8 array (2, H, W): [roads, buildings] with values BG / DRY / FLOODED.

    Flooded features are burned after dry ones so they win where they overlap.
    """
    from rasterio.features import rasterize
    from shapely.geometry import shape as to_shape
    from shapely.affinity import affine_transform

    inv = ~transform
    inv_params = [inv.a, inv.b, inv.d, inv.e, inv.c, inv.f]
    lat0 = transform.f + transform.e * shape[0] / 2
    mpp = metres_per_pixel(transform, lat0)

    roads_dry, roads_fl, bld_dry, bld_fl = [], [], [], []
    for feat in geojson.get("features", []):
        geom = feat.get("geometry")
        if not geom:
            continue
        props = feat.get("properties") or {}
        g = affine_transform(to_shape(geom), inv_params)  # to pixel coordinates
        if g.is_empty:
            continue
        flooded = _is_flooded(props)
        if g.geom_type in ("LineString", "MultiLineString"):
            g = g.buffer(road_half_width_m(props) / mpp, cap_style="flat")
            (roads_fl if flooded else roads_dry).append(g)
        elif g.geom_type in ("Polygon", "MultiPolygon"):
            (bld_fl if flooded else bld_dry).append(g)

    out = np.zeros((2, *shape), dtype=np.uint8)
    for ch, (dry, fl) in enumerate(((roads_dry, roads_fl), (bld_dry, bld_fl))):
        shapes = [(g, DRY) for g in dry] + [(g, FLOODED) for g in fl]
        if shapes:
            out[ch] = rasterize(shapes, out_shape=shape, fill=BG, dtype="uint8")
    return out


def warp_to(src_path: Path, dst_transform, dst_crs, dst_shape) -> np.ndarray:
    import rasterio
    from rasterio.warp import Resampling, reproject

    with rasterio.open(src_path) as src:
        dst = np.zeros((src.count, *dst_shape), dtype=np.uint8)
        for b in range(src.count):
            reproject(
                source=rasterio.band(src, b + 1),
                destination=dst[b],
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                resampling=Resampling.bilinear,
            )
    return dst


def prepare_tile(rec: TileRecord, out_dir: Path, fmt: str = "npz") -> Path:
    """Write <out_dir>/<aoi>__<tile>.{npz|npy} with pre, post (3xHxW uint8) and labels (2xHxW)."""
    import rasterio

    with rasterio.open(rec.pre) as src:
        pre = src.read()[:3].astype(np.uint8)
        transform, crs, shape = src.transform, src.crs, (src.height, src.width)
    post = warp_to(rec.posts[0], transform, crs, shape)[:3] if rec.posts else np.zeros_like(pre)
    if rec.annotation.exists():
        labels = rasterize_labels(json.loads(rec.annotation.read_text()), transform, shape)
    else:  # test AOIs have no labels
        labels = np.full((2, *shape), IGNORE, dtype=np.uint8)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"transform": list(transform)[:6], "crs": str(crs), "annotation": str(rec.annotation)}
    stem = out_dir / f"{rec.aoi}__{rec.tile}"
    if fmt == "npy":
        np.save(stem.with_suffix(".npy"), np.concatenate([pre, post, labels], 0))
        stem.with_suffix(".json").write_text(json.dumps(meta))
        return stem.with_suffix(".npy")
    np.savez_compressed(stem.with_suffix(".npz"), pre=pre, post=post, labels=labels,
                        transform=np.array(meta["transform"]), crs=meta["crs"], annotation=meta["annotation"])
    return stem.with_suffix(".npz")


def tile_files(directory: Path) -> list[Path]:
    d = Path(directory)
    return sorted(list(d.glob("*.npz")) + list(d.glob("*.npy")))


def load_tile(path: Path, mmap: bool = False) -> dict:
    """Uniform access to a prepared tile: pre, post, labels, transform (6,), annotation."""
    path = Path(path)
    if path.suffix == ".npy":
        a = np.load(path, mmap_mode="r" if mmap else None)
        meta = json.loads(path.with_suffix(".json").read_text())
        return {"pre": a[0:3], "post": a[3:6], "labels": a[6:8], "transform": np.array(meta["transform"]),
                "annotation": meta["annotation"]}
    d = np.load(path)
    return {k: d[k] for k in ("pre", "post", "labels", "transform", "annotation")}


def tile_block(path: Path, block: int) -> str:
    """'Germany_Training_Public__0_15_63.npy' -> 'Germany_Training_Public:0:3:15' for block=4."""
    aoi, tile = Path(path).stem.split("__")
    parts = tile.split("_")
    try:
        z, x, y = (int(p) for p in parts[-3:])
        return f"{aoi}:{z}:{x // block}:{y // block}"
    except ValueError:
        return f"{aoi}:{tile}"


def split_tiles(paths: list[Path], val_frac: float, seed: int, block: int = 4) -> tuple[list[Path], list[Path]]:
    """Spatial split: tiles are grouped into block x block neighbourhoods and whole blocks go
    to validation. This avoids leakage between adjacent tiles and keeps validation tiles
    contiguous, so their road graphs can be stitched for routing experiments.
    block=1 gives a plain random tile split."""
    paths = sorted(paths)
    groups: dict[str, list[Path]] = {}
    for p in paths:
        groups.setdefault(tile_block(p, block), []).append(p)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    if len(paths) < 2:
        return paths, []
    target, val = max(1, int(round(len(paths) * val_frac))), []
    for k in keys:
        if len(val) >= target:
            break
        val += groups[k]
    if len(val) == len(paths):  # tiny datasets: keep at least one training tile
        val = val[:-1]
    vs = set(val)
    return [p for p in paths if p not in vs], sorted(val)


# ----------------------------------------------------------------------------- torch dataset
MEAN = np.array([0.485, 0.456, 0.406] * 2, dtype=np.float32)[:, None, None] * 255
STD = np.array([0.229, 0.224, 0.225] * 2, dtype=np.float32)[:, None, None] * 255


def to_input(pre: np.ndarray, post: np.ndarray) -> np.ndarray:
    """Stack pre and post into a normalised 6xHxW float32 array."""
    x = np.concatenate([pre, post], 0).astype(np.float32)
    return (x - MEAN) / STD


class SN8Dataset:
    """Random crops from prepared tiles. Targets: roads and buildings class maps (long)."""

    def __init__(self, files: list[Path], crop: int = 512, train: bool = True, samples_per_tile: int = 1):
        self.files = list(files)
        self.crop, self.train, self.spt = crop, train, samples_per_tile
        self._cache: dict[int, dict] = {}

    def __len__(self):
        return len(self.files) * self.spt

    def __getitem__(self, idx):
        import torch

        d = load_tile(self.files[idx % len(self.files)], mmap=True)
        H, W = d["labels"].shape[1:]
        c = self.crop
        if self.train and H >= c and W >= c:  # crop before converting: only the crop is read from disk
            r0, c0 = random.randint(0, H - c), random.randint(0, W - c)
            sl = (slice(None), slice(r0, r0 + c), slice(c0, c0 + c))
            pre, post, lab = d["pre"][sl], d["post"][sl], d["labels"][sl]
        else:
            pre, post, lab = d["pre"], d["post"], d["labels"]
        x = to_input(np.asarray(pre), np.asarray(post))
        y = np.asarray(lab).astype(np.int64)
        H, W = y.shape[1:]
        if self.train:
            if H < c or W < c:
                ph, pw = max(0, c - H), max(0, c - W)
                x = np.pad(x, ((0, 0), (0, ph), (0, pw)))
                y = np.pad(y, ((0, 0), (0, ph), (0, pw)), constant_values=IGNORE)
                H, W = y.shape[1:]
            r0, c0 = random.randint(0, H - c), random.randint(0, W - c)
            x, y = x[:, r0:r0 + c, c0:c0 + c], y[:, r0:r0 + c, c0:c0 + c]
            if random.random() < 0.5:
                x, y = x[:, :, ::-1], y[:, :, ::-1]
            if random.random() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            k = random.randint(0, 3)
            x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k, (1, 2))
        else:  # pad to a multiple of 32 for the U-Net
            ph, pw = (-H) % 32, (-W) % 32
            x = np.pad(x, ((0, 0), (0, ph), (0, pw)))
            y = np.pad(y, ((0, 0), (0, ph), (0, pw)), constant_values=IGNORE)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))
