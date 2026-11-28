"""Vietnam out-of-distribution test set, written in the GEOID-Flood layout so the same loader
reads it (floodseg.data.geoid.GEOIDFlood with split="test", domain="vietnam_<aoi>").

Inputs per study area: Sentinel-1 RTC pre/post (VV, VH, linear), Sentinel-2 L2A pre-event
median, Copernicus GLO-30 DEM, JRC Global Surface Water occurrence (permanent water) and a
reference flood extent (e.g. UNOSAT / Copernicus EMS / Sentinel Asia delineation for Typhoon
Yagi, Sept 2024). scripts/vietnam/build_testset.py downloads the imagery; this module grids
and writes it.

Label: 2 where the reference says flooded and JRC occurrence < 75 %, 1 where occurrence >= 75 %,
0 elsewhere inside the reference map's coverage, 255 outside coverage or where S1 has no data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

AOIS = {
    # Typhoon Yagi landfall 7 Sep 2024; Red River peak in Hanoi around 10-12 Sep 2024
    "hanoi_yagi": {"bbox": (105.75, 20.95, 105.95, 21.12), "pre": ("2024-08-01", "2024-08-31"),
                   "post": ("2024-09-08", "2024-09-16")},
    # Thai Nguyen city (Cau river), flooded 9-11 Sep 2024
    "thainguyen_yagi": {"bbox": (105.78, 21.53, 105.90, 21.64), "pre": ("2024-08-01", "2024-08-31"),
                        "post": ("2024-09-08", "2024-09-16")},
    # Yen Bai / Thao river, Yagi floods 9-10 Sep 2024
    "yenbai_yagi": {"bbox": (104.82, 21.65, 104.95, 21.78), "pre": ("2024-08-01", "2024-08-31"),
                    "post": ("2024-09-08", "2024-09-16")},
    # Central Vietnam (Hue / Quang Tri), recurring Oct-Nov floods; pick the event matching your reference map
    "hue_central": {"bbox": (107.45, 16.35, 107.70, 16.55), "pre": ("2020-09-01", "2020-09-30"),
                    "post": ("2020-10-08", "2020-10-22")},
}
RES_DEG = 0.0000898  # ~10 m


def rasterize_reference(path, transform, shape, crs="EPSG:4326") -> np.ndarray:
    """Flood extent (vector: shp/gpkg/geojson, or GeoTIFF with flood > 0) -> boolean mask on the grid."""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import rasterio
        from rasterio.warp import Resampling, reproject

        dst = np.zeros(shape, np.uint8)
        with rasterio.open(path) as src:
            reproject(rasterio.band(src, 1), dst, dst_transform=transform, dst_crs=crs, resampling=Resampling.nearest)
        return dst > 0
    import geopandas as gpd
    from rasterio.features import rasterize

    gdf = gpd.read_file(path).to_crs(crs)
    geoms = [(g, 1) for g in gdf.geometry if g is not None and not g.is_empty]
    return rasterize(geoms, out_shape=shape, transform=transform, fill=0, dtype="uint8") > 0 if geoms else np.zeros(shape, bool)


def make_label(flood_ref: np.ndarray, gsw_occurrence: np.ndarray | None, valid: np.ndarray,
               perm_threshold: float = 75.0) -> np.ndarray:
    lab = np.zeros(flood_ref.shape, np.uint8)
    perm = gsw_occurrence >= perm_threshold if gsw_occurrence is not None else np.zeros_like(flood_ref, bool)
    lab[flood_ref & ~perm] = 2
    lab[perm] = 1
    lab[~valid] = 255
    return lab


def write_geoid_layout(out_root: Path, aoi: str, transform, crs: str, layers: dict[str, np.ndarray],
                       label: np.ndarray, tile: int = 1024, chip: int = 256, split: str = "test") -> int:
    """layers: {"s1rtc_pre": (2,H,W) linear, "s1rtc_post": ..., "s2l2a_pre": (12,H,W) x10000,
    "dem": (1,H,W) m}. Also writes s1grd_* copies of the S1 layers so a model trained on GRD
    can be pointed at them (they are RTC; note this as a radiometric shift).
    Appends rows to <out_root>/data_tiles_s256_st128.csv. Returns number of chips written."""
    import pandas as pd
    import rasterio
    from rasterio.windows import Window, transform as win_transform

    out_root = Path(out_root)
    H, W = label.shape
    rows, n = [], 0
    for ti, r0 in enumerate(range(0, H, tile)):
        for tj, c0 in enumerate(range(0, W, tile)):
            h, w = min(tile, H - r0), min(tile, W - c0)
            lab = label[r0:r0 + h, c0:c0 + w]
            if (lab != 255).mean() < 0.05:
                continue
            ev = f"VN{aoi.upper()}-{ti}"
            label_id = f"{ev}-{tj}_label"
            folder = out_root / ev
            tr = win_transform(Window(c0, r0, w, h), transform)

            def save(sub, name, arr, dtype):
                p = folder / sub / f"{name}.tif"
                p.parent.mkdir(parents=True, exist_ok=True)
                with rasterio.open(p, "w", driver="GTiff", height=h, width=w, count=arr.shape[0], dtype=dtype,
                                   crs=crs, transform=tr, compress="deflate") as dst:
                    dst.write(arr.astype(dtype))

            save("label", label_id, lab[None], "uint8")
            tile_ids = {}
            for key, arr in layers.items():
                mod, _, t = key.partition("_")
                tid = f"{ev}-{tj}_{mod}_{t or 'static'}"
                save(mod, tid, arr[:, r0:r0 + h, c0:c0 + w], "float32")
                tile_ids[(mod, t or None)] = tid
                if mod == "s1rtc":
                    gid = tid.replace("s1rtc", "s1grd")
                    save("s1grd", gid, arr[:, r0:r0 + h, c0:c0 + w], "float32")
                    tile_ids[("s1grd", t)] = gid
            for y in range(0, h - chip + 1, chip):
                for x in range(0, w - chip + 1, chip):
                    sub = lab[y:y + chip, x:x + chip]
                    valid = float((sub != 255).mean())
                    if valid < 0.05:
                        continue
                    n += 1
                    for (mod, t), tid in tile_ids.items():
                        rows.append({"label_id": label_id, "tile_id": tid, "modality": mod, "image_time": t,
                                     "x": x, "y": y, "size": chip, "split": split, "cloud_cover": 0.0,
                                     "positive_proportion": float((sub == 2).sum() / max(1, (sub != 255).sum())),
                                     "valid_proportion": valid})
    md = out_root / "data_tiles_s256_st128.csv"
    df = pd.DataFrame(rows)
    if md.exists():
        df = pd.concat([pd.read_csv(md), df], ignore_index=True)
    df.to_csv(md, index=False)
    return n
