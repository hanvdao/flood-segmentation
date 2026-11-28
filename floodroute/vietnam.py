"""Vietnam evaluation: study areas, Sentinel-1 flood probability over a scene, Otsu baseline,
and ground-truth road flooding from a reference flood-extent map.

Study areas (lon_min, lat_min, lon_max, lat_max). Dates are search windows; check the
Sentinel-1 acquisitions actually available with scripts/vietnam/download_sentinel.py --list.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data.s1floods import normalise_s1_db
from .uncertainty import sample_probs

AOIS = {
    # Typhoon Yagi (landfall 7 Sep 2024): Red River flooding in Hanoi peaked around 10-12 Sep 2024
    "hanoi_yagi": {"bbox": (105.75, 20.95, 105.95, 21.12),
                   "pre": ("2024-08-01", "2024-08-31"), "post": ("2024-09-08", "2024-09-16")},
    # Thai Nguyen city (Cau river), heavily flooded 9-11 Sep 2024
    "thainguyen_yagi": {"bbox": (105.78, 21.53, 105.90, 21.64),
                        "pre": ("2024-08-01", "2024-08-31"), "post": ("2024-09-08", "2024-09-16")},
    # Ho Chi Minh City core districts; pair with dated IRD flood observations (doi:10.23708/8Y16HU)
    "hcmc": {"bbox": (106.60, 10.70, 106.82, 10.88),
             "pre": ("2024-01-01", "2024-03-31"), "post": ("2024-09-01", "2024-11-30")},
}


def otsu_threshold(x: np.ndarray, bins: int = 256) -> float:
    x = x[np.isfinite(x)]
    hist, edges = np.histogram(x, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist); w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(centers[np.argmax(between)])


def otsu_water(vv_db: np.ndarray) -> tuple[np.ndarray, float]:
    """Baseline (cf. Tran et al. 2022): water where VV backscatter (dB) is below Otsu's threshold."""
    t = otsu_threshold(vv_db)
    return (vv_db < t), t


@torch.no_grad()
def predict_scene(models, cfg, vv_vh_db: np.ndarray, mc: int = 20, window: int = 512, overlap: int = 64,
                  temperature: float = 1.0, device: str = "cpu") -> np.ndarray:
    """Sliding-window P(water) samples (S, H, W) over a Sentinel-1 scene (2, H, W) in dB."""
    x = normalise_s1_db(vv_vh_db)
    _, H, W = x.shape
    S = len(models) * mc
    acc = np.zeros((S, H, W), np.float32)
    cnt = np.zeros((H, W), np.float32)
    step = window - overlap
    for r in range(0, max(1, H - overlap), step):
        for c in range(0, max(1, W - overlap), step):
            r1, c1 = min(r + window, H), min(c + window, W)
            r0, c0 = max(0, r1 - window), max(0, c1 - window)
            tile = x[:, r0:r1, c0:c1]
            ph, pw = (-tile.shape[1]) % 32, (-tile.shape[2]) % 32
            t = torch.from_numpy(np.pad(tile, ((0, 0), (0, ph), (0, pw))))[None].to(device)
            p = sample_probs(models, t, cfg["model"]["head_classes"], 0, mc, temperature)[:, 0, 1]
            acc[:, r0:r1, c0:c1] += p[:, : r1 - r0, : c1 - c0].cpu().numpy()
            cnt[r0:r1, c0:c1] += 1
    return acc / np.maximum(cnt, 1)


def reference_mask(path: str | Path, like_transform, like_shape, crs="EPSG:4326") -> np.ndarray:
    """Load a reference flood extent (GeoTIFF or vector: GeoJSON/Shapefile/GPKG, e.g. UNOSAT or
    Copernicus EMS delineations for Typhoon Yagi) onto the prediction grid as a boolean mask."""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import rasterio
        from rasterio.warp import Resampling, reproject

        dst = np.zeros(like_shape, np.uint8)
        with rasterio.open(path) as src:
            reproject(rasterio.band(src, 1), dst, dst_transform=like_transform, dst_crs=crs,
                      resampling=Resampling.nearest)
        return dst > 0
    import geopandas as gpd
    from rasterio.features import rasterize

    gdf = gpd.read_file(path).to_crs(crs)
    return rasterize([(g, 1) for g in gdf.geometry if g is not None], out_shape=like_shape,
                     transform=like_transform, fill=0, dtype="uint8") > 0
