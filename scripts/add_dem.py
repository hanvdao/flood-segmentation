"""Add a Copernicus GLO-30 DEM to every Sen1Floods11 chip (public AWS bucket, no account),
resampled onto the chip's S1 grid: <root>/data/flood_events/HandLabeled/DEMHand/<chip>_DEM.tif

    python scripts/add_dem.py --root data/sen1floods11
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject, transform_bounds

URL = "https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif"


def tile_name(lat, lon):
    ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"


def dem_for(profile_like, bounds_4326):
    w, s, e, n = bounds_4326
    dst = np.full((profile_like["height"], profile_like["width"]), np.nan, np.float32)
    for lat in range(math.floor(s), math.floor(n) + 1):
        for lon in range(math.floor(w), math.floor(e) + 1):
            url = URL.format(n=tile_name(lat, lon))
            try:
                with rasterio.open(url) as src:
                    tmp = np.full_like(dst, np.nan)
                    reproject(rasterio.band(src, 1), tmp, dst_transform=profile_like["transform"],
                              dst_crs=profile_like["crs"], resampling=Resampling.bilinear, dst_nodata=np.nan)
                    dst = np.where(np.isnan(dst), tmp, dst)
            except rasterio.errors.RasterioIOError:
                pass  # ocean tiles do not exist
    return np.nan_to_num(dst, nan=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    H = Path(a.root) / "data/flood_events/HandLabeled"
    out = H / "DEMHand"; out.mkdir(exist_ok=True)
    chips = sorted(H.glob("S1Hand/*_S1Hand.tif"))
    for i, p in enumerate(chips):
        o = out / p.name.replace("_S1Hand.tif", "_DEM.tif")
        if o.exists():
            continue
        with rasterio.open(p) as src:
            prof = src.profile.copy()
            b = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        dem = dem_for(prof, b)
        prof.update(count=1, dtype="float32", nodata=None, compress="deflate")
        with rasterio.open(o, "w", **prof) as dst:
            dst.write(dem[None])
        if i % 50 == 0:
            print(f"{i}/{len(chips)}", file=sys.stderr)
    print(f"DEM written for {len(chips)} chips in {out}")


if __name__ == "__main__":
    main()
