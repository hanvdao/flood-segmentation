"""Build a Vietnam flood test set in GEOID-Flood layout.

First check whether GEOID-Flood already contains the event (Typhoon Yagi = CEMS EMSR754):
    python -m floodseg.data.geoid --root data/geoid-flood --countries
If it does, use those tiles directly (config: include_events: [EMSR754]) and exclude them from
training. Use this script for events GEOID-Flood does not cover, or to add more Vietnam areas.

    python scripts/vietnam/build_testset.py --aoi hanoi_yagi \
        --reference data/reference/EMSR754_AOI01_observed_event_a.shp --out data/vietnam

Sources (no account needed): Sentinel-1 GRD and Sentinel-2 L2A from Microsoft Planetary
Computer, Copernicus GLO-30 DEM from AWS, JRC Global Surface Water occurrence from Planetary
Computer. GRD is used (not RTC) because PC's RTC needs an account and GEOID-Flood found GRD
slightly better. GRD scenes come in radar geometry with ground control points; they are warped
with those GCPs (no terrain correction: expect some geometric error in hilly areas).
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from floodseg.data.vietnam import AOIS, RES_DEG, make_label, write_geoid_layout  # noqa: E402

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


def grid(bbox):
    from rasterio.transform import from_origin

    w, s, e, n = bbox
    W, H = int(math.ceil((e - w) / RES_DEG)), int(math.ceil((n - s) / RES_DEG))
    return from_origin(w, n, RES_DEG, RES_DEG), (H, W)


def search(collection, bbox, dates, query=None):
    import planetary_computer
    import pystac_client

    cat = pystac_client.Client.open(STAC, modifier=planetary_computer.sign_inplace)
    return sorted(cat.search(collections=[collection], bbox=bbox, datetime=f"{dates[0]}/{dates[1]}",
                             query=query).item_collection(), key=lambda i: i.datetime)


def warp(href, transform, shape, gcps=True, resampling="bilinear"):
    import rasterio
    from rasterio.warp import Resampling, reproject

    dst = np.full(shape, np.nan, np.float32)
    with rasterio.open(href) as src:
        kw = {}
        g, gcrs = src.gcps
        if gcps and g:
            kw = {"gcps": g, "src_crs": gcrs}
        reproject(rasterio.band(src, 1), dst, dst_transform=transform, dst_crs="EPSG:4326", src_nodata=0,
                  dst_nodata=np.nan, resampling=getattr(Resampling, resampling), **kw)
    return dst


def s1_grd(bbox, dates, transform, shape, prefer_orbit=None):
    items = search("sentinel-1-grd", bbox, dates)
    if prefer_orbit:
        items = [i for i in items if i.properties.get("sat:relative_orbit") == prefer_orbit] or items
    if not items:
        raise SystemExit(f"no Sentinel-1 GRD scene in {dates}")
    for it in items:
        print(f"  S1 {it.datetime:%Y-%m-%d} rel_orbit={it.properties.get('sat:relative_orbit')} {it.id}")
    best = None
    for it in items[::-1]:  # latest first; mosaic until the bbox is covered
        bands = np.stack([warp(it.assets[b].href, transform, shape) for b in ("vv", "vh")])
        # PC GRD assets hold uncalibrated amplitude DNs. DN^2 / 1e6 is only a rough stand-in for
        # sigma0; before trusting results, compare the dB histogram with GEOID-Flood S1 chips, or
        # replace this with calibrated sigma0 (e.g. Copernicus Data Space / ESA SNAP).
        bands = (bands.astype(np.float64) ** 2 / 1e6).astype(np.float32)
        best = bands if best is None else np.where(np.isnan(best), bands, best)
        if not np.isnan(best[0]).any():
            break
    return best, items[-1].properties.get("sat:relative_orbit")


def s2_median(bbox, dates, transform, shape, max_cloud=60):
    items = search("sentinel-2-l2a", bbox, dates, query={"eo:cloud_cover": {"lt": max_cloud}})
    bands = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
    stack = []
    for it in items[:6]:
        scl = warp(it.assets["SCL"].href, transform, shape, resampling="nearest")
        clear = np.isin(scl, [4, 5, 6, 7, 11])  # vegetation, bare, water, unclassified, snow
        arr = np.stack([warp(it.assets[b].href, transform, shape) for b in bands])
        arr[:, ~clear] = np.nan
        stack.append(arr)
    if not stack:
        return None, 1.0
    med = np.nanmedian(np.stack(stack), 0)
    cloud = float(np.isnan(med[1]).mean())
    return np.nan_to_num(med, nan=0.0), cloud


def dem(transform, shape, bbox):
    import rasterio
    from rasterio.warp import Resampling, reproject

    out = np.full(shape, np.nan, np.float32)
    w, s, e, n = bbox
    for lat in range(math.floor(s), math.floor(n) + 1):
        for lon in range(math.floor(w), math.floor(e) + 1):
            name = f"Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM"
            with rasterio.open(f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif") as src:
                tmp = np.full(shape, np.nan, np.float32)
                reproject(rasterio.band(src, 1), tmp, dst_transform=transform, dst_crs="EPSG:4326",
                          resampling=Resampling.bilinear, dst_nodata=np.nan)
                out = np.where(np.isnan(out), tmp, out)
    return np.nan_to_num(out)


def gsw_occurrence(bbox, transform, shape):
    items = search("jrc-gsw", bbox, ("1984-01-01", "2030-01-01"))
    out = np.zeros(shape, np.float32)
    for it in items:
        if "occurrence" in it.assets:
            o = warp(it.assets["occurrence"].href, transform, shape, gcps=False, resampling="nearest")
            out = np.where(np.isnan(o), out, np.maximum(out, o))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aoi", required=True, choices=list(AOIS))
    ap.add_argument("--reference", required=True, help="flood extent: vector (shp/gpkg/geojson) or GeoTIFF")
    ap.add_argument("--coverage", help="optional polygon of the area the reference map analysed; outside -> ignore")
    ap.add_argument("--out", default="data/vietnam")
    a = ap.parse_args()
    cfg = AOIS[a.aoi]
    transform, shape = grid(cfg["bbox"])
    print(f"{a.aoi}: grid {shape} at ~10 m")
    post, orbit = s1_grd(cfg["bbox"], cfg["post"], transform, shape)
    pre, _ = s1_grd(cfg["bbox"], cfg["pre"], transform, shape, prefer_orbit=orbit)  # same geometry if possible
    s2, cloud = s2_median(cfg["bbox"], cfg["pre"], transform, shape)
    print(f"  S2 pre-event median: {'none' if s2 is None else f'{cloud:.0%} still cloudy'}")
    d = dem(transform, shape, cfg["bbox"])
    occ = gsw_occurrence(cfg["bbox"], transform, shape)

    from floodseg.data.vietnam import rasterize_reference

    flood = rasterize_reference(a.reference, transform, shape)
    valid = ~np.isnan(post[0])
    if a.coverage:
        valid &= rasterize_reference(a.coverage, transform, shape)
    label = make_label(flood, occ, valid)
    layers = {"s1grd_post": np.nan_to_num(post), "s1grd_pre": np.nan_to_num(pre), "dem": d[None]}
    if s2 is not None:
        layers["s2l2a_pre"] = s2
    n = write_geoid_layout(Path(a.out), a.aoi, transform, "EPSG:4326", layers, label)
    print(f"wrote {n} chips to {a.out}; flooded pixels {(label == 2).mean():.1%}, permanent {(label == 1).mean():.1%}")


if __name__ == "__main__":
    main()
