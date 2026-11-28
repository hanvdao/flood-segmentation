"""Find and download Sentinel-1 RTC (VV, VH) and optionally Sentinel-2 L2A scenes for a Vietnam
study area from Microsoft Planetary Computer (free, no account needed for reading).

    python scripts/vietnam/download_sentinel.py --aoi hanoi_yagi --list            # see what exists
    python scripts/vietnam/download_sentinel.py --aoi hanoi_yagi --phase post      # download best match
    python scripts/vietnam/download_sentinel.py --aoi hanoi_yagi --phase pre --s2  # also Sentinel-2

Output: data/raw/vietnam/s1/<aoi>_<phase>_<date>.tif  (2 bands, VV and VH in dB, EPSG:4326, ~10 m)
Note: Sen1Floods11 was built on GRD sigma0; RTC gamma0 is terrain-flattened, so expect a small
radiometric shift. Report it as a domain-shift caveat or normalise per scene.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from floodroute.vietnam import AOIS  # noqa: E402

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
RES_DEG = 0.0000898  # ~10 m at the equator


def search(collection, bbox, dates, query=None):
    import planetary_computer
    import pystac_client

    cat = pystac_client.Client.open(STAC, modifier=planetary_computer.sign_inplace)
    items = cat.search(collections=[collection], bbox=bbox, datetime=f"{dates[0]}/{dates[1]}", query=query).item_collection()
    return sorted(items, key=lambda it: it.datetime)


def read_band(href, bbox):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT

    w, s, e, n = bbox
    width, height = int(np.ceil((e - w) / RES_DEG)), int(np.ceil((n - s) / RES_DEG))
    transform = from_origin(w, n, RES_DEG, RES_DEG)
    with rasterio.open(href) as src, WarpedVRT(src, crs="EPSG:4326", transform=transform, width=width,
                                               height=height, resampling=Resampling.bilinear) as vrt:
        return vrt.read(1).astype(np.float32), transform


def save(path, bands, transform, desc):
    import rasterio

    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=bands.shape[1], width=bands.shape[2], count=bands.shape[0],
                       dtype="float32", crs="EPSG:4326", transform=transform, compress="deflate") as dst:
        dst.write(bands)
        for i, d in enumerate(desc, 1):
            dst.set_band_description(i, d)
    print("wrote", path)


def coverage(item, bbox):
    from shapely.geometry import box, shape

    a = box(*bbox)
    return shape(item.geometry).intersection(a).area / a.area


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aoi", required=True, choices=list(AOIS))
    ap.add_argument("--phase", choices=["pre", "post"], default="post")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--s2", action="store_true", help="also fetch the least cloudy Sentinel-2 L2A scene")
    ap.add_argument("--out", default="data/raw/vietnam")
    a = ap.parse_args()
    cfg = AOIS[a.aoi]
    bbox, dates = cfg["bbox"], cfg[a.phase]
    items = [it for it in search("sentinel-1-rtc", bbox, dates) if coverage(it, bbox) > 0.5]
    for it in items:
        print(f"S1 {it.datetime:%Y-%m-%d %H:%M} orbit={it.properties.get('sat:orbit_state')} "
              f"rel_orbit={it.properties.get('sat:relative_orbit')} cover={coverage(it, bbox):.2f} {it.id}")
    if a.list:
        return
    if not items:
        sys.exit("no Sentinel-1 RTC scene covers this AOI in the window; widen the dates in floodroute/vietnam.py")
    it = max(items, key=lambda i: (coverage(i, bbox), i.datetime)) if a.phase == "post" else items[-1]
    bands = []
    for b in ("vv", "vh"):
        arr, tr = read_band(it.assets[b].href, bbox)
        bands.append(10 * np.log10(np.clip(arr, 1e-5, None)))  # linear gamma0 -> dB
    save(Path(a.out) / "s1" / f"{a.aoi}_{a.phase}_{it.datetime:%Y%m%d}.tif", np.stack(bands), tr, ["VV_dB", "VH_dB"])
    if a.s2:
        s2 = search("sentinel-2-l2a", bbox, dates, query={"eo:cloud_cover": {"lt": 60}})
        if not s2:
            print("no Sentinel-2 scene under 60% cloud in the window (common in the monsoon)")
            return
        best = min(s2, key=lambda i: i.properties["eo:cloud_cover"])
        arrs = [read_band(best.assets[b].href, bbox)[0] for b in ("B04", "B03", "B02", "B08", "B11", "SCL")]
        save(Path(a.out) / "s2" / f"{a.aoi}_{a.phase}_{best.datetime:%Y%m%d}.tif", np.stack(arrs), tr,
             ["B04", "B03", "B02", "B08", "B11", "SCL"])


if __name__ == "__main__":
    main()
