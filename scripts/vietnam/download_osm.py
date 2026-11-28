"""Download drivable OSM roads for a Vietnam study area via the Overpass API (no account),
saved as GeoJSON LineStrings in the shape floodroute.graph expects.

    python scripts/vietnam/download_osm.py --aoi hanoi_yagi --out data/raw/vietnam/osm
OSM data (c) OpenStreetMap contributors, ODbL. Note this is today's road network; for a 2024
event, Overpass "[date:...]" can query the network as it was (add --date 2024-09-01T00:00:00Z).
"""
import argparse
import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from floodroute.vietnam import AOIS  # noqa: E402

URL = "https://overpass-api.de/api/interpreter"
HIGHWAYS = ("motorway|trunk|primary|secondary|tertiary|unclassified|residential|service|living_street|"
            "motorway_link|trunk_link|primary_link|secondary_link|tertiary_link|road")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aoi", required=True, choices=list(AOIS))
    ap.add_argument("--date", help="historic snapshot, e.g. 2024-09-01T00:00:00Z")
    ap.add_argument("--out", default="data/raw/vietnam/osm")
    a = ap.parse_args()
    w, s, e, n = AOIS[a.aoi]["bbox"]
    date = f'[date:"{a.date}"]' if a.date else ""
    q = f'[out:json][timeout:300]{date};way["highway"~"^({HIGHWAYS})$"]({s},{w},{n},{e});out geom tags;'
    r = requests.post(URL, data={"data": q}, timeout=400, headers={"User-Agent": "floodroute-research/0.1"})
    r.raise_for_status()
    feats = []
    for el in r.json()["elements"]:
        if el.get("type") != "way" or "geometry" not in el:
            continue
        tags = el.get("tags", {})
        feats.append({"type": "Feature",
                      "geometry": {"type": "LineString", "coordinates": [[p["lon"], p["lat"]] for p in el["geometry"]]},
                      "properties": {"id": f"way/{el['id']}", "highway": tags.get("highway"), "lanes": tags.get("lanes"),
                                     "bridge": tags.get("bridge"), "name": tags.get("name")}})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.aoi}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    print(f"{len(feats)} ways -> {out / (a.aoi + '.geojson')}")


if __name__ == "__main__":
    main()
