"""Print the schema of GEOID-Flood metadata (tile_catalog.parquet, chip CSV) so loaders can be checked.

    python scripts/inspect_geoid.py --root data/geoid-flood
"""
import argparse
from pathlib import Path

import pandas as pd


def short(v, n=70):
    if isinstance(v, (bytes, bytearray)):
        return f"<{len(v)} bytes>"
    return str(v)[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/geoid-flood")
    a = ap.parse_args()
    root = Path(a.root)
    cat = pd.read_parquet(root / "tile_catalog.parquet")
    print(f"tile_catalog.parquet: {len(cat)} rows")
    for c in cat.columns:
        print(f"  {c:28s} {str(cat[c].dtype):10s} " + " | ".join(short(v) for v in cat[c].head(3)))
    md = pd.read_csv(root / "data_tiles_s256_st128.csv", nrows=5)
    print("\ndata_tiles_s256_st128.csv:")
    for c in md.columns:
        print(f"  {c:28s} " + " | ".join(short(v) for v in md[c].head(3)))
    txt = cat.apply(lambda r: " ".join(short(v, 200) for v in r), axis=1)
    vn = cat[txt.str.contains("Viet", case=False)]
    print(f"\nrows mentioning Viet: {len(vn)}")
    print(vn.head(5).apply(lambda col: col.map(short)).to_string())


if __name__ == "__main__":
    main()
