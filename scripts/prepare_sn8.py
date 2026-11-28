"""Warp post-event images onto the pre-event grid and rasterise labels for every SN8 tile.

    python scripts/prepare_sn8.py --raw data/raw/sn8 --out data/prepared/sn8 [--format npy|npz]
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from floodroute.data.sn8 import prepare_tile, read_mapping  # noqa: E402


def _one(args):
    rec, out, fmt = args
    try:
        return prepare_tile(rec, out, fmt), None
    except Exception as e:  # keep going, report at the end
        return None, f"{rec.tile}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--aois", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--format", choices=["npz", "npy"], default="npy",
                    help="npy: uncompressed + memory-mapped, fast random crops (default); npz: ~3x smaller")
    a = ap.parse_args()
    raw = Path(a.raw)
    aois = a.aois or sorted(p.name for p in raw.iterdir() if p.is_dir())
    for aoi in aois:
        recs = [r for r in read_mapping(raw / aoi) if r.pre.exists()]
        out = Path(a.out) / aoi
        todo = [(r, out, a.format) for r in recs if not (out / f"{r.aoi}__{r.tile}.{a.format}").exists()]
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(_one, todo))
        errs = [e for _, e in res if e]
        print(f"{aoi}: {len(recs)} tiles, {len(todo) - len(errs)} newly prepared, {len(errs)} errors")
        for e in errs[:10]:
            print("  ", e)


if __name__ == "__main__":
    main()
