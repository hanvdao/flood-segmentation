"""Cut the full GEOID-Flood train/val splits into compact chip shards on a small disk.

    python scripts/prep_chips.py --dest data --out /kaggle/working/chips --part 0 --nparts 2

The raw tiles (~18 MB each, ~200 GB for the train split) never fit a free Kaggle disk at once, so
tiles are downloaded in chunks; from every tile we keep --train-chips (val: --val-chips) random
non-overlapping 256 px chips, write them to one shard per chunk and delete the tiles again.
Vietnam tiles are never prepped (they stay the OOD test set). Splitting the chunks over --nparts
sessions (chunk k goes to part k mod nparts) keeps each session's output under Kaggle's 20 GB and
lets sessions run in parallel. Shards already present in --out or under --skip-existing are skipped,
so an interrupted part can simply be run again. Needs only CPU.
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_subset import countries, fetch_metadata, tile_names  # noqa: E402

from floodseg.data.chips import shard_files, write_shard  # noqa: E402
from floodseg.data.geoid import GEOIDFlood, event_folder  # noqa: E402

LAYERS = ["s1grd", "s2l2a", "dem", "label"]


def tile_seed(name: str, seed: int) -> int:
    return int(hashlib.md5(f"{seed}:{name}".encode()).hexdigest()[:8], 16)


def download(getdata, dest, tiles, retries):
    cmd = [sys.executable, str(getdata), "--dest", str(dest), "--tree", "geoid-flood", "--layer", *LAYERS,
           "--tile", *tiles]
    for attempt in range(retries + 1):
        if subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode == 0:
            return True
        wait = 60 * 2 ** attempt
        print(f"  download failed (attempt {attempt + 1}), retrying in {wait}s", flush=True)
        time.sleep(wait)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data", type=Path, help="scratch dir for metadata and raw tiles")
    ap.add_argument("--out", default="chips", type=Path)
    ap.add_argument("--splits", nargs="*", default=["val", "train"])
    ap.add_argument("--train-chips", type=int, default=2)
    ap.add_argument("--val-chips", type=int, default=2)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=40)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-hours", type=float, default=11.0, help="stop cleanly before the session limit")
    ap.add_argument("--skip-existing", default=None, help="glob of shards from earlier sessions to skip")
    ap.add_argument("--tools", default="tools/geoid-flood")
    ap.add_argument("--limit-chunks", type=int, default=None, help="testing: stop after this many chunks")
    a = ap.parse_args()
    t_start = time.time()

    md = fetch_metadata(a.dest, "geoid-flood")
    cat = pd.read_parquet(md["tile_catalog.parquet"])
    cat["tile"], cat["country"] = tile_names(cat), countries(cat)
    if "is_valid" in cat.columns:
        cat = cat[cat["is_valid"].astype(bool)]
    vn = cat["country"].str.contains("Viet|VNM", case=False, regex=True)
    sub = a.dest / "subset"
    sub.mkdir(parents=True, exist_ok=True)
    (sub / "vietnam_tiles.txt").write_text("\n".join(sorted(cat.loc[vn, "tile"])) + "\n")
    csv = md["data_tiles_s256_st128.csv"]
    root = csv.parent
    meta = pd.read_csv(csv)
    getdata = Path(a.tools) / "scripts" / "get_data.py"
    if not getdata.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/links-ads/geoid-flood", a.tools], check=True)

    done = {Path(f).name for f in shard_files(a.out)}
    if a.skip_existing:
        done |= {Path(f).name for f in shard_files(a.skip_existing)}
    n_chunks_run = 0
    for split in a.splits:
        k_per_tile = a.train_chips if split == "train" else a.val_chips
        tiles = sorted(cat.loc[(cat["split"] == split) & ~vn, "tile"])
        chunks = [tiles[i:i + a.chunk] for i in range(0, len(tiles), a.chunk)]
        mine = [(k, c) for k, c in enumerate(chunks) if k % a.nparts == a.part]
        print(f"{split}: {len(tiles)} tiles, {len(chunks)} chunks, part {a.part}/{a.nparts} has {len(mine)}", flush=True)
        for k, chunk in mine:
            name = f"{split}_{k:04d}.npz"
            if name in done:
                continue
            if (time.time() - t_start) / 3600 > a.max_hours:
                print("time budget reached, stopping (run again with this output attached to continue)")
                return
            t0 = time.time()
            ok = download(getdata, a.dest, chunk, a.retries)
            lst = a.dest / "subset" / "_chunk.txt"
            lst.write_text("\n".join(chunk) + "\n")
            ds = GEOIDFlood(root, split, train=False, include_tiles=str(lst), metadata=meta)
            by_tile = {}
            for i, ((lid, x, y, size), _) in enumerate(ds.samples):
                if size == 256 and x % 256 == 0 and y % 256 == 0:
                    by_tile.setdefault(lid, []).append(i)
            chips = []
            for lid, idx in sorted(by_tile.items()):
                rng = np.random.default_rng(tile_seed(lid, a.seed))
                for i in sorted(rng.choice(idx, min(k_per_tile, len(idx)), replace=False)):
                    r = ds.raw(int(i))
                    if r["mask"] is not None and r["s1_post"] is not None:
                        chips.append(r)
            if chips:
                write_shard(a.out / name, chips)
            for d in {event_folder(t + "_label") for t in chunk}:
                shutil.rmtree(root / d, ignore_errors=True)
            n_chunks_run += 1
            mb = (a.out / name).stat().st_size / 1e6 if chips else 0
            print(f"  {name}: {len(by_tile)}/{len(chunk)} tiles on disk, {len(chips)} chips, {mb:.0f} MB, "
                  f"{time.time() - t0:.0f}s{'' if ok else ' (download incomplete)'}", flush=True)
            if a.limit_chunks and n_chunks_run >= a.limit_chunks:
                return
    out_mb = sum(f.stat().st_size for f in a.out.glob("*.npz")) / 1e9
    print(f"done: {len(list(a.out.glob('*.npz')))} shards, {out_mb:.1f} GB in {a.out}, "
          f"{(time.time() - t_start) / 3600:.1f} h")


if __name__ == "__main__":
    main()
