"""Pick and download a budget-sized subset of GEOID-Flood, tile by tile (HTTP range requests,
no whole shards), so the study fits a free Kaggle/Colab disk or a small cloud volume.

    python scripts/make_subset.py --dest data --train 800 --val 150 --test 350 --heldout 200 --download
    python scripts/make_subset.py --dest data --train 800 --dry-run        # just print the selection

Selection: tiles are spread over as many events as possible (round-robin over events, at most
--per-event tiles each), preferring tiles with fewer invalid pixels. Every tile from Vietnam
(countries column) is always kept, whatever its split, and listed in vietnam_tiles.txt so it
can be excluded from training and used as the Vietnam test set.
Writes <dest>/subset/{train,val,test,heldout,vietnam}_tiles.txt.
Needs: pip install huggingface_hub pandas pyarrow ; the authors' get_data.py (cloned by
scripts/download_geoid.sh into tools/geoid-flood).
"""
import argparse
import re
import subprocess
import time
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO, REVISION = "links-ads/geoid-flood", "v1.1"
TILE_RE = re.compile(r"^(EMSR\d+-\d+-\d+)")
LAYERS = ["s1grd", "s2l2a", "dem", "label", "cloudmask", "validity"]


def fetch_metadata(dest: Path, tree: str):
    from huggingface_hub import hf_hub_download

    out = {}
    for name in ("tile_catalog.parquet", "data_tiles_s256_st128.csv"):
        p = dest / tree / name
        if not p.exists():
            hf_hub_download(REPO, f"{tree}/{name}", repo_type="dataset", revision=REVISION, local_dir=dest)
        out[name] = p
    return out


def _is_text(col: pd.Series) -> bool:
    v = col.dropna()
    return len(v) > 0 and isinstance(v.iloc[0], str)


def tile_names(cat: pd.DataFrame) -> pd.Series:
    """Tile id as get_data.py --tile and the file names use it, e.g. EMSR720-4-1.
    v1.1 catalog: the id is event_id-tile_id-bbox_id (checked on Kaggle: all 10,935 catalog tiles match
    the label_id values of data_tiles_s256_st128.csv in this order, only 1,426 in the other order)."""
    if {"event_id", "bbox_id", "tile_id"} <= set(cat.columns):
        return cat["event_id"].astype(str) + "-" + cat["tile_id"].astype(str) + "-" + cat["bbox_id"].astype(str)
    for c in cat.columns:  # older layouts: a text column that already holds the full id
        if _is_text(cat[c]):
            m = cat[c].str.extract(TILE_RE)[0]
            if m.notna().mean() > 0.9:
                return m
    print(cat.dtypes.to_string())
    raise SystemExit(f"could not find a tile-id column in tile_catalog.parquet: {list(cat.columns)}")


def countries(cat: pd.DataFrame) -> pd.Series:
    col = "countries" if "countries" in cat.columns else next((c for c in cat.columns if "countr" in c.lower()), None)
    if col is None:
        return pd.Series([""] * len(cat), index=cat.index)
    return cat[col].map(lambda v: ",".join(map(str, v)) if isinstance(v, (list, np.ndarray)) else str(v))


def spread(df: pd.DataFrame, n: int, per_event: int, rng) -> list[str]:
    if n <= 0 or df.empty:
        return []
    df = df.sample(frac=1, random_state=int(rng.integers(1 << 31)))
    if "invalid_pixel_frac" in df.columns:
        df = df.sort_values("invalid_pixel_frac", kind="stable")
    by_event = {e: list(g["tile"]) for e, g in df.groupby("event", sort=False)}
    events = list(by_event)
    rng.shuffle(events)
    picked, depth = [], 0
    while len(picked) < n and depth < per_event:
        for e in events:
            if depth < len(by_event[e]):
                picked.append(by_event[e][depth])
                if len(picked) >= n:
                    break
        depth += 1
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data", type=Path)
    ap.add_argument("--train", type=int, default=800)
    ap.add_argument("--val", type=int, default=150)
    ap.add_argument("--test", type=int, default=350)
    ap.add_argument("--heldout", type=int, default=200)
    ap.add_argument("--per-event", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", nargs="*", default=LAYERS)
    ap.add_argument("--tools", default="tools/geoid-flood")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--only", nargs="*", default=None,
                    help="download only these lists, e.g. --only val test vietnam heldout (evaluation session)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--retries", type=int, default=4, help="retries per failed chunk (exponential backoff)")
    ap.add_argument("--chunk", type=int, default=40, help="tiles per get_data.py call")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    sub = a.dest / "subset"
    sub.mkdir(parents=True, exist_ok=True)

    lists = {}
    cat = pd.read_parquet(fetch_metadata(a.dest, "geoid-flood")["tile_catalog.parquet"])
    cat["tile"], cat["country"] = tile_names(cat), countries(cat)
    cat["event"] = cat["tile"].str.split("-").str[0]
    if "is_valid" in cat.columns:
        cat = cat[cat["is_valid"].astype(bool)]
    vn = cat["country"].str.contains("Viet|VNM", case=False, regex=True)
    lists["vietnam"] = sorted(cat.loc[vn, "tile"])
    rest = cat[~vn]
    for split in ("train", "val", "test"):
        lists[split] = spread(rest[rest["split"] == split], getattr(a, split), a.per_event, rng)
    try:
        hcat = pd.read_parquet(fetch_metadata(a.dest, "geoid-flood-heldout")["tile_catalog.parquet"])
        hcat["tile"] = tile_names(hcat)
        hcat["event"] = hcat["tile"].str.split("-").str[0]
        lists["heldout"] = spread(hcat, a.heldout, a.per_event, rng)
    except Exception as e:  # noqa: BLE001
        print("held-out metadata unavailable:", e)
        lists["heldout"] = []

    for k, v in lists.items():
        (sub / f"{k}_tiles.txt").write_text("\n".join(v) + "\n")
        ev = {t.split("-")[0] for t in v}
        print(f"{k:8s} {len(v):5d} tiles from {len(ev):4d} events")
    if lists["vietnam"]:
        print("Vietnam events:", sorted({t.split('-')[0] for t in lists['vietnam']}),
              "-> set exclude_events for training and include_events for the Vietnam test in the config")
    else:
        print("No Vietnam tiles in GEOID-Flood: build the Vietnam test set with scripts/vietnam/build_testset.py")
    if a.dry_run or not a.download:
        return
    getdata = Path(a.tools) / "scripts" / "get_data.py"
    if not getdata.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/links-ads/geoid-flood", a.tools], check=True)
    failed = []
    for tree, keys in (("geoid-flood", ["train", "val", "test", "vietnam"]), ("geoid-flood-heldout", ["heldout"])):
        keys = [k for k in keys if a.only is None or k in a.only]
        tiles = sorted({t for k in keys for t in lists[k]})
        if not tiles:
            continue
        for i in range(0, len(tiles), a.chunk):
            chunk = tiles[i:i + a.chunk]
            cmd = [sys.executable, str(getdata), "--dest", str(a.dest), "--tree", tree, "--layer", *a.layers,
                   "--tile", *chunk]
            print(f"[{tree}] tiles {i + 1}-{i + len(chunk)} of {len(tiles)}", flush=True)
            # Hugging Face rate-limits (HTTP 429) unauthenticated bursts; get_data.py skips files
            # already on disk, so re-running a chunk only fetches what failed. Never abort the run.
            for attempt in range(a.retries + 1):
                if subprocess.run(cmd).returncode == 0:
                    break
                wait = 60 * 2 ** attempt
                print(f"  chunk failed (attempt {attempt + 1}), retrying in {wait}s", flush=True)
                time.sleep(wait)
            else:
                failed.append((tree, i + 1))
    if failed:
        print(f"WARNING: {len(failed)} chunks still incomplete after retries: {failed}. Re-run --download to resume.")
    print("done. Disk used:", subprocess.run(["du", "-sh", str(a.dest)], capture_output=True, text=True).stdout.strip())


if __name__ == "__main__":
    main()
