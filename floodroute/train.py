"""Train a segmentation model from a YAML config.

    python -m floodroute.train --config configs/sn8_baseline.yaml --seed 0
    python -m floodroute.train --config configs/sn8_baseline.yaml --seed 1   # ensemble member 2
    python -m floodroute.train --config configs/s1floods_baseline.yaml

Checkpoints go to <out_dir>/<run_name>_seed<k>/{last,best}.pt with a metrics.csv log.
Re-running the same command resumes from last.pt (useful when a Colab session disconnects).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .metrics import confusion, iou_f1
from .models.unet import build_model, split_heads


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for ov in overrides or []:  # key.sub=value
        k, v = ov.split("=", 1)
        d = cfg
        *parents, last = k.split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[last] = yaml.safe_load(v)
    return cfg


def sn8_split(cfg: dict):
    """Same train/val split for training, prediction and routing (fixed by data.split_seed)."""
    from .data.sn8 import split_tiles, tile_files

    files = []
    for aoi in cfg["data"]["train_aois"]:
        files += tile_files(Path(cfg["data"]["prepared_dir"]) / aoi)
    if not files:
        raise FileNotFoundError(f"No prepared tiles under {cfg['data']['prepared_dir']}; run scripts/prepare_sn8.py")
    return split_tiles(files, cfg["data"].get("val_frac", 0.15), cfg["data"].get("split_seed", 0),
                       cfg["data"].get("split_block", 4))


def build_datasets(cfg: dict, seed: int):
    task = cfg["task"]
    if task == "sn8":
        from .data.sn8 import SN8Dataset

        tr, va = sn8_split(cfg)
        return (SN8Dataset(tr, crop=cfg["data"]["crop"], train=True, samples_per_tile=cfg["data"].get("samples_per_tile", 4)),
                SN8Dataset(va, train=False))
    if task == "s1floods":
        from .data.s1floods import Sen1FloodsDataset, read_split

        root = Path(cfg["data"]["root"])
        return (Sen1FloodsDataset(read_split(root, "train"), crop=cfg["data"]["crop"], train=True),
                Sen1FloodsDataset(read_split(root, "val"), train=False))
    raise ValueError(task)


def loss_fn(logits, target, head_classes, class_weights):
    total = 0.0
    for h, lg in enumerate(split_heads(logits, head_classes)):
        w = torch.tensor(class_weights[h], device=lg.device, dtype=torch.float32) if class_weights else None
        total = total + F.cross_entropy(lg.float(), target[:, h], weight=w, ignore_index=255)
    return total


@torch.no_grad()
def validate(model, loader, head_classes, device):
    model.eval()
    cms = [np.zeros((c, c), dtype=np.int64) for c in head_classes]
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        for h, lg in enumerate(split_heads(model(x), head_classes)):
            cms[h] += confusion(lg.argmax(1), y[:, h], head_classes[h])
    return [iou_f1(cm) for cm in cms]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], help="override config, e.g. train.epochs=2")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    run_dir = Path(cfg["out_dir"]) / f"{cfg['run_name']}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg))

    m = cfg["model"]
    model = build_model(m["backbone"], m["in_channels"], m["head_classes"], m.get("dropout", 0.2),
                        m.get("pretrained", True), m.get("width", 32)).to(device)
    t = cfg["train"]
    train_ds, val_ds = build_datasets(cfg, args.seed)
    nw = t.get("num_workers", min(4, os.cpu_count() or 1))
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=t["batch_size"], shuffle=True, num_workers=nw,
                                           drop_last=len(train_ds) > t["batch_size"], pin_memory=device == "cuda")
    val_dl = torch.utils.data.DataLoader(val_ds, batch_size=1, num_workers=nw)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t.get("weight_decay", 1e-4))
    steps = t["epochs"] * max(1, len(train_dl))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=t["lr"], total_steps=steps, pct_start=0.05)
    use_amp = device == "cuda" and t.get("amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best = 0, -1.0
    if (run_dir / "last.pt").exists():
        ck = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        print(f"Resumed from epoch {start_epoch}")

    log_path = run_dir / "metrics.csv"
    sel = t.get("select_metric", [0, 2])  # [head, class] whose val IoU picks best.pt (flooded road)
    for epoch in range(start_epoch, t["epochs"]):
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for i, (x, y) in enumerate(train_dl):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(x)
            loss = loss_fn(logits, y, m["head_classes"], t.get("class_weights"))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            run_loss += loss.item(); n += 1
            if t.get("max_steps_per_epoch") and i + 1 >= t["max_steps_per_epoch"]:
                break
        res = validate(model, val_dl, m["head_classes"], device) if len(val_ds) else None
        score = res[sel[0]]["iou"][sel[1]] if res else 0.0
        score = 0.0 if score != score else score  # NaN when the class is absent
        row = {"epoch": epoch, "train_loss": run_loss / max(n, 1), "val_score": score, "secs": time.time() - t0,
               "val": json.dumps(res)}
        new = not log_path.exists()
        with open(log_path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row)); new and w.writeheader(); w.writerow(row)
        print(f"epoch {epoch} loss {row['train_loss']:.4f} val_iou[{sel}] {score:.4f} ({row['secs']:.0f}s)")
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "epoch": epoch, "best": max(best, score), "cfg": cfg, "seed": args.seed}
        torch.save(ck, run_dir / "last.pt")
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "seed": args.seed}, run_dir / "best.pt")
    print(f"done; best val score {best:.4f}; checkpoints in {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
