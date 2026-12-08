"""Train a fusion model from a YAML config.

    python -m floodseg.train --config configs/geoid_mid_fusion.yaml --seed 0
    python -m floodseg.train --config configs/geoid_mid_fusion.yaml --seed 1    # ensemble member
    python -m floodseg.train --config configs/smoke.yaml --set train.epochs=1   # overrides

Checkpoints: <out_dir>/<run_name>_seed<k>/{last,best}.pt plus metrics.csv. Re-running the same
command resumes from last.pt (cloud machines get pre-empted; Colab disconnects).
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .data.common import MODALITIES, collate, set_s2_stats
from .data.registry import build_many
from .models.fusion import build_model, modality_dropout
from .uncertainty import PixelAccumulator, scores_from_samples


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_config(path, overrides=()):
    cfg = yaml.safe_load(Path(path).read_text())
    for ov in overrides:
        k, v = ov.split("=", 1)
        d = cfg
        *parents, last = k.split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[last] = yaml.safe_load(v)
    return cfg


def to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def loader(ds, bs, shuffle, nw, device):
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=nw, collate_fn=collate,
                                       drop_last=shuffle and len(ds) > bs, pin_memory=device == "cuda",
                                       persistent_workers=nw > 0)


@torch.no_grad()
def validate(model, dl, device, n_classes, max_batches=None):
    model.eval()
    acc = PixelAccumulator(n_classes, max_pixels=200_000)
    for i, b in enumerate(dl):
        b = to_device(b, device)
        acc.add(scores_from_samples(torch.softmax(model(b), 1)[None]), b["mask"])
        if max_batches and i + 1 >= max_batches:
            break
    return acc.result()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = Path(cfg["out_dir"]) / f"{cfg['run_name']}_seed{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))

    if cfg["data"].get("s2_stats"):
        set_s2_stats(**cfg["data"]["s2_stats"])
    t, m = cfg["train"], cfg["model"]
    model = build_model(cfg).to(device)
    nw = t.get("num_workers", min(8, os.cpu_count() or 1))
    train_dl = loader(build_many(cfg["data"]["train"], True, cfg["data"].get("crop", 256)), t["batch_size"], True, nw, device)
    val_dl = loader(build_many(cfg["data"]["val"], False), t.get("val_batch_size", t["batch_size"]), False, nw, device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t.get("weight_decay", 1e-2))
    steps_per_epoch = min(len(train_dl), t.get("max_steps_per_epoch") or len(train_dl))
    total_steps = max(2, t["epochs"] * max(1, steps_per_epoch))
    # warm-up must span >= 2 steps, otherwise OneCycleLR divides by zero on short smoke runs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=t["lr"], total_steps=total_steps,
                                                pct_start=max(0.05, 2.0 / total_steps))
    amp = device == "cuda" and t.get("amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    weights = torch.tensor(t["class_weights"], device=device) if t.get("class_weights") else None
    mods, p_drop = m["modalities"], t.get("modality_dropout", 0.0)

    start, best = 0, -1.0
    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed at epoch {start}")
    sel = t.get("select_metric", "iou_flood")
    for epoch in range(start, t["epochs"]):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for i, b in enumerate(train_dl):
            b = modality_dropout(to_device(b, device), mods, p_drop)
            with torch.autocast("cuda", enabled=amp):
                logits = model(b)
            loss = F.cross_entropy(logits.float(), b["mask"], weight=weights, ignore_index=255)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); n += 1
            if i + 1 >= steps_per_epoch:
                break
        res = validate(model, val_dl, device, m.get("n_classes", 3), t.get("max_val_batches"))
        score = res.get(sel, 0.0)
        score = 0.0 if score != score else score
        row = {"epoch": epoch, "loss": tot / max(1, n), "secs": round(time.time() - t0, 1),
               **{k: v for k, v in res.items() if isinstance(v, float)}}
        new = not (run / "metrics.csv").exists()
        with open(run / "metrics.csv", "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row)); new and w.writeheader(); w.writerow(row)
        print(f"epoch {epoch} loss {row['loss']:.4f} val {sel} {score:.4f} iou_water {res.get('iou_water', 0):.4f} "
              f"({row['secs']}s)", flush=True)
        # write then rename, so a job killed at the session deadline never leaves a broken last.pt
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch,
                    "best": max(best, score), "cfg": cfg}, run / "last.pt.tmp")
        os.replace(run / "last.pt.tmp", run / "last.pt")
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "seed": args.seed}, run / "best.pt")
    print(f"done, best {sel} = {best:.4f}, checkpoints in {run}")
    return run


if __name__ == "__main__":
    main()
