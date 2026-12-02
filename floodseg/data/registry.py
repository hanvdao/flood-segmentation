"""Build datasets from config entries like
    {"name": "geoid", "root": "data/geoid-flood", "split": "train"}
    {"name": "geoid", "root": "data/geoid-flood-heldout", "split": "all", "domain": "geoid_heldout_2026"}
    {"name": "sen1floods11", "root": "data/sen1floods11", "split": "bolivia"}
    {"name": "geoid", "root": "data/vietnam", "split": "test", "domain": "vietnam"}
    {"name": "chips", "root": "/kaggle/input/**/chips/train"}       # scripts/prep_chips.py shards
"""
from __future__ import annotations

from torch.utils.data import ConcatDataset

from .chips import GEOIDChips
from .geoid import GEOIDFlood
from .sen1floods11 import Sen1Floods11


def build_dataset(entry: dict, train: bool, crop: int | None = None):
    e = dict(entry)
    name = e.pop("name")
    if name == "geoid":
        return GEOIDFlood(train=train, crop=crop, **e)
    if name == "chips":
        return GEOIDChips(train=train, crop=crop, **e)
    if name == "sen1floods11":
        return Sen1Floods11(train=train, crop=crop, **e)
    raise ValueError(name)


def build_many(entries: list[dict], train: bool, crop: int | None = None):
    ds = [build_dataset(e, train, crop) for e in entries]
    return ds[0] if len(ds) == 1 else ConcatDataset(ds)
