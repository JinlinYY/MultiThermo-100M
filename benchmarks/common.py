"""Shared axes: dense system index, original temperature ID, composition ID, channel."""

import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if sys.flags.optimize:
    raise RuntimeError("The benchmark consistency checks require Python assertions.")
DATA = Path(os.environ.get("MULTITHERMO_DATA", ROOT.parent / "data")).resolve()
META = ROOT.parent / "data" / "metadata"
WORK = Path(
    os.environ.get("MULTITHERMO_BENCHMARKS", ROOT.parent / "results" / "benchmarks")
).resolve()
CACHE, SPLITS, RESULTS = (WORK / name for name in ("cache", "splits", "results"))
BUDGETS = SPLITS / "budgets"
for folder in (CACHE, SPLITS, RESULTS, BUDGETS):
    folder.mkdir(parents=True, exist_ok=True)

TEMP = (
    pd.read_parquet(META / "temperatures.parquet")
    .sort_values("temperature_id")
    .temperature.to_numpy()
)
NAMES = "-PBTQ"
CONFIG = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


@lru_cache(None)
def metadata(name):
    return pd.read_parquet(META / (name + ".parquet"))


@lru_cache(None)
def systems(n):
    frame = metadata("systems").query("n_components == @n").sort_values("system_id")
    ids = frame.system_id.to_numpy()
    mol = np.stack(frame.molecule_ids).astype(np.int16)
    assert np.all(np.diff(ids) > 0) and np.all(np.diff(mol, axis=1) > 0)
    assert (mol >= 1).all() and (mol <= 50).all()
    assert np.array_equal(ids, (mol.astype("int64") * 64 ** np.arange(n)).sum(1))
    return ids, mol


@lru_cache(None)
def grid(n):
    frame = metadata("compositions").query("n_components == @n").sort_values("composition_id")
    w = np.stack(frame.weights)
    base = frame.is_base.to_numpy()
    assert np.array_equal(frame.composition_id, np.arange(len(w)))
    assert (w > 0).all() and (np.gcd.reduce(w, axis=1) == 1).all()
    assert len(np.unique(w, axis=0)) == len(w)
    assert np.array_equal((20 if n == 2 else 10) % w.sum(1) == 0, base)
    return w, w / w.sum(1, keepdims=True), base


def labels(n):
    """Read-only, double precision, final channel is f."""
    return np.load(CACHE / f"y{n}.npy", mmap_mode="r")


@lru_cache(None)
def partition(n, part):
    table = pd.read_parquet(SPLITS / "system_split.parquet")
    return table.loc[(table.n_components == n) & (table.split == part), "index"].to_numpy()
