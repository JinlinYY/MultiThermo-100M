"""Property distributions and directional Gibbs–Duhem tests for 300 systems."""

import random
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import combinations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from multithermo.cosmo import calculate
from multithermo.grid import TEMPS

from .paths import DATA, ROOT
from .paths import OUT as out


def stats(folder):
    n = int(folder.name[-1])
    t = float(folder.parent.name[1:-1])
    arrays = []
    for f in folder.glob("*.parquet"):
        r = pq.ParquetFile(f).read(columns=["ln_gamma", "gmix", "gmix_RT"], use_threads=False)
        arrays.append((r[0].combine_chunks().values.to_numpy(), r[1].to_numpy(), r[2].to_numpy()))
    for name, col in zip(["ln_gamma", "gmix", "gmix_RT"], zip(*arrays)):
        v = np.concatenate(col)
        assert np.isfinite(v).all()
        yield [
            t,
            n,
            name,
            len(v),
            v.mean(),
            v.std(),
            (v < 0).mean(),
            *np.percentile(v, [0, 1, 5, 25, 50, 75, 95, 99, 100]),
        ]


def partstats(f):
    return list(stats(f))


def gd(job):
    ids, t = job
    n = len(ids)
    weights = []
    for w in [[1] * n, *[[8 if j == k else 1 for j in range(n)] for k in range(n)]]:
        for i in range(n - 1):
            for h in [10, 1]:
                for sign in [1, -1]:
                    a = np.array(w) * 100000
                    a[i] += h * sign
                    a[-1] -= h * sign
                    weights.append(tuple(map(int, a)))
    _, r, _, _, e = calculate(
        (ids, [str(ROOT / f"data/cosmo/mol{i:02}.orcacosmo") for i in ids], weights, t)
    )
    if e:
        raise ValueError(e)
    rows = []
    for j in range(0, len(r), 4):
        x = (np.array(weights[j]) + weights[j + 1]) / 2
        vals = [
            abs(x @ (np.array(r[k]["ln_gamma"]) - r[k + 1]["ln_gamma"]) / (2 * h))
            for k, h in [(j, 10), (j + 2, 1)]
        ]
        rows.append([t, n, str(ids), j // (4 * (n - 1)), j // 4 % (n - 1), *vals])
    return rows


if __name__ == "__main__":
    rng = random.Random(127)
    jobs = [
        (ids, t)
        for n in [2, 3, 4]
        for ids in rng.sample(list(combinations(range(1, 51), n)), 100)
        for t in TEMPS
    ]
    with ThreadPoolExecutor(2) as threads, ProcessPoolExecutor(8) as pool:
        scan = threads.map(partstats, sorted((DATA / "thermodynamics").glob("T*/order=*")))
        tests = pool.map(gd, jobs)
        pd.DataFrame(
            [x for a in scan for x in a],
            columns="T n property count mean sd negative min p01 p05 p25 median p75 p95 p99 max".split(),
        ).to_csv(out / "properties.csv", index=False)
        pd.DataFrame(
            [x for a in tests for x in a], columns="T n ids enriched direction coarse fine".split()
        ).to_csv(out / "gd.csv", index=False)
