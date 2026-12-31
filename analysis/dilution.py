"""Test every removable component for the 300 systems in the directional tests."""

import ast
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

from multithermo.cosmo import calculate
from multithermo.grid import TEMPS

from .paths import OUT, ROOT, input_table


def solve(ids, t, weights):
    paths = [str(ROOT / f"data/cosmo/mol{i:02d}.orcacosmo") for i in ids]
    _, rows, _, _, error = calculate((ids, paths, weights, t))
    if error:
        raise RuntimeError((ids, t, error))
    return np.array([r["ln_gamma"] for r in rows])


@lru_cache(maxsize=2000)
def reference(ids, t):
    return solve(ids, t, [(1,) * len(ids)])[0]


def case(job):
    ids, t = job
    n = len(ids)
    amounts = (100, 10000, 1000000)
    w = [tuple(1 if j == i else a for j in range(n)) for i in range(n) for a in amounts]
    results = solve(ids, t, w).reshape(n, 3, n)
    rows = []
    for i, removed in enumerate(ids):
        keep = ids[:i] + ids[i + 1 :]
        ref = reference(keep, t)
        delta = np.delete(results[i], i, axis=1) - ref
        rows.append([t, n, ids, removed, *np.max(np.abs(delta), axis=1)])
    return rows


if __name__ == "__main__":
    with input_table("gd.csv").open() as fp:
        jobs = sorted({(ast.literal_eval(r["ids"]), float(r["T"])) for r in csv.DictReader(fp)})
    assert len(jobs) == 1500 and set(t for _, t in jobs) == set(TEMPS)
    with ProcessPoolExecutor(4) as pool:
        results = []
        for k, rows in enumerate(pool.map(case, jobs, chunksize=5), 1):
            results.extend(rows)
            if k % 250 == 0:
                print(k, "of", len(jobs), flush=True)
    assert len(results) == 4500 and np.isfinite([r[4:] for r in results]).all()
    with (OUT / "limits_expanded.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["T", "n", "ids", "removed", "r1e-2", "r1e-4", "r1e-6"])
        writer.writerows(results)
