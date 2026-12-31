"""Extract all solvent pairs with cyclohexane and benzene from the audited state arrays."""

import os
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import data, out, root


def main():
    work = Path(os.environ.get("MULTITHERMO_BENCHMARKS", root / "results/benchmarks"))
    systems = pd.read_parquet(
        root / "data/metadata/systems.parquet", columns=["system_id", "n_components"]
    )
    solvents = [i for i in range(1, 51) if i not in (6, 7)]
    parents = [(6, 7, i, j) for i, j in combinations(solvents, 2)] + [(3, 4, 6, 42), (3, 4, 6, 32)]
    with np.load(data / "design_states.npz") as ref:
        panel = {k: ref[k] for k in ("x1", "x2", "x3", "x4", "T", "alpha")}
        for n in range(1, 5):
            keys = sorted(
                {
                    sum(i * 64**j for j, i in enumerate(sorted(sub)))
                    for ids in parents
                    for sub in combinations(ids, n)
                }
            )
            ids = np.sort(systems.loc[systems.n_components == n, "system_id"].values)
            y = np.load(work / f"cache/y{n}.npy", mmap_mode="r")
            loc = np.searchsorted(ids, keys)
            assert np.array_equal(ids[loc], keys)
            panel[f"id{n}"] = ids[loc]
            panel[f"y{n}"] = y[loc]
            np.testing.assert_allclose(
                panel[f"y{n}"][np.searchsorted(keys, ref[f"id{n}"])],
                ref[f"y{n}"],
                rtol=1e-12,
                atol=1e-12,
            )
            print(n, len(loc), "systems")
    np.savez_compressed(out / "screening_states.npz", **panel)


if __name__ == "__main__":
    main()
