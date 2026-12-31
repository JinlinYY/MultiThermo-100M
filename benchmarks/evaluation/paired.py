"""Bootstrap paired differences; average seeds first and resample systems, never rows."""

from functools import lru_cache
from itertools import combinations

import numpy as np
import pandas as pd

from benchmarks.common import CONFIG, RESULTS, SPLITS, grid, partition, systems
from benchmarks.splits import indices


def confidence(a):
    """Batched multiplicities permit sharing 2,000 exact resamples between contrasts."""
    rng = np.random.default_rng(2026)
    a = np.ascontiguousarray(a, dtype=np.float64)
    assert np.isfinite(a).all()
    k = CONFIG["bootstrap"]
    result = np.empty((k, a.shape[1]))
    for i in range(0, k, 16):
        size = min(16, k - i)
        counts = np.empty((size, len(a)))
        for j in range(size):
            counts[j] = np.bincount(rng.integers(len(a), size=len(a)), minlength=len(a))
        result[i : i + size] = (counts @ a) / len(a)
    return np.column_stack([a.mean(0), *np.percentile(result, [2.5, 97.5], axis=0)])


@lru_cache(12)
def read(name):
    tab = pd.read_parquet(RESULTS / name / "system.parquet")
    assert (tab["count"] > 0).all()
    return tab.groupby("system_id")[["ell", "f"]].mean()


def contrasts(pairs):
    cols, values = [], []
    for title, left, right in pairs:
        a = sum(read(path) for path in left) / len(left)
        b = sum(read(path) for path in right) / len(right)
        assert a.index.equals(b.index)
        values.append((a - b).values)
        cols.extend([(title, k, len(a)) for k in ("ell", "f")])
    tab = pd.DataFrame(cols, columns=["difference", "metric", "systems"])
    tab[["mean", "lo", "hi"]] = confidence(np.hstack(values))
    return tab


def static():
    frames = []
    for n in (2, 3):
        frames.append(
            contrasts(
                [
                    (
                        f"recover{n} {key}-linear",
                        [f"B1/recover{n}_{key}"],
                        [f"B1/recover{n}_linear"],
                    )
                    for key in ("nearest", "cubic", "rbf")
                ]
            )
        )
    for n in (2, 3, 4):
        frames.append(
            contrasts(
                [
                    (
                        f"B5 order{n} t{t} {key}-quadratic",
                        [f"B5/order{n}_t{t}_{key}"],
                        [f"B5/order{n}_t{t}_quadratic"],
                    )
                    for t in (1, 2, 4)
                    for key in ("nearest", "local", "linear", "inverse")
                ]
            )
        )
        print("B5", n, flush=True)
    for n in (3, 4):
        frames.append(
            contrasts(
                [
                    (f"B2 order{n} {key}-rk3", [f"B2/{key}_{n}"], [f"B2/rk3_{n}"])
                    for key in ("ideal", "kohler", "nrtl", "rk0", "rk1", "rk2")
                ]
            )
        )
    pd.concat(frames, ignore_index=True).to_csv(RESULTS / "paired_static.csv", index=False)


def learned():
    seeds = CONFIG["seeds"]
    comparisons = []
    for kind, a, b in [
        ("sets", "B", "BT"),
        ("sets", "equalB", "equalBT"),
        ("sets", "equalB", "equalT"),
        ("sets", "equalT", "equalBT"),
        ("graph", "B", "BT"),
        ("sets", "T", "BT"),
        ("sets", "BT", "BTnatural"),
    ]:
        comparisons.append(
            (
                f"B2 {kind} {a}-{b}",
                [f"B2/{kind}_{a}_{s}_4" for s in seeds],
                [f"B2/{kind}_{b}_{s}_4" for s in seeds],
            )
        )
    for p in CONFIG["percent"]:
        for init in ("B", "T", "BT"):
            comparisons.append(
                (
                    f"B3 {p}% scratch-{init}",
                    [f"B3/transfer_{p}_scratch_{s}" for s in seeds],
                    [f"B3/transfer_{p}_{init}_{s}" for s in seeds],
                )
            )
    for budget in (420000, 4200000):
        for density in (7, 21):
            comparisons.append(
                (
                    f"B3 {budget} 84-{density}",
                    [f"B3/density_{budget}_84_{s}" for s in seeds],
                    [f"B3/density_{budget}_{density}_{s}" for s in seeds],
                )
            )
    out = RESULTS / "paired_ml.csv"
    prior = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["difference"])
    work = [
        item
        for item in comparisons
        if item[0] not in prior.difference.values
        and all((RESULTS / k / "metrics.csv").exists() for k in item[1] + item[2])
    ]
    if work:
        pd.concat([prior, contrasts(work)], ignore_index=True).to_csv(out, index=False)


def overlap():
    ids = partition(4, "test")
    mol = systems(4)[1][ids]
    frame = pd.DataFrame(dict(system_id=systems(4)[0][ids]))
    # Round robin includes every source system, even at the lowest equal budget.
    for src in ("B", "T", "BT", "equalB", "equalT", "equalBT"):
        for n in (2, 3):
            key = "-PBTQ"[n]
            if src.startswith("equal") and src != "equalB" and key in src:
                curves = np.load(SPLITS / f"budgets/{src}_{n}.npy")
                assert len(np.unique(curves // len(grid(n)[0]))) == len(systems(n)[0])
        for n in (2, 3):
            seen = np.zeros(len(systems(n)[0]), bool)
            if "-PBTQ"[n] in src:
                seen[:] = True
            elif n == 2 and "T" in src:
                for pos in combinations(range(3), 2):
                    seen[indices(2, pos, systems(3)[1])] = True
            frame[f"{src}_order{n}"] = sum(
                seen[indices(n, pos, mol)].astype("int8") for pos in combinations(range(4), n)
            )
    frame.to_parquet(SPLITS / "overlap_Q.parquet", index=False)


if __name__ == "__main__":
    overlap()
    learned()
    static()
