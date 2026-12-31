"""Reproducible finite designs. Apply process, phase and temperature constraints separately."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from applications.distillation.model.process import check, recipes, run
from applications.distillation.model.states import save
from applications.distillation.paths import out

core = dict(P=32.0, P2=6.4, hyd=0.001, tc=301.15, tc2=281.15)
pool = ["DMF", "DD75", "DD50", "DN75", "DN50"]


def one(k):
    try:
        r, u, fl = run(**k)
        r["status"] = "solved"
        r["tempok"] = (
            min(r["T1min"], r["T2min"]) >= 278.15 and max(r["T1max"], r["T2max"]) <= 358.15
        )
        r["quality"] = min(r["Cy"], r["Bz"], r["rCy"], r["rBz"]) >= 0.990
        r["tpd1"] = check(r, u[0], den=16).min()
        r["tpd2"] = check(r, u[1], den=16).min()
        r["phaseok"] = min(r["tpd1"], r["tpd2"]) >= -1.0e-6
        r["ok"] = r["tempok"] and r["quality"] and r["phaseok"]
        return r
    except Exception as e:
        return dict(k, status=type(e).__name__ + " " + str(e)[:60], ok=False)


def params(d):
    return {
        i: d[i]
        for i in [
            "recipe",
            "N",
            "R",
            "S",
            "fs",
            "ff",
            "M",
            "U",
            "fg",
            "P",
            "P2",
            "hyd",
            "tc",
            "tc2",
        ]
    }


def cases(phase):
    if phase == 0:
        return [
            dict(core, recipe=g, N=44, R=rr, S=1.5, fs=10, ff=30, M=16, U=0.75, fg=8)
            for g, rr in itertools.product(recipes, [1.5, 2.0])
        ]
    if phase == 1:
        return [
            dict(core, recipe=g, N=n, R=r, S=s, fs=10, ff=round(0.68 * n), M=16, U=0.75, fg=8)
            for g, n, s, r in itertools.product(
                pool,
                [28, 36, 44, 52, 60],
                [1.0, 1.25, 1.5, 1.75, 2.0, 2.25],
                [0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.4],
            )
        ]
    if phase == 2:
        df = pd.read_csv(out / "C1.csv")
        sets = []
        for g, h in df[df.ok].groupby("recipe"):
            # lowest heat at each tray count; plus adjacent R values
            for rec in h.sort_values("Qhot").drop_duplicates(["N"]).to_dict("records"):
                k = params(rec)
                for m, v in itertools.product([8, 12, 16, 20], [0.25, 0.40, 0.55, 0.75, 1.0]):
                    sets.append(dict(k, M=m, U=v, fg=m // 2))
        return sets
    if phase == 3:
        df = pd.read_csv(out / "C2.csv")
        sets = []
        for g, h in df[df.ok].groupby("recipe"):
            # Two best distinct ED stage counts per recipe. Vary both feed positions.
            for rec in h.sort_values("Qhot").drop_duplicates(["N"]).head(2).to_dict("records"):
                k = params(rec)
                n = k["N"]
                for fs, frac in itertools.product([7, 10, 13, 16], [0.53, 0.63, 0.73, 0.8]):
                    if round(n * frac) > fs + 3:
                        sets.append(dict(k, fs=fs, ff=round(n * frac)))
        return sets
    if phase == 4:
        df = pd.read_csv(out / "C3.csv")
        sets = []
        for g, h in df[df.ok].groupby("recipe"):
            for rec in h.sort_values("Qhot").drop_duplicates(["N"]).head(2).to_dict("records"):
                k = params(rec)
                for dr, ds, dfg in itertools.product(
                    [-0.2, -0.15, -0.1, -0.05, 0, 0.05], [-0.25, -0.125, 0, 0.125, 0.25], [-2, 0, 2]
                ):
                    if 1 < k["fg"] + dfg < k["M"]:
                        sets.append(
                            dict(k, R=round(k["R"] + dr, 3), S=k["S"] + ds, fg=k["fg"] + dfg)
                        )
        return sets


def main():
    with ProcessPoolExecutor(5) as workers:
        for i in map(int, sys.argv[1:]):
            start = time.time()
            todo = cases(i)
            print(i, len(todo), flush=True)
            results = []
            for rec in workers.map(one, todo, chunksize=6):
                results.append(rec)
                if len(results) % 250 == 0:
                    print(len(results), round(time.time() - start), flush=True)
            df = pd.DataFrame(results)
            save(df, "C" + str(i))
            print(
                df.groupby("recipe").agg(
                    count=("ok", "size"), solved=("Cy", "count"), ok=("ok", "sum")
                ),
                flush=True,
            )
            print(
                df[df.ok]
                .sort_values("Qhot")
                .drop_duplicates("recipe")[
                    [
                        "recipe",
                        "N",
                        "R",
                        "S",
                        "fs",
                        "ff",
                        "M",
                        "U",
                        "fg",
                        "Cy",
                        "Bz",
                        "Qhot",
                        "makeup",
                        "T1max",
                        "T2max",
                        "tpd1",
                    ]
                ]
                .round(5)
                .to_string(index=False),
                flush=True,
            )


if __name__ == "__main__":
    main()
