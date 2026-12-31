"""Matched hardware search, for comparing the five selected recipes without a tray-count advantage."""

import itertools
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from applications.distillation.design.scan import core, pool
from applications.distillation.model.process import check, run
from applications.distillation.model.states import save


def explore(kw):
    rows = []
    g0 = None
    for U in [0.75, 0.60, 0.50, 0.40, 0.30, 0.20]:
        cfg = dict(kw, U=U)
        for j in range(2):
            try:
                r, u, fl = run(**cfg, initguess=g0 if j == 0 else None)
                g0 = u
                r["status"] = "solved"
                r["tempok"] = (
                    min(r["T1min"], r["T2min"]) >= 278.15 and max(r["T1max"], r["T2max"]) <= 358.15
                )
                r["quality"] = min(r["Cy"], r["Bz"], r["rCy"], r["rBz"]) >= 0.990
                r["tpd1"] = check(r, u[0], den=16).min()
                r["tpd2"] = check(r, u[1], den=16).min()
                r["phaseok"] = min(r["tpd1"], r["tpd2"]) >= -1.0e-6
                r["ok"] = r["tempok"] and r["quality"] and r["phaseok"]
                break
            except Exception as e:
                r = dict(cfg, status=type(e).__name__ + " " + str(e)[:50], ok=False)
                if g0 is None:
                    break
        rows.append(r)
    return rows


if __name__ == "__main__":
    jobs = [
        dict(core, recipe=g, N=n, fs=fs, ff=round(n * 0.72), R=r, S=s, M=20, fg=12)
        for g, n, fs, s, r in itertools.product(
            pool,
            [44, 52, 60],
            [16, 20],
            [1.375, 1.5, 1.625, 1.75, 1.875, 2.0],
            [0.75, 0.85, 0.95, 1.05, 1.15, 1.25, 1.35, 1.5],
        )
    ]
    start = time.time()
    allrows = []
    with ProcessPoolExecutor(6) as workers:
        for b in workers.map(explore, jobs, chunksize=4):
            allrows.extend(b)
            if len(allrows) % 1200 == 0:
                print(len(allrows), round(time.time() - start), flush=True)
    df = pd.DataFrame(allrows)
    save(df, "C_matched")
    print(df.groupby("recipe").agg(N=("ok", "size"), solved=("Cy", "count"), ok=("ok", "sum")))
    for q in [df.ok, df.ok & (df.solv1 <= 0.005) & (df.solv2 <= 0.005)]:
        print(
            df[q]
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
            .round(6)
            .to_string(index=False)
        )
