"""Additional search for settings that tolerate a deliberately imposed relative-volatility bias.
The five scenarios have no assigned probabilities. This search has its own fixed equipment."""

import itertools
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from applications.distillation.design.analyze import config
from applications.distillation.design.scan import core
from applications.distillation.model.column import excess
from applications.distillation.model.process import initialtrials, recipes, run
from applications.distillation.model.states import save
from applications.distillation.model.surface import inputs
from applications.distillation.paths import out
from applications.distillation.sensitivity.volatility import assessed, bias, delta


@lru_cache(None)
def stress_alt(g, factor):
    ids = (7, 6) + recipes[g][0]
    e, c, p, cp, hv = inputs(ids)
    dc = delta(e, ids, bias())
    b = c.copy()
    b[:, 0] += dc * factor
    return e, b, p, cp, hv


@lru_cache(None)
def altgrid(g, factor):
    a = stress_alt(g, factor)
    w = initialtrials(len(a[0][0]), 16)
    m = (w[:, None, :] ** a[0]).prod(2) @ a[1]
    m[:, 0] += (w * np.log(np.maximum(w, 1e-18))).sum(1)
    return w, m


def single(k, factor, seed=None, fine=False):
    g = k["recipe"]
    a = stress_alt(g, factor)
    r, z, s = run(**k, initguess=seed, alt=a)
    if fine:
        r = assessed(r, z, s, a)
    else:
        w, b = altgrid(g, factor)
        u = np.vstack(z)
        x = u[:, :-2] / u[:, :-2].sum(1, keepdims=True)
        lna = np.log(np.maximum(x, 1e-18)) + np.stack(
            [excess(v, t, *a[:2])[0] for v, t in zip(x, u[:, -1])]
        )
        r["minTPD"] = (
            b @ np.vander((u[:, -1] - 318.15) / 40, 4, increasing=True).T - w @ lna.T
        ).min()
        r["phaseok"] = r["minTPD"] >= -1.0e-6
        r["quality"] = min(r["Cy"], r["Bz"], r["rCy"], r["rBz"]) >= 0.99
        r["tempok"] = (min(r["T1min"], r["T2min"]) >= 278.15) & (
            max(r["T1max"], r["T2max"]) <= 358.15
        )
        r["ok"] = r["tempok"] and r["phaseok"] and r["quality"]
    r["scale"] = factor
    r["okcap"] = r["ok"] and max(r["solv1"], r["solv2"]) <= 0.005
    return r, z, s


def cases_both(k):
    rows = []
    for f in [0.0, 1.0]:
        try:
            r, _, _ = single(k, f)
        except Exception as e:
            r = dict(k, scale=f, okcap=False, status=str(e)[:50])
        rows.append(r)
    return rows


def scan():
    jobs = [
        dict(core, recipe=g, N=60, fs=20, ff=43, S=s, R=r, M=20, fg=12, U=u)
        for g, s, r, u in itertools.product(
            ["DMF", "DD75", "DD50"],
            [1.875, 2.0, 2.125, 2.25, 2.375, 2.5, 2.625],
            [1.25, 1.375, 1.5, 1.625, 1.75, 1.875, 2.0],
            [0.5, 0.6, 0.75, 1.0],
        )
    ]
    rows = []
    with ProcessPoolExecutor(6) as workers:
        for idx, b in enumerate(workers.map(cases_both, jobs, chunksize=4)):
            rows.extend([dict(row, case=idx) for row in b])
    f = pd.DataFrame(rows)
    save(f, "margin_scan")
    print(
        f.groupby(["recipe", "scale"]).agg(
            n=("case", "size"), solved=("Cy", "count"), passed=("okcap", "sum")
        ),
        flush=True,
    )


def summarize():
    f = pd.read_csv(out / "margin_scan.csv")
    h = f.groupby("case").agg(feasible=("okcap", "all"), duty=("Qhot", "max")).reset_index()
    k = f[f.scale == 0].merge(h[h.feasible], on="case")
    rows = []
    for g, v in k.groupby("recipe"):
        print("feasible at endpoints", g, len(v), flush=True)
        for d in v.sort_values("duty").to_dict("records"):
            try:
                test = []
                for fac in [0.0, 0.25, 0.5, 0.75, 1.0]:
                    r, z, s = single(config(d), fac, fine=True)
                    if not r["okcap"]:
                        break
                    test.append(dict(r, case=d["case"]))
                if len(test) == 5:
                    rows.extend(test)
                    break
            except Exception as e:
                print("failed", str(e)[:80])
    res = pd.DataFrame(rows)
    if len(rows):
        print(
            res[
                [
                    "recipe",
                    "S",
                    "R",
                    "U",
                    "scale",
                    "Cy",
                    "Bz",
                    "solv1",
                    "solv2",
                    "Qhot",
                    "T2max",
                    "okcap",
                ]
            ]
            .round(6)
            .to_string(index=False)
        )
        save(res, "margin_settings")


if __name__ == "__main__":
    scan()
    summarize()
