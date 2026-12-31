"""Refine all candidates passing the initial combined screen. Retain solver failures separately."""

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from applications.distillation.design.analyze import casebook, model
from applications.distillation.model.states import save
from applications.distillation.paths import out
from applications.distillation.sensitivity.volatility import assessed


def retest(d):
    try:
        r, z, s = model(d)
        v = assessed(r, z, s)
        assert abs(v["Qhot"] - d["Qhot"]) < 1.0e-5
        return dict(
            case=d["case"],
            recipe=d["recipe"],
            ok=v["ok"],
            minTPD=v["minTPD"],
            minTPD_ext=v["minTPD_ext"],
            Qhot=v["Qhot"],
            solv_limit=d["solv_limit"],
            status="checked",
        )
    except Exception as err:
        return dict(case=d["case"], recipe=d["recipe"], ok=False, status=str(err)[:65])


def main():
    frame = casebook()
    frame["case"] = np.arange(len(frame))
    todo = frame[frame.ok].to_dict("records")
    results = []
    start = time.time()
    with ProcessPoolExecutor(6) as w:
        for r in w.map(retest, todo, chunksize=5):
            results.append(r)
            if len(results) % 200 == 0:
                print(len(results), round(time.time() - start, 2), flush=True)
    df = pd.DataFrame(results)
    save(df, "refined")
    print(df.groupby(["recipe", "status"]).agg(n=("case", "size"), kept=("ok", "sum")), flush=True)
    assert len(df) == len(todo) and df.case.nunique() == len(todo)
    for f, k in [("designs", df[df.ok]), ("capped", df[df.ok & df.solv_limit])]:
        opt = k.groupby("recipe").Qhot.min().sort_index()
        nom = pd.read_csv(out / (f + ".csv")).set_index("recipe").Qhot.sort_index()
        print(opt)
        assert (opt - nom).abs().max() < 1.0e-6


if __name__ == "__main__":
    main()
