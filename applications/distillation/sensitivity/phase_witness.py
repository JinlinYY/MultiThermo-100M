"""Generate independent trial compositions for challenging the stability of the ED column.
Use a 6th, 7th, and 8th order auxiliary surface at the fixed nominal 7th order solution.
The witness points are then scored by the original COSMO engine in verify_witness.py."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from applications.distillation.design.analyze import model
from applications.distillation.model.column import excess
from applications.distillation.model.process import ground, recipes
from applications.distillation.model.states import save
from applications.distillation.model.surface import inputs
from applications.distillation.paths import out


def candidates(z, t, ids, m):
    a = inputs(ids, m)
    w, C = ground(ids, m, 20)
    lna = np.log(np.maximum(1.0e-18, z)) + excess(z, t, *a[:2])[0]
    tpd = C @ np.vander([(t - 318.15) / 40], 4, increasing=True)[0] - w @ lna

    def f(u):
        h = np.log(np.maximum(u, 1e-18)) + excess(u, t, *a[:2])[0] - lna
        return u @ h, h

    starts = [w[tpd.argmin()]] + [
        w[(tpd + 1000.0 * (w[:, i] < 0.60)).argmin()] for i in range(len(ids))
    ]
    near = []
    for start in starts:
        opt = minimize(
            f,
            start,
            jac=True,
            bounds=[(0.0, 1.0)] * len(z),
            constraints=[dict(type="eq", fun=lambda v: v.sum() - 1, jac=lambda v: np.ones_like(v))],
            method="SLSQP",
            options={"ftol": 1e-11, "maxiter": 120},
        )
        if (
            opt.success
            and np.linalg.norm(z - opt.x) > 0.02
            and all(np.linalg.norm(v - opt.x) > 0.001 for v, _ in near)
        ):
            near.append((opt.x, opt.fun))
    return near


def gather():
    rows = []
    for ix, design in enumerate(
        [pd.read_csv(out / "designs.csv"), pd.read_csv(out / "capped.csv")]
    ):
        for rec in design.to_dict("records"):
            if ix and rec["recipe"] != "DD75":
                continue
            if rec["recipe"] not in ["DD50", "DD75", "DMF"]:
                continue
            r, z, s = model(rec)
            ids = (7, 6) + recipes[rec["recipe"]][0]
            for tnum, u in enumerate(z):
                for j, vec in enumerate(u):
                    v = vec[:-2]
                    v = v / v.sum()
                    t = vec[-1]
                    for degree in (6, 7, 8):
                        for w, err in candidates(v, t, ids, degree):
                            rows.append(
                                dict(
                                    recipe=rec["recipe"],
                                    capped=ix,
                                    ids="-".join(map(str, ids)),
                                    tower=tnum + 1,
                                    tray=j + 1,
                                    T_K=t,
                                    degree=degree,
                                    TPD=err,
                                    **{"x" + str(i): a for i, a in enumerate(v)},
                                    **{"w" + str(i): a for i, a in enumerate(w)},
                                )
                            )
    f = pd.DataFrame(rows)
    print(f.groupby(["recipe", "capped", "degree"]).TPD.agg(["min", "count"]))
    save(f, "witness")


if __name__ == "__main__":
    gather()
