"""Stress the assumed relative volatility, quantify same-setting outcomes and check a tighter solvent cap."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import factorial

from applications.distillation.design.analyze import casebook, config, model
from applications.distillation.model.column import excess
from applications.distillation.model.process import initialtrials, recipes, run
from applications.distillation.model.states import save
from applications.distillation.model.surface import fit, inputs, jac
from applications.distillation.paths import out


def bias():
    ref = pd.read_csv(out / "A_entrainers.csv")
    ref = ref[ref.method == "MT-fit"].copy()
    ref["coef"] = np.log(ref.alpha / ref.alpha_exp) / 0.8
    return ref.groupby("solvent").coef.median().to_dict()


def delta(e, ids, lam):
    # Elevate -0.5(x_Cy - x_Bz) sum_i lambda_i x_i to the original polynomial degree.
    v = np.zeros(len(e))
    m = e[0].sum()
    for j, i in enumerate(ids[2:], 2):
        for k, sign in [(0, -0.5), (1, 0.5)]:
            ind = (e[:, j] >= 1) & (e[:, k] >= 1)
            powers = e[ind].copy()
            powers[:, j] -= 1
            powers[:, k] -= 1
            v[ind] += sign * lam[i] * factorial(m - 2) / factorial(powers).prod(1)
    return v


def polish(r, u, alt=None, den=20):
    # Multi-start tangent plane test at every equilibrium stage and four liquid inlets/condensates.
    ids = (7, 6) + recipes[r["recipe"]][0]
    n = len(ids)
    e, c, *_ = alt if alt is not None else inputs(ids, r["degree"])
    w = initialtrials(n, den)
    tmp = (w[:, None, :] ** e).prod(2) @ c
    tmp[:, 0] += (w * np.log(np.maximum(w, 1e-18))).sum(1)
    x = u[:, :-2] / u[:, :-2].sum(1, keepdims=True)
    lna = np.log(np.maximum(1e-18, x)) + np.stack(
        [excess(v, t, e, c)[0] for v, t in zip(x, u[:, -1])]
    )
    tpd = tmp @ np.vander((u[:, -1] - 318.15) / 40, 4, increasing=True).T - w @ lna.T
    mins = tpd.min(0)
    for j in range(len(x)):
        t = u[j, -1]

        def f(z):
            a = np.log(np.maximum(z, 1e-18)) + excess(z, t, e, c)[0] - lna[j]
            return z @ a, a

        starts = [w[tpd[:, j].argmin()], x[j]] + [
            w[(tpd[:, j] + 1000.0 * (w[:, i] < 0.6)).argmin()] for i in range(n)
        ]
        for z in starts:
            opt = minimize(
                f,
                z,
                jac=True,
                bounds=[(0.0, 1.0)] * n,
                constraints=[
                    dict(type="eq", fun=lambda v: v.sum() - 1, jac=lambda v: np.ones_like(v))
                ],
                method="SLSQP",
                options={"ftol": 1e-11, "maxiter": 120},
            )
            if opt.success:
                mins[j] = min(mins[j], opt.fun)
    return mins


def assessed(r, z, s, alt=None):
    states = np.vstack(
        [
            *z,
            *[
                np.r_[s[i], 0.0, t]
                for i, t in [(2, r["tc"]), (4, r["tc2"]), (1, r["ts"]), (0, r["tf"])]
            ],
        ]
    )
    tp = polish(r, states, alt)
    r = dict(r)
    r["minTPD"] = min(tp)
    r["minTPD_ext"] = min(tp[-4:])
    r["phaseok"] = min(tp) >= -1.0e-6
    r["tempok"] = (min(r["T1min"], r["T2min"]) >= 278.15) & (max(r["T1max"], r["T2max"]) <= 358.15)
    r["quality"] = min(r["Cy"], r["Bz"], r["rCy"], r["rBz"]) >= 0.99
    r["ok"] = r["phaseok"] and r["tempok"] and r["quality"]
    return r


def test():
    lam = bias()
    print("lambda", lam, flush=True)
    rows = []
    for d in pd.read_csv(out / "designs.csv").to_dict("records"):
        k = config(d)
        r, z, s = model(d)
        g = d["recipe"]
        ids = (7, 6) + recipes[g][0]
        e, c, p, cp, hv = inputs(ids)

        def add(expt, dyn, scale=0.0, alt=None):
            v = assessed(*dyn, alt)
            print(
                g,
                expt,
                round(scale, 2),
                *[round(v[field], 5) for field in ["Cy", "Bz", "Qhot", "minTPD", "minTPD_ext"]],
                v["ok"],
                flush=True,
            )
            rows.append(dict(v, scenario=expt, scale=scale))

        add("nominal", (r, z, s))
        for m in [6, 8]:
            try:
                add("degree" + str(m), run(**k, degree=m, initguess=z))
            except Exception as exc:
                rows.append(dict(scenario="degree" + str(m), recipe=g, status=str(exc)))
        en, cn, ma, me = fit(ids, source="NRTL")
        alt = (en, cn, p, cp, hv)
        print("NRTL surrogate ln gamma MAE | max", ma, me)
        try:
            add("binary-NRTL", run(**k, alt=alt, initguess=z), alt=alt)
        except Exception as exc:
            rows.append(dict(scenario="binary-NRTL", recipe=g, status=str(exc)))
        if not all(i in lam for i in ids[2:]):
            continue
        v = delta(e, ids, lam)
        x = np.arange(1.0, len(ids) + 1)
        x /= x.sum()
        dg = jac(x[None, :], e)[0] @ v
        assert abs(dg[0] - dg[1] + sum(x[j] * lam[i] for j, i in enumerate(ids[2:], 2))) < 1.0e-11
        seed = z
        for st in range(1, 41):
            scale = st / 40.0
            new = c.copy()
            new[:, 0] += scale * v
            alt = (e, new, p, cp, hv)
            try:
                r1, seed, s1 = run(**k, initguess=seed, alt=alt)
            except Exception as exc:
                try:
                    r1, seed, s1 = model(k, alt=alt)
                except Exception:
                    print("failed", scale, exc, flush=True)
                    rows.append(dict(scenario="stress", recipe=g, scale=scale, status=str(exc)))
                    continue
            if st % 10 == 0 or st in (1, 2, 4, 8):
                add("stress", (r1, seed, s1), scale, alt)
        save(pd.DataFrame(rows), "sensitivity")
    save(pd.DataFrame(rows), "sensitivity")


def paired():
    df = casebook()
    d = pd.read_csv(out / "designs.csv").iloc[0]
    sel = df[
        (df.N == d.N)
        & (df.fs == d.fs)
        & (df.ff == d.ff)
        & (df.S == d.S)
        & (df.R == d.R)
        & (df.U == d.U)
    ]
    save(sel, "same_settings")
    rows = []
    for g, sub in df[df.ok & df.solv_limit].groupby("recipe"):
        for v in sub.sort_values("Qhot").to_dict("records"):
            a = assessed(*model(v))
            if a["ok"] and max(a["solv1"], a["solv2"]) <= 0.005:
                rows.append(a)
                print("cap", g, a["Qhot"], flush=True)
                break
    save(pd.DataFrame(rows).sort_values("Qhot"), "capped")


if __name__ == "__main__":
    paired()
    test()
