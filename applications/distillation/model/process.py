"""Two-column recycle with individual solvent make-up and explicit residual hydrocarbons."""

from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

from applications.distillation.model.column import column, excess, stream
from applications.distillation.model.surface import fit, inputs, props

recipes = {"DMF": ((48,), (1.0,)), "DMSO": ((49,), (1.0,)), "NMP": ((50,), (1.0,))}
for s, pair in [("DD", (48, 49)), ("DN", (48, 50)), ("SN", (49, 50))]:
    for pc in [25, 50, 75]:
        recipes[s + str(pc)] = (pair, (pc / 100, 1 - pc / 100))


def run(
    recipe="DMF",
    N=32,
    R=2.0,
    S=1.5,
    fs=5,
    ff=19,
    M=12,
    U=0.6,
    fg=6,
    P=26.0,
    P2=8.0,
    hyd=0.03,
    D=50.0,
    tf=298.15,
    ts=310.15,
    tc=301.0,
    tc2=281.0,
    degree=7,
    initguess=None,
    alt=None,
):
    sel, w = recipes[recipe]
    ids = (7, 6) + sel
    a = inputs(ids, degree) if alt is None else alt
    raw = np.r_[50.0, 50.0, np.zeros(len(w))]
    s = 100.0 * S * np.array(w)
    rec = np.array([0.0, s.sum() * hyd / (1 - hyd)])
    g1, g2 = (None, None) if initguess is None else initguess
    for j in range(18):
        sf = np.r_[rec, s]
        feeds = [(ff, raw, stream(raw, tf, a)), (fs, sf, stream(sf, ts, a))]
        ed = column(a, P, N, R, D, feeds, tc, guess=g1)

        def recovery(seed):
            return column(a, P2, M, U, 100.0 - D, [(fg, ed["B"], ed["hB"])], tc2, hyd, guess=seed)

        try:
            rg = recovery(g2)
        except (ArithmeticError, np.linalg.LinAlgError):
            if fg <= 2:
                raise
            # Shift the stripping solution from a short rectifier into the full
            # column as a seed. Always re-solve the actual full MESH system.
            for fj in [2, 3, 4]:
                if fj >= fg:
                    raise
                try:
                    seed = column(
                        a, P2, M - fg + fj, U, 100.0 - D, [(fj, ed["B"], ed["hB"])], tc2, hyd
                    )["u"]
                    rg = recovery(np.vstack([np.tile(seed[0], (fg - fj, 1)), seed]))
                    break
                except (ArithmeticError, np.linalg.LinAlgError):
                    if fj == 4:
                        raise
        resid = np.max(abs(rg["B"][:2] - rec))
        if resid < 1.0e-7:
            break
        rec = rg["B"][:2]
        g1, g2 = ed["u"], rg["u"]
    else:
        raise ArithmeticError("recycle")
    dc, db = ed["D"], rg["D"]
    mk = np.r_[0.0, 0.0, s - rg["B"][2:]]
    assert np.min(mk) > -1e-7
    qadj = stream(sf, ts, a) - rg["hB"] - stream(mk, tf, a)
    q1, q2 = ed["QR"] / 3600, rg["QR"] / 3600
    heat = q1 + q2 + max(0.0, qadj / 3600)
    cool = (ed["QC"] + rg["QC"] + max(0.0, -qadj)) / 3600
    masserr = abs(raw + mk - dc - db).max()
    eerr = (heat - cool) * 3600 + stream(raw, tf, a) + stream(mk, tf, a) - ed["hD"] - rg["hD"]
    assert masserr < 1.0e-6 and abs(eerr) < 1.0e-4
    result = dict(
        recipe=recipe,
        N=N,
        R=R,
        S=S,
        fs=fs,
        ff=ff,
        M=M,
        U=U,
        fg=fg,
        P=P,
        P2=P2,
        hyd=hyd,
        D=D,
        ts=ts,
        tf=tf,
        tc=tc,
        tc2=tc2,
        degree=degree,
        Cy=dc[0] / dc.sum(),
        Bz=db[1] / db.sum(),
        rCy=dc[0] / 50,
        rBz=db[1] / 50,
        solv1=sum(dc[2:]) / dc.sum(),
        solv2=sum(db[2:]) / db.sum(),
        makeup=sum(mk),
        loss_kg=mk @ props.loc[list(ids), "MW"].values,
        Q1=q1,
        Q2=q2,
        Qhot=heat,
        Qcool=cool,
        Qc1=ed["QC"] / 3600,
        Qc2=rg["QC"] / 3600,
        Qadj=qadj / 3600,
        GJt=heat * 3600 / (dc[0] * props.loc[7, "MW"]),
        T1min=ed["Tmin"],
        T1max=ed["Tmax"],
        T2min=rg["Tmin"],
        T2max=rg["Tmax"],
        mesh=max(ed["err"], rg["err"]),
        recycle_it=j + 1,
        recycle_err=resid,
        dM=masserr,
        dE=eerr,
    )
    return result, (ed["u"], rg["u"]), (raw, sf, dc, ed["B"], db, rg["B"], mk)


@lru_cache(None)
def initialtrials(n, den=12):
    import itertools

    return (
        np.array(
            [
                np.diff([0, *p, den])
                for p in itertools.combinations_with_replacement(range(den + 1), n - 1)
            ],
            float,
        )
        / den
    )


@lru_cache(None)
def ground(ids, degree, den):
    x = initialtrials(len(ids), den)
    ex, c, *_ = fit(ids, degree)
    f = (x[:, None, :] ** ex).prod(2) @ c
    f[:, 0] += (x * np.log(np.maximum(x, 1e-99))).sum(1)
    return x, f


def check(r, u, polish=False, den=12):
    ids = (7, 6) + recipes[r["recipe"]][0]
    m = r["degree"]
    x = u[:, :-2] / u[:, :-2].sum(1, keepdims=True)
    a = inputs(ids, m)
    g = np.stack([excess(z, t, *a[:2])[0] for z, t in zip(x, u[:, -1])])
    lna = np.log(np.maximum(1.0e-18, x)) + g
    w, C = ground(ids, m, den)
    tpd = C @ np.vander((u[:, -1] - 318.15) / 40, 4, increasing=True).T - w @ lna.T
    tmin = tpd.min(0)
    if polish:
        for j in range(len(u)):
            t = u[j, -1]

            def obj(v):
                h = np.log(np.maximum(v, 1e-18)) + excess(v, t, *a[:2])[0] - lna[j]
                return v @ h, h

            starts = [w[tpd[:, j].argmin()], x[j]]
            for i in range(len(ids)):
                starts.append(w[(tpd[:, j] + 1000.0 * (w[:, i] < 0.6)).argmin()])
            for z in starts:
                sol = minimize(
                    obj,
                    z,
                    jac=True,
                    bounds=[(0.0, 1.0)] * len(z),
                    constraints=[
                        dict(type="eq", fun=lambda v: v.sum() - 1, jac=lambda v: np.ones_like(v))
                    ],
                    method="SLSQP",
                    options={"ftol": 1e-11, "maxiter": 120},
                )
                if sol.success:
                    tmin[j] = min(tmin[j], sol.fun)
    return tmin


if __name__ == "__main__":
    import time

    start = time.time()
    for recipe in recipes:
        try:
            r, u, fl = run(recipe)
            print(
                f"{recipe} Cy={r['Cy']:.4f} Bz={r['Bz']:.4f} QR={r['Qhot']:.3f} t={r['T1min']:.1f}-{r['T1max']:.1f} reg={r['T2min']:.1f}-{r['T2max']:.1f} tpd={min(check(r, u[0], den=16)):.5f} recycle={r['recycle_it']}",
                flush=True,
            )
        except Exception as e:
            print(recipe, str(e))
    print(time.time() - start)
