"""Compare with measurements at the authors' liquid composition, 318.15 K."""

from itertools import combinations

import numpy as np
import pandas as pd
import thermo.unifac as uf
from scipy.interpolate import LinearNDInterpolator
from scipy.linalg import helmert

from applications.distillation.model.states import T, grid, mol, nrtl, save
from applications.distillation.model.surface import evaluate, psat
from applications.distillation.paths import data


def unifac(ids, x, t):
    groups = [uf.UNIFAC_group_assignment_DDBST(mol.loc[i, "cas_number"], "UNIFAC") for i in ids]
    gg = sorted({uf.UFSG[p].main_group_id for u in groups for p in u})
    assert all(groups) and all(i == j or i in uf.UFIP[j] for i in gg for j in gg)
    return np.array(
        [
            np.log(
                uf.UNIFAC_gammas(
                    t,
                    list(z),
                    groups,
                    subgroup_data=uf.UFSG,
                    interaction_data=uf.UFIP,
                    modified=False,
                )
            )
            for z in x
        ]
    )


def faces(ids, x, t):
    n = len(ids)
    assert n == 4
    gam = np.zeros_like(x)
    f = 0.0
    for k, sign in [(2, -1), (3, 1)]:
        for p in combinations(range(n), k):
            m = x[:, p].sum(1, keepdims=True)
            u = x[:, p] / m
            g = evaluate(tuple(ids[i] for i in p), u, t)
            ge = (u * g).sum(1, keepdims=True)
            gam[:, p] += sign * m * (g + ge)
            f += sign * m * m * ge
    return gam - f


def lin(ids, x, it=2):
    h = helmert(len(ids)).T
    X, g, _ = grid(ids, it)
    return LinearNDInterpolator(X @ h, g)(x @ h)


def main():
    rows = []
    original = pd.read_csv(data / "experimental.csv")
    for study, ids in [("NT96", (3, 4, 6)), ("NT98", (3, 4, 6, 42)), ("LH97", (3, 4, 6, 32))]:
        ref = original[original.study == study]
        m = len(ids)
        x = ref.iloc[:, 2 : 2 + m].values
        y = ref.iloc[:, 6 : 6 + m].values
        assert np.all(x > 0) and np.max(abs(x.sum(1) - 1)) < 1e-8
        if study != "LH97":
            assert np.max(abs(y.sum(1) - 1)) < 1e-8
        t = T[2]
        p = ref.P_kPa.values
        lg = lin(ids, x)
        assert np.all(np.isfinite(lg).all(1) == (x.min(1) >= 0.1))
        methods = {
            "Ideal": x * 0.0,
            "NRTL": nrtl(ids, 2, x),
            "UNIFAC": unifac(ids, x, t),
            "MT-grid": lg,
            "MT-fit": evaluate(ids, x, t),
        }
        if m == 4:
            methods["2+3"] = faces(ids, x, t)
        for meth, g in methods.items():
            a = np.exp(g) * x * psat(ids, t)
            pred = a.sum(1)
            yy = a / pred[:, None]
            for j in range(len(p)):
                rows.append(
                    dict(
                        study=study,
                        point=j + 1,
                        n=m,
                        method=meth,
                        interior=x[j].min() >= 0.1,
                        p=p[j],
                        pred=pred[j],
                        ape=100 * abs(pred[j] / p[j] - 1),
                        mae_y=np.mean(abs(yy[j] - y[j])),
                        **{"yp" + str(i + 1): s for i, s in enumerate(yy[j])},
                    )
                )
    df = pd.DataFrame(rows)
    save(df, "A_VLE")
    for key, s in [("interior", df[df.interior]), ("all", df[df.method != "MT-grid"])]:
        stats = (
            s.groupby(["study", "method"])
            .agg(n=("ape", "count"), AARD=("ape", "mean"), yMAE=("mae_y", "mean"))
            .reset_index()
        )
        print(key, stats.round(5).to_string(index=False))
        save(stats, "A_" + key)
    cy = pd.read_csv(data / "cy_exp.csv")
    rows = []
    for i in (48, 49):
        v = cy[cy.id == i]
        f = v.xBz_free.values
        ids = (7, 6, i)
        x = np.column_stack((0.2 * (1 - f), 0.2 * f, 0.8 * np.ones(len(f))))
        t = 353.15
        P = psat(ids, t)
        for name, g in [
            ("MT-fit", evaluate(ids, x, t)),
            ("UNIFAC", unifac(ids, x, t)),
            ("NRTL", 0.25 * nrtl(ids, 3, x) + 0.75 * nrtl(ids, 4, x)),
        ]:
            a = x * np.exp(g) * P
            al = np.exp(g[:, 0] - g[:, 1]) * P[0] / P[1]
            for j, r in enumerate(v.itertuples()):
                rows.append(
                    dict(
                        solvent=i,
                        method=name,
                        xB=r.xBz_free,
                        yB=r.yBz_free,
                        alpha_exp=r.reported_alpha,
                        alpha_xy=r.xBz_free / (1 - r.xBz_free) * (1 - r.yBz_free) / r.yBz_free,
                        yB_pred=a[j, 1] / sum(a[j, :2]),
                        alpha=al[j],
                        err=abs(r.reported_alpha - al[j]),
                        err_y=abs(r.yBz_free - a[j, 1] / sum(a[j, :2])),
                    )
                )
    d = pd.DataFrame(rows)
    save(d, "A_entrainers")
    print(d.groupby(["solvent", "method"])[["alpha", "alpha_exp", "err", "err_y"]].mean())
    print(d[(d.alpha_xy - d.alpha_exp).abs() > 0.05].head())


if __name__ == "__main__":
    main()
