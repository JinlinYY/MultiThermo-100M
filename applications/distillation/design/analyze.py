import numpy as np
import pandas as pd

from applications.distillation.design.scan import params, pool
from applications.distillation.model.column import column, detail, excess, props_at, stream
from applications.distillation.model.process import check, recipes, run
from applications.distillation.model.states import save
from applications.distillation.model.surface import evaluate, inputs, props, psat
from applications.distillation.paths import out


def casebook():
    df = pd.read_csv(out / "C_matched.csv")
    df["solv_limit"] = (df.solv1 <= 0.005) & (df.solv2 <= 0.005)
    return df


def summary(df):
    df = df.copy()
    df["solved"] = df.Cy.notna()
    df["minqual"] = df[["Cy", "Bz", "rCy", "rBz"]].min(axis=1)
    recs = []
    for g, b in df.groupby("recipe"):
        h = b[b.solved]
        recs.append(
            dict(
                recipe=g,
                attempted=len(b),
                solved=len(h),
                temp_ok=h.tempok.sum(),
                meet_quality=h.quality.sum(),
                all_pass=h.ok.sum(),
                all_and_limit=(h.ok & h.solv_limit).sum(),
            )
        )
    v = pd.DataFrame(recs)
    print(v)
    save(v, "C_counts")
    print("Overall closure", df[["mesh", "recycle_err", "dM", "dE"]].abs().max())
    for subset in [df[df.ok], df[df.ok & df.solv_limit]]:
        view = subset.sort_values("Qhot").drop_duplicates("recipe")
        print(
            view[
                [
                    "recipe",
                    "N",
                    "fs",
                    "ff",
                    "R",
                    "S",
                    "U",
                    "Cy",
                    "Bz",
                    "rBz",
                    "solv1",
                    "solv2",
                    "Q1",
                    "Q2",
                    "Qhot",
                    "GJt",
                ]
            ]
            .round(5)
            .to_string(index=False)
        )


def config(r):
    d = params(r)
    for s in ["N", "fs", "ff", "M", "fg"]:
        d[s] = int(d[s])
    return d


def model(row, degree=7, alt=None):
    k = config(row)
    seed = None
    for u0 in [0.75, 0.60, 0.5, 0.4, 0.3, 0.2]:
        if u0 < k["U"] - 1.0e-8:
            break
        try:
            r, z, s = run(**dict(k, U=u0), initguess=seed, degree=degree, alt=alt)
            seed = z
        except Exception:
            try:
                r, z, s = run(**dict(k, U=u0), degree=degree, alt=alt)
                seed = z
            except Exception:
                if abs(u0 - k["U"]) < 1.0e-7:
                    raise
    assert abs(r["U"] - k["U"]) < 1.0e-6
    return r, z, s


def selected(df):
    book = []
    stages = []
    streams = []
    for g, h in df[df.ok].groupby("recipe"):
        ids = (7, 6) + recipes[g][0]
        a = inputs(ids)
        for d in h.sort_values("Qhot").to_dict("records"):
            r, z, s = model(d)
            assert abs(d["Qhot"] - r["Qhot"]) < 1.0e-6
            tpd = [check(r, u, True, den=20) for u in z]
            if min(v.min() for v in tpd) < -1.0e-6:
                print("refine rejected", g, r["Qhot"], flush=True)
                continue
            r["min_tpd"] = min(v.min() for v in tpd)
            r["basis_mass_ratio"] = (s[1][2:] @ props.loc[list(ids[2:]), "MW"].values) / (
                s[0] @ props.loc[list(ids), "MW"].values
            )
            r["s_rec"] = 1.0 - r["makeup"] / (100 * r["S"])
            book.append(r)
            print(g, config(d), r["Qhot"], flush=True)
            for j, flow in enumerate(s):
                streams.append(
                    dict(
                        recipe=g,
                        stream=[
                            "Feed",
                            "Entrainer inlet",
                            "ED distillate",
                            "ED bottoms",
                            "Regenerator distillate",
                            "Recycle",
                            "Makeup",
                        ][j],
                        kmolh=flow.sum(),
                        **{"F" + str(i): u for i, u in zip(ids, flow)},
                    )
                )
            for col, (u, p) in enumerate(zip(z, [r["P"], r["P2"]])):
                for j, w in enumerate(u):
                    liquid = w[:-2]
                    x = liquid / liquid.sum()
                    y, v, h1, h2 = detail(w, p, a)
                    lg, he = excess(x, w[-1], *a[:2])
                    vals = {
                        k + str(i): u0
                        for k, b in [("x", x), ("y", y), ("lg", lg)]
                        for i, u0 in zip(ids, b)
                    }
                    stages.append(
                        dict(
                            recipe=g,
                            tower=col + 1,
                            tray=j + 1,
                            ids="-".join(str(i) for i in ids),
                            P_kPa=p,
                            T_K=w[-1],
                            L=liquid.sum(),
                            V=w[-2],
                            hE_kJmol=he,
                            H_l=h1,
                            H_v=h2,
                            TPD=tpd[col][j],
                            **vals,
                        )
                    )
            # Total condensers must leave subcooled liquid. All intermediate
            # streams are checked for vapor oversaturation at outlet pressure.
            for idx, t, p in [
                (2, r["tc"], r["P"]),
                (4, r["tc2"], r["P2"]),
                (1, r["ts"], r["P"]),
                (0, r["tf"], r["P"]),
            ]:
                x = s[idx] / s[idx].sum()
                r["pfrac" + str(idx)] = x @ props_at(x, t, p, a)[0]
                assert r["pfrac" + str(idx)] < 1.0
            break
    save(pd.DataFrame(book).sort_values("Qhot"), "designs")
    save(pd.DataFrame(stages), "trays")
    save(pd.DataFrame(streams), "streams")


def plain():
    ids = (7, 6)
    a = inputs(ids)
    feed = np.array([50.0, 50.0])
    res = []
    for n in [28, 44, 60]:
        for rr in [1.0, 1.5, 3.0, 5.0]:
            z = column(a, 32.0, n, rr, 50.0, [(n // 2, feed, stream(feed, 298.15, a))], 301.15)
            res.append(dict(N=n, R=rr, Cy=z["D"][0] / 50, Bz=z["B"][1] / 50, Q=z["QR"] / 3600))
    save(pd.DataFrame(res), "plain")


def screening():
    rows = []
    for k, (s, x) in recipes.items():
        ids = (7, 6, *s)
        v = np.array([[0.001, 0, *np.multiply(x, 0.999)], [0, 0.001, *np.multiply(x, 0.999)]])
        p = (np.exp(evaluate(ids, v, 358.15)) * psat(ids, 358.15) * v).sum(1)
        rows.append(
            dict(recipe=k, ids="-".join(map(str, ids)), P_bz=p[1], P_cy=p[0], kept=k in pool)
        )
    save(pd.DataFrame(rows), "regeneration_check")


if __name__ == "__main__":
    df = casebook()
    summary(df)
    selected(df)
    plain()
    screening()
