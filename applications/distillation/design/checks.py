"""Make the reflux slice, additional flows, formula checks and compact source tables."""

import pandas as pd
from scipy.stats import spearmanr

from applications.distillation.design.analyze import casebook, config, model
from applications.distillation.model.column import detail, excess, props_at
from applications.distillation.model.process import recipes, run
from applications.distillation.model.states import save
from applications.distillation.model.surface import inputs
from applications.distillation.paths import data, out
from applications.distillation.sensitivity.margin import stress_alt
from applications.distillation.sensitivity.volatility import assessed


def refine():
    q = casebook()
    q = q[(q.recipe == "DD50") & (q.U == 0.30) & (q.S == 1.50) & (q.fs == 20) & (q.R <= 1.15)]
    rows = []
    for d in q.to_dict("records"):
        rr = assessed(*model(d))
        assert abs(rr["Cy"] - d["Cy"]) < 1e-6
        rows.append(rr)
    rows = pd.DataFrame(rows)
    print(rows[["N", "R", "Cy", "minTPD", "phaseok"]].round(6).to_string(index=False))
    save(rows, "reflux_slice")


def secondary():
    tr = []
    ss = []
    for kind, src in [
        ("cap", pd.read_csv(out / "capped.csv")),
        ("margin", pd.read_csv(out / "margin_settings.csv")),
    ]:
        for d in src.to_dict("records"):
            k = config(d)
            g = k["recipe"]
            ids = (7, 6) + recipes[g][0]
            f = d.get("scale", 0.0)
            a = inputs(ids) if kind == "cap" else stress_alt(g, f)
            if kind == "cap":
                r, z, s = model(d)
            else:
                r, z, s = run(**k, alt=a)
            assert abs(r["Qhot"] - d["Qhot"]) < 1e-6
            for idx, t, p in [
                (2, r["tc"], r["P"]),
                (4, r["tc2"], r["P2"]),
                (1, r["ts"], r["P"]),
                (0, r["tf"], r["P"]),
            ]:
                xx = s[idx] / s[idx].sum()
                assert xx @ props_at(xx, t, p, a)[0] < 1.0
            for j, flow in enumerate(s):
                ss.append(
                    dict(
                        variant=kind,
                        recipe=g,
                        scale=f,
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
                    tr.append(
                        dict(
                            variant=kind,
                            recipe=g,
                            scale=f,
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
                            **vals,
                        )
                    )
    save(pd.DataFrame(tr), "extra_trays")
    save(pd.DataFrame(ss), "extra_streams")


def audits():
    b = pd.read_csv(out / "B_blends.csv")
    sg = pd.read_csv(out / "B_singles.csv")

    def keep(f):
        return f[(f["T"] == 338.15) & (f.xCy == 0.3) & (f.xB == 0.3)]

    save(pd.concat([keep(sg), keep(b)], ignore_index=True), "main_screen")
    rows = []
    for (temp, xcy, xb), d in b.groupby(["T", "xCy", "xB"]):
        for subgroup, g in [("all", d), ("high_bp", d[d.high_bp])]:
            z = g[g.comparable]
            top = set(z.nlargest(5, "alpha").index)
            lo = set(z.nlargest(5, "nrtl").index)
            rows.append(
                dict(
                    T=temp,
                    xCy=xcy,
                    xB=xb,
                    group=subgroup,
                    total=len(g),
                    no_flag=g.pass_grid.sum(),
                    comparable=len(z),
                    gain_gt0=(z.gain > 0).sum(),
                    gain_gt1pct=(z.gain > 0.01).sum(),
                    spearman=spearmanr(z.alpha, z.nrtl).statistic,
                    overlap5=len(top & lo),
                    loss_pct=100 * (1 - z.loc[z.nrtl.idxmax(), "alpha"] / z.alpha.max()),
                )
            )
    a = pd.DataFrame(rows)
    print(keep(a).to_string(index=False))
    save(a, "screen_summary")
    v = pd.read_csv(out / "A_VLE.csv")
    tables = []
    meas = pd.read_csv(data / "experimental.csv")
    v = v.merge(meas, on=["point", "study"])
    v["abs_kPa"] = abs(v.p - v.pred)
    for j, cn in enumerate(["EtOH", "Acetone", "Benzene", "Fourth"]):
        v["err_" + cn] = abs(v["yp" + str(j + 1)] - v["y" + cn])
    for tag, y in [("interior", v[v.interior]), ("all", v[v.method != "MT-grid"])]:
        for (st, m), h in y.groupby(["study", "method"]):
            tables.append(
                dict(
                    sample=tag,
                    study=st,
                    method=m,
                    n=len(h),
                    **h[
                        [
                            "abs_kPa",
                            "ape",
                            "mae_y",
                            "err_EtOH",
                            "err_Acetone",
                            "err_Benzene",
                            "err_Fourth",
                        ]
                    ]
                    .mean()
                    .to_dict(),
                )
            )
    save(pd.DataFrame(tables), "validation_summary")
    print(pd.DataFrame(tables).query("method=='MT-grid'").to_string(index=False))
    s = pd.read_csv(out / "designs.csv")
    tr = pd.read_csv(out / "trays.csv")
    for d in s.itertuples():
        assert abs(d.Qhot - d.Q1 - d.Q2) < 1.0e-8
        assert abs(d.Qcool - d.Qc1 - d.Qc2 + d.Qadj) < 1.0e-8
        assert d.rCy >= 0.99 and d.rBz >= 0.99 and d.Cy >= 0.99 and d.Bz >= 0.99
        t = tr[tr.recipe == d.recipe]
        assert len(t) == d.N + d.M
        for x in ["x", "y"]:
            assert abs(t.filter(regex="^" + x + r"\d+$").sum(axis=1) - 1).max() < 1e-8
        assert len(t[t.tower == 1]) == d.N and len(t[t.tower == 2]) == d.M
        assert min(t.T_K) >= 278.15 and max(t.T_K) <= 358.15
    print("All design ledger checks passed")


if __name__ == "__main__":
    audits()
    secondary()
    refine()
