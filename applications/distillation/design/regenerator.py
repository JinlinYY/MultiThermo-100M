"""One-at-a-time changes at the two highlighted designs. Separate from the 8,640-case search."""

import pandas as pd

from applications.distillation.design.analyze import config, model
from applications.distillation.model.column import props_at
from applications.distillation.model.process import check, recipes
from applications.distillation.model.states import save
from applications.distillation.model.surface import inputs
from applications.distillation.paths import out


def extra():
    base = pd.read_csv(out / "designs.csv").iloc[0].to_dict()
    m = pd.read_csv(out / "margin_settings.csv")
    high = m[(m.recipe == "DD75") & (m.scale == 0)].iloc[0].to_dict()
    b = []
    for key, d in [("nominal", base), ("margin", high)]:
        for test, vals in [
            ("N2", [(n, round(0.6 * n), d["P2"]) for n in (8, 12, 16, 20, 24, 28)]),
            ("P2", [(20, 12, p) for p in (6.0, 6.4, 6.8, 7.2)]),
        ]:
            for n, fg, p in vals:
                for u in [0.2, 0.3, 0.4, 0.5, 0.6, 0.75] if test == "N2" else [d["U"]]:
                    k = dict(config(d), M=n, fg=fg, P2=p, U=u)
                    try:
                        r, z, s = model(k)
                        cap = props_at(
                            s[4] / sum(s[4]),
                            r["tc2"],
                            r["P2"],
                            inputs((7, 6) + recipes[k["recipe"]][0]),
                        )[0]
                        r["liquid_cond2"] = float(s[4] @ cap / s[4].sum()) < 1
                        if r["Cy"] >= 0.98999 and r["Bz"] >= 0.98999 and r["T2max"] <= 358.15:
                            tp = check(r, z[1], True, 20)
                            r["rgTPD"] = tp.min()
                        b.append(dict(r, test=test, variant=key, status="solved"))
                    except Exception as e:
                        b.append(dict(k, test=test, variant=key, status=str(e)))
    f = pd.DataFrame(b)
    save(f, "regenerator_sweep")
    print(
        f[((f.U == 0.3) & (f.variant == "nominal")) | ((f.U == 0.6) & (f.variant == "margin"))][
            [
                "test",
                "recipe",
                "P2",
                "M",
                "fg",
                "U",
                "Cy",
                "Bz",
                "solv2",
                "Qhot",
                "T2max",
                "rgTPD",
                "liquid_cond2",
            ]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    extra()
