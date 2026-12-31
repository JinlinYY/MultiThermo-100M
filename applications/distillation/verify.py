"""Recalculate the five nominal and five solvent-constrained designs."""

import argparse

import numpy as np
import pandas as pd

from applications.distillation.design.analyze import casebook, model
from applications.distillation.model.states import grid, save
from applications.distillation.model.surface import fit
from applications.distillation.paths import out, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recalculated",
        action="store_true",
        help="Also check the complete solvent screen and design search",
    )
    args = parser.parse_args()
    source = out if args.recalculated else reference

    def csv(file):
        return pd.read_csv(source / (file + ".csv"))

    for mode in ("designs", "capped"):
        designs = csv(mode)
        assert len(designs) == 5
        for d in designs.to_dict("records"):
            row, _, _ = model(d)
            for field in ["Qhot", "Qcool", "Cy", "Bz", "rCy", "rBz", "solv1", "solv2"]:
                assert abs(row[field] - d[field]) < 1e-6, (mode, d["recipe"], field)
    print("Recalculated 10 selected designs.")
    if not args.recalculated:
        return
    df = casebook()
    checked = csv("refined")
    assert set(checked.case) == set(df[df.ok].index)
    df["polished"] = False
    df.loc[checked.loc[checked.ok, "case"], "polished"] = True
    assert len(df) == 8640 and df.Cy.count() == 8604
    assert df.polished.sum() == 1419 and (df.polished & df.solv_limit).sum() == 949
    sel = csv("designs")
    report = csv("C_counts")
    report["final_pass"] = report.recipe.map(df[df.polished].groupby("recipe").size())
    report["final_cap_pass"] = report.recipe.map(
        df[df.polished & df.solv_limit].groupby("recipe").size()
    )
    save(report, "final_counts")
    for mode, sub in [("designs", df[df.polished]), ("capped", df[df.polished & df.solv_limit])]:
        for d in csv(mode).to_dict("records"):
            assert abs(d["Qhot"] - sub[sub.recipe == d["recipe"]].Qhot.min()) < 1e-6
    b = csv("main_screen")
    assert (b.k == 1).sum() == 48 and (b.k == 2).sum() == 3384
    for row in b.itertuples():
        ids = (7, 6) + ((row.i, row.j) if row.k == 2 else (row.i,))
        x, ln, _ = grid(ids, 3)
        test = np.array([row.xCy, row.xB, row.x1, row.x2])[: len(ids)]
        j = np.argmin(abs(x - test).sum(1))
        assert abs(x[j] - test).max() < 1.0e-12
        assert abs(ln[j, 0] - ln[j, 1] - row.L) < 1.0e-9
    a = csv("A_VLE")
    assert len(a[(a.method == "MT-grid") & a.interior]) == 33
    for ids in [(3, 4, 6), (3, 4, 6, 42), (3, 4, 6, 32), (7, 6, 48), (7, 6, 49)]:
        assert fit(ids)[2] >= 0
    s = csv("margin_settings")
    assert len(s) == 15 and s.okcap.all()
    p = csv("reflux_slice")
    assert len(p) == 15 and p.ok.sum() == 1
    assert len(csv("direct_check")) == 392
    a = sel.iloc[0]
    m = s[(s.recipe == "DD75") & (s.scale == 0)].iloc[0]
    assert abs(m.Qhot - 2.308267) < 1.0e-5
    assert abs(a.Qhot - 1.833872) < 1.0e-5
    assert round((1 - a.Qhot / sel[sel.recipe == "DMF"].Qhot.iloc[0]) * 100, 2) == 7.51
    print(report.to_string(index=False))
    print("Solvent screen and design counts verified.")


if __name__ == "__main__":
    main()
