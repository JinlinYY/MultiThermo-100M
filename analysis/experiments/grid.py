"""Select measured endpoints inside the ternary composition grid."""

import ast

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.interpolate import LinearNDInterpolator

from analysis.paths import DATA, OUT, input_table

out = OUT / "experiments"
a = pd.read_csv(input_table("experiments/ties.csv"))
a = a[a["T"].isin([278.15, 298.15, 318.15, 338.15, 358.15])]
a = a[
    a[["alpha", "beta"]].map(lambda x: min(ast.literal_eval(x)) >= 0.099999999).all(axis=1)
].copy()
for t, g in a.groupby("T"):
    directory = DATA / f"thermodynamics/T{t:.2f}K/order=3"
    db = ds.dataset(directory, format="parquet")
    ids = {s: sum(i << (6 * j) for j, i in enumerate(ast.literal_eval(s))) for s in g.ids.unique()}
    data = (
        db.to_table(
            columns=["system_id", "mole_fractions", "ln_gamma", "composition_id"],
            filter=ds.field("system_id").isin(list(ids.values())),
        )
        .to_pandas()
        .sort_values("composition_id")
    )
    for s, v in g.groupby("ids"):
        b = data[data.system_id == ids[s]]
        assert len(b) == 109
        interp = LinearNDInterpolator(np.stack(b.mole_fractions)[:, :2], np.stack(b.ln_gamma))

        def loga(k):
            x = np.stack(v[k].map(ast.literal_eval))
            return np.log(x) + interp(x[:, :2])

        a.loc[v.index, "grid"] = abs(loga("alpha") - loga("beta")).mean(1)
assert a.grid.notna().all()
a.to_csv(out / "grid_lle.csv", index=False)
print(
    len(a),
    a.ids.nunique(),
    a.doi.nunique(),
    a["T"].unique(),
    a[["model", "grid", "ideal"]].mean(),
    abs(a.grid - a.model).mean(),
)
