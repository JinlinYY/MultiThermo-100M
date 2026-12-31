import numpy as np
import pandas as pd

from applications.distillation.equilibrium.direct import direct
from applications.distillation.paths import out

f = pd.read_csv(out / "witness.csv")
rows = []
for ids, g in f.groupby("ids"):
    ids = list(map(int, ids.split("-")))
    x = g[["x" + str(i) for i in range(len(ids))]].to_numpy()
    w = g[["w" + str(i) for i in range(len(ids))]].to_numpy()
    t = g.T_K.values

    def compute(z):
        return np.vstack([direct(ids, z[i : i + 24], t[i : i + 24]) for i in range(0, len(z), 24)])

    l1 = compute(x)
    l2 = compute(w)
    g = g.copy()
    g["TPD_direct"] = (
        w * (np.log(np.maximum(1e-18, w)) + l2 - np.log(np.maximum(1e-18, x)) - l1)
    ).sum(1)
    rows.append(g)
b = pd.concat(rows)
print(b.groupby(["recipe", "capped", "degree"]).TPD_direct.agg(["min", "count"]))
print(b.nsmallest(6, "TPD_direct").round(6).to_string(index=False))
b.to_csv(out / "witness_checked.csv", index=False)
