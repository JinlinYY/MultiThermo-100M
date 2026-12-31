from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from applications.distillation.model.states import T, full, grid, nrtl, save
from applications.distillation.paths import data, out

if not (out / "screening_states.npz").exists():
    raise FileNotFoundError(
        "Run python -m applications.distillation.prepare before screening all 48 solvents."
    )
props = pd.read_csv(data / "props.csv").set_index("id")
Pco = props.filter(regex=r"^lnp\d+$").to_numpy()
sol = tuple(i for i in range(1, 51) if i not in (6, 7))
eligible = {int(i) for i, r in props.iterrows() if r.Tb >= 420 and r.Tm <= 298.15}
print("Tb>=420 K and Tm<=298.15 K", eligible)
conds = [(3, 3), (2, 4), (4, 2), (4, 4), (2, 2), (1, 1)]
rows = []
for it in [3, 2, 4]:
    t = T[it]
    pp = np.exp(np.polynomial.polynomial.polyval((t - 318.15) / 40, Pco.T))
    for k in [0, 1, 2]:
        for s in combinations(sol, k):
            ids = (7, 6) + s
            x, g, _ = grid(ids, it)
            if not k:
                ok = np.array([np.min(abs(x[:, 0] - a / (a + b))) for a, b in conds])
                assert max(ok) < 1e-12
                use = np.unique([np.argmin(abs(x[:, 0] - a / (a + b))) for a, b in conds])
            else:
                test = x * 10
                use = np.flatnonzero(
                    (abs(test - np.rint(test)).max(1) < 1e-10)
                    & np.array([tuple(c) in conds for c in np.rint(test[:, :2]).astype(int)])
                )
            x = x[use]
            g = g[use]
            w, h = full(ids, it)
            tpd = (h[:, None] - w @ (np.log(x) + g).T).min(0)
            gn = nrtl(ids, it, x)
            pv = pp[np.array(ids) - 1]
            p = x * np.exp(g) * pv
            yi = p / p.sum(1, keepdims=True)
            for j, z in enumerate(x):
                log_ratio = g[j, 0] - g[j, 1]
                rows.append(
                    [
                        t,
                        *(s + (0,) * (2 - k)),
                        k,
                        *tuple(z),
                        *([0] * (2 - k)),
                        log_ratio,
                        np.exp(log_ratio) * pv[0] / pv[1],
                        np.exp(gn[j, 0] - gn[j, 1]) * pv[0] / pv[1],
                        tpd[j],
                        tpd[j] >= -1e-6,
                        set(s) <= eligible,
                        p[j].sum(),
                        yi[j, 0],
                        yi[j, 2:].sum(),
                    ]
                )
df = pd.DataFrame(
    rows, columns="T i j k xCy xB x1 x2 L alpha nrtl minTPD pass_grid high_bp P yCy ySol".split()
)
df["xS"] = (df.x1 + df.x2).round(2)
sg = df[df.k == 1].set_index(["T", "xCy", "xB", "i"])
pairs = df[df.k == 2].copy()
for v in ("alpha", "pass_grid"):
    for u in ["i", "j"]:
        pairs[u + "_" + v] = (
            sg[v].reindex(pd.MultiIndex.from_frame(pairs[["T", "xCy", "xB", u]])).values
        )
pairs["gain"] = pairs.alpha / pairs[["i_alpha", "j_alpha"]].max(axis=1) - 1
pairs["delta_linear"] = (
    np.log(pairs.alpha)
    - (pairs.x1 * np.log(pairs.i_alpha) + pairs.x2 * np.log(pairs.j_alpha)) / pairs.xS
)
pairs["comparable"] = pairs.pass_grid & pairs.i_pass_grid & pairs.j_pass_grid
save(df[df.k < 2], "B_singles")
save(pairs, "B_blends")


def main_condition(f):
    return f[(f["T"] == 338.15) & (f.xCy == 0.30) & (f.xB == 0.30)]


u = main_condition(df[df.k == 1])
v = main_condition(pairs)
print(
    u[(u.high_bp) | (u.alpha > 1.4)]
    .sort_values("alpha", ascending=False)
    .round(4)
    .to_string(index=False)
)
for high in [False, True]:
    b = v[v.high_bp] if high else v
    a = b[b.comparable]
    print(
        "pool",
        high,
        len(b),
        b.pass_grid.sum(),
        len(a),
        (a.gain > 0).sum(),
        (a.gain > 0.01).sum(),
        spearmanr(a.nrtl, a.alpha).statistic,
    )
    print(
        a.nlargest(6, "alpha")[["i", "j", "x1", "alpha", "nrtl", "gain", "delta_linear", "ySol"]]
        .round(5)
        .to_string(index=False)
    )
    print(
        a.nlargest(3, "gain")[["i", "j", "x1", "alpha", "gain", "ySol"]]
        .round(5)
        .to_string(index=False)
    )
print(v[(v.i >= 48)].round(4).to_string(index=False))
