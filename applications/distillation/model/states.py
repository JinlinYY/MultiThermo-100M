"""Look up thermodynamic states in the requested component order."""

from functools import lru_cache
from itertools import combinations

import numpy as np
import pandas as pd

from applications.distillation.paths import data, out, root

mol = pd.read_csv(root / "data/metadata/molecules.csv").set_index("molecule_id")
full = out / "screening_states.npz"
with np.load(full if full.exists() else data / "design_states.npz") as states:
    A = {k: states[k] for k in states.files if not k.startswith("y")}
    cache = {n: states[f"y{n}"] for n in range(1, 5)}
T = A["T"]
nt = np.zeros((51, 51, 5))
for row in pd.read_csv(data / "nrtl.csv").itertuples(index=False):
    nt[row.first, row.second, row.temperature_id] = row.tau12
    nt[row.second, row.first, row.temperature_id] = row.tau21


@lru_cache(None)
def order(ids):
    n = len(ids)
    idx = np.argsort(ids)
    key = sum(int(ids[j]) << (6 * i) for i, j in enumerate(idx))
    a = A[f"id{n}"]
    loc = np.searchsorted(a, key)
    if loc == len(a) or a[loc] != key:
        raise KeyError(
            f"System {ids} is outside the design subset. Run python -m applications.distillation.prepare for the full screening panel."
        )
    return n, loc, np.argsort(idx)


def grid(ids, it):
    n, loc, back = order(tuple(ids))
    d = cache[n][loc, it]
    return A[f"x{n}"][:, back], d[:, back], d[:, n]


def full(ids, it):
    """All points on simplex, including same-T lower-dimensional faces."""
    n = len(ids)
    z = []
    g = []
    for k in range(1, n + 1):
        for p in combinations(range(n), k):
            w, _, ge = grid(tuple(ids[j] for j in p), it)
            x = np.zeros((len(w), n))
            x[:, p] = w
            z.append(x)
            g.append(ge + (w * np.log(w)).sum(1))
    return np.vstack(z), np.concatenate(g)


def nrtl(ids, it, x):
    tau = nt[np.ix_(ids, ids)][:, :, it]
    G = np.exp(-float(A["alpha"]) * tau)
    d = x @ G
    a = (x @ (G * tau)) / d
    return a + (x / d) @ (G * tau).T - (x / d * a) @ G.T


def save(df, name):
    df.to_csv(out / (name + ".csv"), index=False, float_format="%.12g")
