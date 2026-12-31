"""Fit a homogeneous polynomial gE/RT. Positive-composition partial molar derivatives are the training labels."""

from functools import lru_cache
from itertools import combinations, combinations_with_replacement

import numpy as np
import pandas as pd
from numpy.polynomial.polynomial import polyval
from scipy.special import factorial

from applications.distillation.model.states import T, grid, nrtl
from applications.distillation.paths import data

props = pd.read_csv(data / "props.csv").set_index("id")
Rgas = 0.008314462618


def pure(ids, ty):
    return props.loc[list(ids)].filter(regex="^" + ty + r"\d+$").values.copy()


def psat(ids, t):
    return np.exp(polyval((np.asarray(t) - 318.15) / 40, pure(ids, "lnp").T).T)


def basis(n, m):
    d = np.array([np.bincount(c, minlength=n) for c in combinations_with_replacement(range(n), m)])
    return d[d.max(axis=1) < m]


def jac(X, E):
    # d(n GE/RT)/dni = (1-m) f + d f /dxi for each degree m monomial.
    m = E[0].sum()
    v = X[:, None, :] ** E
    h = X[:, None, :] ** np.maximum(E - 1, 0) * E
    part = np.empty_like(h)
    for i in range(X.shape[1]):
        tmp = v.copy()
        tmp[:, :, i] = h[:, :, i]
        part[:, :, i] = tmp.prod(2)
    return (part + (1 - m) * v.prod(2, keepdims=True)).transpose(0, 2, 1)


@lru_cache(None)
def fit(ids, m=7, order=None, source="MT"):
    n = len(ids)
    ex = basis(n, m)
    # Bernstein scaling. Fit all present-species ln(gamma) on every selected face.
    mult = factorial(m) / factorial(ex).prod(1)
    blocks = []
    targets = []
    for k in range(2, (order or n) + 1):
        for p in combinations(range(n), k):
            sub = tuple(ids[j] for j in p)
            x = grid(sub, 0)[0]
            z = np.zeros((len(x), n))
            z[:, p] = x
            b = jac(z, ex)[:, p, :].reshape(-1, len(ex))
            blocks.append(b * mult)
            assert source in ["MT", "NRTL"]
            targets.append(
                np.stack(
                    [
                        (grid(sub, it)[1] if source == "MT" else nrtl(sub, it, x)).ravel()
                        for it in range(5)
                    ],
                    axis=1,
                )
            )
    a = np.vstack(blocks)
    y = np.vstack(targets)
    if order is not None and order < n:
        # Face-only model uses a lower degree without undetermined pure interior terms.
        assert np.all(a.any(axis=0))
    c, _, rank, _ = np.linalg.lstsq(a, y, rcond=1e-12)
    assert rank == len(ex)
    qt = (T - 318.15) / 40
    ct = np.polynomial.polynomial.polyfit(qt, c.T, 3).T
    pred = a @ ct @ np.vander(qt, 4, increasing=True).T
    err = abs(pred - y)
    mae = err.mean()
    return ex, np.ascontiguousarray(ct * mult[:, None]), mae, err.max()


def evaluate(ids, x, t, m=7):
    e, c, *_ = fit(tuple(ids), m)
    return jac(np.atleast_2d(x), e) @ polyval((t - 318.15) / 40, c.T)


def inputs(ids, m=7):
    e, c, *_ = fit(tuple(ids), m)
    return e, c, pure(ids, "lnp"), pure(ids, "cp"), pure(ids, "hv")


if __name__ == "__main__":
    for ids in [(7, 6, 48), (7, 6, 49), (7, 6, 50), (7, 6, 48, 49), (7, 6, 48, 50), (7, 6, 49, 50)]:
        print(ids, fit(ids)[2:], psat(ids, 338.15))
        # Bubble pressure for benzene-rich regeneration overhead and solvent bottoms.
        for z in [0.02, 0.05, 0.10, 0.15, 0.2]:
            x = np.r_[0, z, np.full(len(ids) - 2, (1 - z) / (len(ids) - 2))]
            print(
                z,
                round(np.sum(x * np.exp(evaluate(ids, x, 358.15)) * psat(ids, 358.15)), 2),
                end="  ",
            )
        print()
