"""B2 physical baselines and B1 paired propagation. No learned target parameters."""

from functools import lru_cache
from itertools import combinations

import numpy as np
import pandas as pd

from benchmarks.baselines.fit import ALPHA, OUT
from benchmarks.common import RESULTS, SPLITS, grid, labels, partition, systems
from benchmarks.evaluation.metrics import Score, bootstrap
from benchmarks.splits import indices


def pack(f, ell, x):
    np.testing.assert_allclose((x * ell).sum(-1), f, atol=1e-11, rtol=1e-11)
    return np.concatenate([ell, f[..., None]], axis=-1)


def rk(x, params):
    """params maps (i,j) to [system,temp,degree+1] with directed odd coefficients."""
    f = np.zeros((*next(iter(params.values())).shape[:2], len(x)))
    grad = np.zeros((*f.shape, x.shape[1]))
    for (i, j), coef in params.items():
        a, b = x[:, i], x[:, j]
        z = a - b
        power = np.arange(coef.shape[-1])[:, None]
        poly = coef @ z**power
        deriv = coef @ (power * z ** np.maximum(power - 1, 0))
        f += a * b * poly
        grad[..., i] += b * poly + a * b * deriv
        grad[..., j] += a * poly - a * b * deriv
    ell = grad + (f - (x * grad).sum(-1))[..., None]
    return pack(f, ell, x)


def nrtl(x, tau):
    """tau[s,t,i,j] is directed. Local means are weighted over the first species index."""
    g = np.exp(-ALPHA * tau)
    denom = x @ g
    local = (x @ (tau * g)) / denom
    weights = x / denom
    ell = local + weights @ (tau * g).swapaxes(-1, -2) - (weights * local) @ g.swapaxes(-1, -2)
    return pack((x * local).sum(-1), ell, x)


def kohler(x, pairs):
    """A pair value is (...,composition,[ell_i,ell_j,f]) at its normalized composition."""
    f = np.zeros(next(iter(pairs.values())).shape[:-1])
    ell = np.zeros((*f.shape, x.shape[1]))
    for (i, j), v in pairs.items():
        s = x[:, i] + x[:, j]
        f += s * s * v[..., 2]
        ell[..., i] += s * (v[..., 2] + v[..., 0])
        ell[..., j] += s * (v[..., 2] + v[..., 1])
    return pack(f, ell - f[..., None], x)


@lru_cache(None)
def binary_table(method):
    if method == "kohler":
        return labels(2)
    if method in ("linear", "rbf"):
        base = grid(2)[2]
        tab = np.array(labels(2))
        tab[:, :, ~base] = np.load(SPLITS / "spatial2.npz")[method] @ tab[:, :, base]
        return tab
    df = pd.read_parquet(OUT / f"{method}.parquet")
    assert np.array_equal(df.system_id, np.repeat(systems(2)[0], 5))
    assert np.array_equal(df.temperature_id, np.tile(np.arange(5), 1225))
    columns = (
        ["tau12", "tau21"] if method == "nrtl" else [f"A{k}" for k in range(int(method[-1]) + 1)]
    )
    return df[columns].to_numpy().reshape(1225, 5, -1)


@lru_cache(None)
def subgrid(n, pos):
    w = grid(n)[0][:, pos]
    w = w // np.gcd.reduce(w, axis=1, keepdims=True)
    pair = {tuple(key): i for i, key in enumerate(grid(2)[0])}
    return np.array([pair[tuple(row)] for row in w])


def evaluate(n, rows, method):
    x = grid(n)[1]
    if method == "ideal":
        return np.zeros((len(rows), 5, len(x), n + 1))
    mol = systems(n)[1][rows]
    tab = binary_table(method)
    pairs = {}
    if method == "nrtl":
        tau = np.zeros((len(rows), 5, n, n))
    for pos in combinations(range(n), 2):
        idx = indices(2, pos, mol)
        i, j = pos
        if method == "nrtl":
            tau[:, :, i, j], tau[:, :, j, i] = tab[idx, :, 0], tab[idx, :, 1]
        elif method.startswith("rk"):
            pairs[pos] = tab[idx]
        else:
            pairs[pos] = tab[idx][:, :, subgrid(n, pos)]
    if method == "nrtl":
        return nrtl(x, tau)
    if method.startswith("rk"):
        return rk(x, pairs)
    if method == "kohler":
        return kohler(x, pairs)
    # Only f is used for propagation of independently interpolated binary curves.
    return sum((x[:, i] + x[:, j]) ** 2 * v[..., 2] for (i, j), v in pairs.items())


def propagation(n, rows):
    base = grid(n)[2]
    missing = np.any([~grid(2)[2][subgrid(n, p)] for p in combinations(range(n), 2)], axis=0)[base]
    exact, linear, rbf = (np.empty((len(rows), 5, int(base.sum()))) for _ in range(3))
    for i in range(0, len(rows), 384):
        sl = slice(i, i + 384)
        block = rows[sl]
        ref = labels(n)[block][..., base, -1]
        exact[sl] = evaluate(n, block, "kohler")[..., base, -1] - ref
        for method, d in (("linear", linear), ("rbf", rbf)):
            d[sl] = evaluate(n, block, method)[..., base] - ref
            assert np.max(abs(d[sl][:, :, ~missing] - exact[sl][:, :, ~missing])) < 1e-12
    records = []
    for method, alt in (("linear", linear), ("rbf", rbf)):
        for group, mask in (("all", slice(None)), ("missing", missing)):
            a, b = alt[:, :, mask], exact[:, :, mask]
            d, g = abs(a - b), abs(a) - abs(b)
            paired = bootstrap(g.mean((1, 2))[:, None])[0]
            records.append(
                dict(
                    n=n,
                    method=method,
                    group=group,
                    count=g.size,
                    exact=abs(b).mean(),
                    interpolated=abs(a).mean(),
                    D=d.mean(),
                    D_p95=np.percentile(d, 95),
                    D_p99=np.percentile(d, 99),
                    D_max=d.max(),
                    G=paired[0],
                    lo=paired[1],
                    hi=paired[2],
                    improved=(g > 0).mean(),
                )
            )
            pd.DataFrame(
                dict(
                    system_id=np.repeat(systems(n)[0][rows], 5),
                    temperature_id=np.tile(np.arange(5), len(rows)),
                    D=d.mean(-1).ravel(),
                    G=g.mean(-1).ravel(),
                    exact=abs(b).mean(-1).ravel(),
                    interpolated=abs(a).mean(-1).ravel(),
                )
            ).to_parquet(RESULTS / f"B1/parent{n}_{method}_{group}.parquet", index=False)
    pd.DataFrame(records).to_csv(RESULTS / f"B1/parent{n}.csv", index=False)
    print(records[0])


def check():
    """Finite differences of total excess Gibbs energy on continuous synthetic curves."""
    from benchmarks.baselines.fit import nrtl_binary

    rng = np.random.default_rng(17)
    for n in (2, 3, 4):
        x = rng.dirichlet(np.ones(n), 12)
        tau = rng.normal(size=(1, 1, n, n))
        tau[0, 0, np.arange(n), np.arange(n)] = 0
        pars = {p: rng.normal(size=(1, 1, 4)) for p in combinations(range(n), 2)}

        def analytic_k(z, params):
            curves = {
                p: rk(z[:, p] / z[:, p].sum(1, keepdims=True), {(0, 1): v})
                for p, v in params.items()
            }
            return kohler(z, curves)

        perm = rng.permutation(n)
        swapped = {}
        for i, j in pars:
            u, v = perm[i], perm[j]
            swapped[i, j] = pars[min(u, v), max(u, v)] * (1 if u < v else np.array([1, -1, 1, -1]))
        for fun, arg, other in [
            (rk, pars, swapped),
            (analytic_k, pars, swapped),
            (nrtl, tau, tau[:, :, perm][:, :, :, perm]),
        ]:
            y = fun(x, arg)[0, 0]
            np.testing.assert_allclose(
                fun(x[:, perm], other)[0, 0], y[:, np.r_[perm, n]], atol=1e-12
            )

            def total(m):
                k = m.sum(1, keepdims=True)
                return fun(m / k, arg)[0, 0, :, -1] * k[:, 0]

            h = 1e-6
            for i, e in enumerate(np.eye(n)):
                deriv = (total(x + h * e) - total(x - h * e)) / (2 * h)
                np.testing.assert_allclose(deriv, y[:, i], atol=2e-8)
        if n == 2:
            np.testing.assert_allclose(
                nrtl(x, tau)[0, 0, :, :2],
                nrtl_binary(tau[0, 0, [0, 1], [1, 0]], x),
                atol=1e-12,
            )
            np.testing.assert_allclose(analytic_k(x, pars), rk(x, pars), atol=1e-12)
    np.testing.assert_allclose(
        evaluate(2, partition(2, "train")[:10], "kohler"),
        labels(2)[partition(2, "train")[:10]],
        atol=1e-12,
    )
    print("Derivative, permutation and binary checks passed.")


if __name__ == "__main__":
    check()
    for order in (3, 4):
        rows = partition(order, "test")
        propagation(order, rows)
        for model in ("ideal", "kohler", "rk0", "rk1", "rk2", "rk3", "nrtl"):
            score = Score(f"B2/{model}_{order}", order, rows)
            for i in range(0, len(rows), 384):
                block = rows[i : i + 384]
                score.add(labels(order)[block], evaluate(order, block, model))
            score.finish()
