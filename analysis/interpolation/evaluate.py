"""Paired linear interpolation checks on stored and freshly evaluated states.

Each test uses nodes with
the same molecule IDs, the same order of components and the same temperature.
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.linalg import helmert
from scipy.spatial import Delaunay

from analysis.paths import DATA, META, input_table
from analysis.paths import OUT as RESULTS

OUT = RESULTS / "interpolation"
TEMPS = sorted(pd.read_parquet(META / "temperatures.parquet").temperature)
GRIDS = pd.read_parquet(META / "compositions.parquet")
SYSTEMS = pd.read_parquet(META / "systems.parquet", columns=["system_id", "n_components"])
THRESHOLD = 2.0


def stencil(x, query):
    """Return vertex indices and barycentric weights, with no extrapolation."""
    n = x.shape[1]
    if n == 2:
        order = np.argsort(x[:, 0])
        right = np.searchsorted(x[order, 0], query[:, 0])
        assert (right >= 1).all() and (right < len(x)).all()
        idx = order[np.column_stack([right - 1, right])]
        a, b = x[idx, 0].T
        high = (query[:, 0] - a) / (b - a)
        coef = np.column_stack([1 - high, high])
    else:
        # Helmert rows form an orthonormal basis for the sum-zero hyperplane.
        # This gives the regular simplex metric in two or three dimensions.
        basis = helmert(n).T
        triangulation = Delaunay(x @ basis, qhull_options="Qbb Qc Qz Q12")
        assert len(np.unique(triangulation.simplices)) == len(x)
        if n == 3 and len(x) == 36:
            assert len(triangulation.simplices) == 49
            triangle = x[triangulation.simplices]
            edges = np.linalg.norm(triangle - np.roll(triangle, 1, axis=1), axis=2)
            np.testing.assert_allclose(edges, np.sqrt(2) / 10)
        z = query @ basis
        ids = triangulation.find_simplex(z)
        assert (ids >= 0).all()
        idx = triangulation.simplices[ids]
        transforms = triangulation.transform[ids]
        first = np.einsum("nij,nj->ni", transforms[:, :-1, :], z - transforms[:, -1, :])
        coef = np.column_stack([first, 1 - first.sum(axis=1)])
    assert coef.min() >= -1e-11 and coef.max() <= 1 + 1e-11
    coef = np.maximum(coef, 0)
    coef /= coef.sum(axis=1)[:, None]
    np.testing.assert_allclose(np.einsum("qn,qnd->qd", coef, x[idx]), query, atol=2e-13, rtol=0)
    return idx, coef


def matrix(grid, use, query):
    idx, weights = stencil(grid[use], query)
    vertices = np.flatnonzero(use)[idx]
    m = np.zeros((len(query), len(grid)))
    m[np.arange(len(m))[:, None], vertices] = weights
    return m, vertices, weights


def read_nodes(folder, n, grid, base, systems, shards=None):
    """Sort by both keys and require the entire molecule–composition product."""
    names = []
    chunks = []
    paths = sorted(folder.glob("*.parquet")) if shards is None else [folder / p for p in shards]
    for p in paths:
        f = pq.ParquetFile(p)
        if n == 4 and shards is None:
            sids = f.read(columns=["system_id"], use_threads=False)[0].unique().to_numpy()
            if not np.isin(sids, systems).any():
                continue
        names.append(p.name)
        r = f.read(
            columns=[
                "system_id",
                "composition_id",
                "temperature",
                "is_base",
                "mole_fractions",
                "ln_gamma",
            ],
            use_threads=False,
        )
        sid = r["system_id"].to_numpy()
        cid = r["composition_id"].to_numpy()
        assert np.all(r["temperature"].to_numpy() == float(folder.parent.name[1:-1]))
        assert np.array_equal(base[cid], r["is_base"].to_numpy())
        x = r["mole_fractions"].combine_chunks().values.to_numpy().reshape(-1, n)
        assert np.max(abs(x - grid[cid])) < 1e-14
        values = r["ln_gamma"].combine_chunks().values.to_numpy().reshape(-1, n)
        if n == 4:
            select = np.isin(sid, systems)
            sid, cid, values = sid[select], cid[select], values[select]
        chunks.append((sid, cid, values))
    sid, cid, values = (np.concatenate(parts) for parts in zip(*chunks))
    index = np.lexsort([cid, sid])
    assert np.array_equal(sid[index], np.repeat(systems, len(grid)))
    assert np.array_equal(cid[index], np.tile(np.arange(len(grid)), len(systems)))
    assert np.isfinite(values).all()
    return values[index].reshape(len(systems), len(grid), n), names


def statistics(test, n, errors, systems, temperatures, strong):
    """State carries n equally weighted components. Strong is a system–T label."""
    assert np.isfinite(errors).all()
    assert strong.shape == (len(temperatures), len(systems))
    assert errors.shape[:2] == strong.shape and errors.shape[-1] == n
    rows = []
    for group, sel in [("all", np.ones_like(strong)), ("strong", strong), ("other", ~strong)]:
        a = errors[sel]
        assert a.size > 0
        rows.append(
            [
                test,
                n,
                group,
                sel.sum(),
                a.size // n,
                a.size,
                a.mean(),
                *np.percentile(a, [50, 90, 95, 99]),
                a.max(),
            ]
        )
    return rows


def ecdf(test, n, errors):
    # Quantile coordinates, not an arbitrary sample of components.
    p = np.unique(np.r_[np.arange(1001) / 1000, [0.00001, 0.0001, 0.9999, 0.99999]])
    ordered = np.sort(errors.ravel())
    ranks = p * (len(ordered) - 1)
    low = np.floor(ranks).astype(int)
    vals = ordered[low] + (ranks - low) * (ordered[np.ceil(ranks).astype(int)] - ordered[low])
    return [(test, n, u, v) for u, v in zip(p, vals)]


def main():
    off = pd.read_parquet(input_table("interpolation/interior_evaluations.parquet"))
    summary, curves, annual, worst, controls, stencils, paired = [], [], [], [], [], [], []
    colnames = "test n group system_T_pairs states components mae p50 p90 p95 p99 max".split()
    for n in (2, 3, 4):
        src = GRIDS[GRIDS.n_components == n].sort_values("composition_id")
        assert list(src.composition_id) == list(range(len(src)))
        w = np.stack(src.weights)
        grid = w / w.sum(axis=1, keepdims=True)
        base = src.is_base.values
        qid = np.flatnonzero(~base)
        if n < 4:
            proj, idx, coef = matrix(grid, base, grid[~base])
            assert not proj[:, ~base].any()
            for j, (vertices, weights) in enumerate(zip(idx, coef)):
                stencils.append(("projection", n, -1, qid[j], vertices.tolist(), weights.tolist()))
        systems = np.sort(SYSTEMS[SYSTEMS.n_components == n].system_id.values)
        selected = np.sort(off[off.n == n].system_id.unique())
        assert len(selected) == 100 and np.isin(selected, systems).all()
        if n == 4:
            systems = selected
        take = np.searchsorted(systems, selected)
        hold = off[(off.n == n) & (off["T"] == TEMPS[0]) & (~off.control)].sort_values(
            ["system_id", "query"]
        )
        qx = np.stack(hold.mole_fractions)
        assert qx.shape == (1000, n)
        tests = [("interior", np.ones_like(base))]
        if n < 4:
            tests.append(("interior_base", base))
        operators = {}
        for test, mask in tests:
            mat, idx, coef = matrix(grid, mask, qx)
            operators[test] = mat.reshape(100, 10, len(grid))
            for sid, q, vertices, weights in zip(hold.system_id, hold["query"], idx, coef):
                stencils.append((test, n, sid, q, vertices.tolist(), weights.tolist()))
        shards = None
        blocks = {}
        for t in TEMPS:
            folder = DATA / "thermodynamics" / f"T{t:.2f}K" / f"order={n}"
            ans, shards = read_nodes(folder, n, grid, base, systems, shards if n == 4 else None)
            strong = np.max(np.abs(ans[:, base, :]), axis=(1, 2)) >= THRESHOLD
            direct = off[(off["T"] == t) & (off.n == n)].sort_values(["system_id", "query"])
            assert np.array_equal(direct.system_id.values, np.repeat(selected, 11))
            assert np.array_equal(direct["query"].values, np.tile(np.arange(11), 100))
            raw = np.stack(direct.ln_gamma).reshape(100, 11, n)
            native = np.stack(direct.mole_fractions).reshape(100, 11, n)
            np.testing.assert_allclose(native[:, 10, :], np.tile(grid[0], (100, 1)))
            np.testing.assert_allclose(native[:, :10, :].reshape(-1, n), qx)
            dev = np.abs(raw[:, 10, :] - ans[take, 0, :])
            controls.append((n, t, dev.size, dev.mean(), dev.max()))
            assert dev.max() < 1e-8
            predictions = {}
            if n < 4:
                predictions["projection"] = (proj @ ans, ans[:, ~base, :], strong, systems)
            for test, operator in operators.items():
                predictions[test] = (operator @ ans[take], raw[:, :10, :], strong[take], selected)
            for test, (pred, truth, flag, ids) in predictions.items():
                err = np.abs(pred - truth)
                if n < 4 and test == "interior":
                    orig = np.abs(predictions["interior_base"][0] - truth)
                    for k, sid in enumerate(ids):
                        paired.append(
                            (n, t, sid, orig[k].mean(), err[k].mean(), (orig[k] - err[k]).mean())
                        )
                blocks.setdefault(test, []).append((err, flag))
                annual += [
                    [t, *row] for row in statistics(test, n, err[None], ids, [t], flag[None])
                ]
                i, j, k = np.unravel_index(err.argmax(), err.shape)
                point = grid[qid[j]] if test == "projection" else native[i, j]
                sid = int(ids[i])
                worst.append(
                    (
                        test,
                        n,
                        t,
                        sid,
                        point.tolist(),
                        (sid >> (6 * int(k))) & 63,
                        truth[i, j, k],
                        pred[i, j, k],
                        err[i, j, k],
                    )
                )
            print(n, t, "checked", len(systems), "systems", flush=True)
        for test, (err_blocks, flags) in [(k, zip(*v)) for k, v in blocks.items()]:
            err = np.stack(err_blocks)
            ids = systems if test == "projection" else selected
            flag = np.stack(flags)
            summary += statistics(test, n, err, ids, TEMPS, flag)
            curves += ecdf(test, n, err)
            print(summary[-3], flush=True)
    frame = pd.DataFrame(summary, columns=colnames)
    overall = frame.query("group=='all'").set_index(["test", "n"])
    assert overall.at[("projection", 2), "states"] == 122500
    assert overall.at[("projection", 3), "states"] == 7154000
    assert (overall.loc["interior", "states"] == 5000).all()
    frame.to_csv(OUT / "summary.csv", index=False)
    for filename, rows, cols in [
        ("ecdf", curves, "test n p error".split()),
        ("by_temperature", annual, ["T", *colnames]),
        ("node_checks", controls, "n T components mae max".split()),
        ("extremes", worst, "test n T system_id x molecule_id direct interpolated error".split()),
        ("paired_interior", paired, "n T system_id mae_base mae_release reduction".split()),
    ]:
        pd.DataFrame(rows, columns=cols).to_csv(OUT / (filename + ".csv"), index=False)
    pd.DataFrame(stencils, columns="test n system_id query vertices weights".split()).to_parquet(
        OUT / "stencils.parquet", index=False
    )


if __name__ == "__main__":
    main()
