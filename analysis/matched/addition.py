"""Compare a ternary mixture with each quaternary extension at a fixed mole ratio."""

import os
from concurrent.futures import ThreadPoolExecutor

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from analysis.paths import DATA, META
from analysis.paths import OUT as RESULTS

pa.set_cpu_count(1)
pa.set_io_thread_count(1)


OUT = RESULTS / "matched"
DOSES = np.array([0.1, 0.4, 0.7])
TEMPS = [298.15, 278.15, 318.15, 338.15, 358.15]
KEEP = np.array([[j for j in range(4) if j != d] for d in range(4)])
COLS = ["system_id", "composition_id", "temperature", "mole_fractions", "ln_gamma", "is_base"]


def metadata():
    tables = {
        key: pd.read_parquet(META / (key + ".parquet"))
        for key in ("molecules", "systems", "compositions", "projection_templates")
    }
    molecules = tables["molecules"].set_index("molecule_id").sort_index()
    assert molecules.index.tolist() == list(range(1, 51))
    sids, mids = {}, {}
    for n, count in ((3, 19600), (4, 230300)):
        s = tables["systems"]
        s = s[s.n_components == n].sort_values("system_id")
        sids[n] = s.system_id.to_numpy()
        mids[n] = np.stack(s.molecule_ids).astype(np.int16)
        assert len(s) == s.system_id.nunique() == count
        assert np.all(np.diff(mids[n], axis=1) > 0)
        assert mids[n].min() == 1 and mids[n].max() == 50
        assert np.unique(mids[n], axis=0).shape[0] == count
    # A direct lookup by ordered molecule IDs, independent of file and system order.
    index = np.full((51, 51, 51), -1, dtype=np.int32)
    index[tuple(mids[3].T)] = np.arange(len(sids[3]))
    parents = mids[4][:, KEEP]
    ternary = index[tuple(parents.transpose(2, 0, 1))]
    assert (ternary >= 0).all() and np.array_equal(mids[3][ternary], parents)
    assert (np.bincount(ternary.ravel()) == 47).all()
    assert (np.bincount(mids[4].ravel())[1:] == 18424).all()
    # Check the subset template against the nominal rational weights at each dose.
    grid = tables["compositions"]
    proj = tables["projection_templates"]
    lookup, xgrid, base = {}, {}, {}
    for n, count in ((3, 109), (4, 84)):
        g = grid[grid.n_components == n].sort_values("composition_id")
        assert g.composition_id.tolist() == list(range(count))
        lookup[n] = {tuple(w): i for i, w in enumerate(g.weights)}
        w = np.stack(g.weights)
        xgrid[n] = w / w.sum(axis=1, keepdims=True)
        base[n] = g.is_base.to_numpy()
    target = lookup[3][(1, 1, 1)]
    assert not base[3][target]
    qcodes = np.full((84, 2), -1, dtype=int)
    for d in range(4):
        for k, (other, added) in enumerate(((3, 1), (1, 2), (1, 7))):
            w = [other] * 4
            w[d] = added
            code = lookup[4][tuple(w)]
            assert base[4][code] and xgrid[4][code, d] == DOSES[k]
            p = proj[(proj.n_components == 4) & (proj.composition_id == code)]
            p = p[p.positions.map(lambda a: np.array_equal(a, KEEP[d]))]
            assert p.subset_composition_id.item() == target
            assert p.weight_num.item() * sum(w) == p.weight_den.item() * 3 * other
            qcodes[code] = [k, d]
    assert (qcodes[:, 0] >= 0).sum() == 12
    return molecules, sids, mids, ternary, target, qcodes, xgrid, base


def extract(T, n, executor, sids, target, qcodes, xgrid, base):
    """Stream selected rows and validate composition, temperature, and uniqueness."""
    folder = DATA / "thermodynamics" / f"T{T:.2f}K" / f"order={n}"
    files = sorted(folder.glob("*.parquet"))
    shape = (len(sids[n]),) if n == 3 else (3, len(sids[n]), 4)
    values = np.full((*shape, 3), np.nan)
    seen = np.zeros(shape, dtype=np.int32)

    def read(path):
        p = pq.ParquetFile(path).read(columns=COLS, use_threads=False)
        code = p["composition_id"].to_numpy()
        sel = np.flatnonzero(code == target if n == 3 else qcodes[code, 0] >= 0)
        code = code[sel]
        assert (p["temperature"].to_numpy()[sel] == T).all()
        assert (p["is_base"].to_numpy()[sel] == base[n][code]).all()
        ids = p["system_id"].to_numpy()[sel]
        i = np.searchsorted(sids[n], ids)
        assert (sids[n][i] == ids).all()

        def vector(name):
            arr = p[name].combine_chunks()
            assert arr.null_count == arr.values.null_count == 0
            assert (np.diff(arr.offsets.to_numpy()) == n).all()
            return arr.values.to_numpy().reshape(-1, n)[sel]

        assert (abs(vector("mole_fractions") - xgrid[n][code]) < 1e-14).all()
        val = vector("ln_gamma")
        if n == 3:
            return (i,), val
        k, d = qcodes[code].T
        return (k, i, d), np.take_along_axis(val, KEEP[d], axis=1)

    for offset in range(0, len(files), 96):
        for idx, val in executor.map(read, files[offset : offset + 96]):
            np.add.at(seen, idx, 1)
            values[idx] = val
    assert (seen == 1).all() and np.isfinite(values).all()
    return values


def stats(v):
    a = np.abs(v)
    q = np.quantile(a, [0.5, 0.9, 0.95], method="linear")
    return dict(
        n=v.size,
        median=q[0],
        p90=q[1],
        p95=q[2],
        mean=a.mean(),
        maximum=a.max(),
        signed_mean=v.mean(),
        positive_fraction=(v > 0).mean(),
    )


def main():
    mols, sids, mids, ternary, target, qcodes, xgrid, base = metadata()
    names = mols.name.to_dict()
    groups = mols.functional_group
    response, classes, extremes, examples, tempcheck, dosecheck = [], [], [], [], [], []
    masks = {
        group: np.isin(mids[4], groups.index[groups == group]) for group in sorted(groups.unique())
    }
    assert np.all(sum(masks.values()) == 1)

    def trace(T, s, d, r, dose=None):
        ref = ternary[s, d]
        cur = mids[3][ref, r]
        return dict(
            T=T,
            x_D=0 if dose is None else DOSES[dose],
            system_id=sids[4][s],
            added=names[mids[4][s, d]],
            component=names[cur],
            ternary=" / ".join(names[i] for i in mids[3][ref]),
            ln3=tri[ref, r],
            ln4=np.nan if dose is None else four[dose, s, d, r],
            delta=0 if dose is None else delta[dose, s, d, r],
            ternary_id=sids[3][ref],
            added_id=mids[4][s, d],
            component_id=cur,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        for T in TEMPS:
            print(f"Reading T={T} K", flush=True)
            tri = extract(T, 3, pool, sids, target, qcodes, xgrid, base)
            four = extract(T, 4, pool, sids, target, qcodes, xgrid, base)
            delta = four - tri[ternary][None, ...]
            assert delta.shape == (3, 230300, 4, 3)
            if T == 298.15:
                s0, d0, _ = np.unravel_index(np.abs(delta[2]).argmax(), delta[2].shape)
            for r in range(3):
                for k in (None, 0, 1, 2):
                    examples.append(trace(T, s0, d0, r, k))
            for k, x in enumerate(DOSES):
                v = delta[k]
                response.append(dict(T=T, x_D=x, **stats(v)))
                for group, mask in masks.items():
                    classes.append(
                        dict(
                            T=T,
                            x_D=x,
                            functional_group=group,
                            n_molecules=int((groups == group).sum()),
                            **stats(v[mask]),
                        )
                    )
                for metric, index in (
                    ("absolute", abs(v).argmax()),
                    ("negative", v.argmin()),
                    ("positive", v.argmax()),
                ):
                    extremes.append(
                        dict(metric=metric, **trace(T, *np.unravel_index(index, v.shape), k))
                    )
            a = np.abs(delta)
            dosecheck.append(
                dict(
                    T=T,
                    n=a[0].size,
                    increasing_fraction=((a[2] > a[1]) & (a[1] > a[0])).mean(),
                    larger_end_fraction=(a[2] > a[0]).mean(),
                )
            )
            if T == 278.15:
                cold = a
            if T == 358.15:
                for k, x in enumerate(DOSES):
                    diff = a[k] - cold[k]
                    tempcheck.append(
                        dict(
                            x_D=x,
                            n=diff.size,
                            median_abs_change=np.median(abs(diff)),
                            median_difference=np.median(diff),
                            lower_fraction=(diff < 0).mean(),
                        )
                    )
            del a, v
            print(f"Checked {T} K, 921,200 paths, 8,290,800 component comparisons", flush=True)
            for label, table in (
                ("summary", response),
                ("classes", classes),
                ("examples", examples),
                ("extremes", extremes),
                ("dose_check", dosecheck),
                ("temperature_check", tempcheck),
            ):
                if table:
                    pd.DataFrame(table).to_csv(OUT / (label + ".csv"), index=False)
    print(pd.DataFrame(response).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
