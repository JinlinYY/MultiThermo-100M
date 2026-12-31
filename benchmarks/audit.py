"""Verify published Parquet partitions once. Fail closed before exposing a cache."""

import hashlib
import sys
import time
from math import comb

import numpy as np
import pyarrow.parquet as pq

from benchmarks.common import CACHE, CONFIG, DATA, META, RESULTS, TEMP, grid, save_json, systems


def audit(n):
    for kelvin in TEMP:
        folder = DATA / "thermodynamics" / f"T{kelvin:.2f}K" / f"order={n}"
        if not next(folder.glob("*.parquet"), None):
            raise FileNotFoundError(
                f"Missing state tables at {folder}. Set MULTITHERMO_DATA to the full data directory."
            )
    ids, _ = systems(n)
    _, x, base = grid(n)
    assert (len(ids), len(x), base.sum()) == (
        comb(50, n),
        [0, 1, 39, 109, 84][n],
        [0, 1, 19, 36, 84][n],
    )
    shape = (len(ids), 5, len(x))
    seen = np.zeros(shape, dtype=bool)
    tmp = CACHE / f"y{n}.partial"
    dest = np.lib.format.open_memmap(tmp, "w+", dtype="float64", shape=shape + (n + 1,))
    fields = CONFIG["fields"]
    records = []
    for t, kelvin in enumerate(TEMP):
        folder = DATA / "thermodynamics" / f"T{kelvin:.2f}K" / f"order={n}"
        files = sorted(folder.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(
                f"Missing MultiThermo partition at {folder}. Set MULTITHERMO_DATA to the full data directory."
            )
        dx = df = pure = 0.0
        for path in files:
            tab = pq.ParquetFile(path).read(columns=list(fields.values()), use_threads=False)
            assert all(not col.null_count for col in tab.columns), path

            def column(key):
                a = tab[fields[key]].combine_chunks()
                if key in ("x", "ell"):
                    assert (np.diff(a.offsets.to_numpy()) == n).all() and not a.values.null_count
                    return a.values.to_numpy().reshape(-1, n)
                return a.to_numpy(zero_copy_only=False)

            sid, c = column("sid"), column("cid")
            i = ids.searchsorted(sid)
            assert (ids[i] == sid).all() and ((c >= 0) & (c < len(x))).all(), path
            assert (column("tid") == t).all() and (column("T") == kelvin).all(), path
            assert (column("base") == base[c]).all(), path
            assert not seen[i, t, c].any() and len(np.unique(i * len(x) + c)) == len(c), path
            z, ell, f = column("x"), column("ell"), column("f")
            assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in (z, ell, f)), path
            assert np.abs(z - x[c]).max() < 1e-14, path
            dx = max(dx, float(np.abs(z.sum(1) - 1).max()))
            df = max(df, float(np.abs((z * ell).sum(1) - f).max()))
            assert dx < 1e-14 and df < 1e-12, path
            if n == 1:
                pure = max(pure, float(np.abs(ell).max()))
            dest[i, t, c, :n], dest[i, t, c, n] = ell, f
            seen[i, t, c] = True
        assert seen[:, t].all()
        records.append(
            dict(
                order=n,
                T=kelvin,
                systems=len(ids),
                files=len(files),
                states=int(seen[:, t].sum()),
                base=len(ids) * int(base.sum()),
                max_dx=dx,
                max_df=df,
                max_pure=pure if n == 1 else None,
                missing=0,
                duplicates=0,
                failed=0,
                excluded=0,
            )
        )
        print(records[-1], time.ctime(), flush=True)
    dest.flush()
    del dest
    tmp.replace(CACHE / f"y{n}.npy")
    save_json(RESULTS / f"audit{n}.json", records)
    return records


if __name__ == "__main__":
    assert np.array_equal(TEMP, [298.15, 278.15, 318.15, 338.15, 358.15])
    rows = []
    for order in range(1, 5):
        rows.extend(audit(order))
    save_json(
        RESULTS / "audit.json",
        dict(
            rows=rows,
            python=sys.version,
            manifest=hashlib.sha256((META / "manifest.json").read_bytes()).hexdigest(),
        ),
    )
