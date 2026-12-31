"""Check every state key and summarize dimensionless molar excess Gibbs energies."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq

from .paths import DATA, ROOT
from .paths import META as meta
from .paths import OUT as out

mol = pq.read_table(meta / "molecules.parquet").to_pylist()
assert len({m["inchikey"] for m in mol}) == 50
for m in mol:
    assert (
        hashlib.sha256((ROOT / m["cosmo_file_path"]).read_bytes()).hexdigest() == m["cosmo_sha256"]
    )
systems = pq.read_table(meta / "systems.parquet").to_pylist()
grids = pq.read_table(meta / "compositions.parquet").to_pylist()


def scan(folder):
    n = int(folder.name[-1])
    T = float(folder.parent.name[1:-1])
    grid = sorted([r for r in grids if r["n_components"] == n], key=lambda r: r["composition_id"])
    w = np.array([r["weights"] for r in grid], float)
    w /= w.sum(1)[:, None]
    base = np.array([r["is_base"] for r in grid])
    ids = np.array(sorted(r["system_id"] for r in systems if r["n_components"] == n))
    seen = np.zeros((len(ids), len(w)), np.uint8)
    err = np.zeros(5)
    chunks = []
    for f in sorted(folder.glob("*.parquet")):
        a = pq.ParquetFile(f).read(
            columns=[
                "system_id",
                "composition_id",
                "temperature",
                "mole_fractions",
                "ln_gamma",
                "gE_RT",
                "gmix_RT",
                "is_base",
            ],
            use_threads=False,
        )

        def col(k):
            return a[k].to_numpy()

        def vec(k):
            return a[k].combine_chunks().values.to_numpy().reshape(-1, n)

        s, c = col("system_id"), col("composition_id")
        assert (c >= 0).all() and (c < len(w)).all()
        i = np.searchsorted(ids, s)
        assert (
            (ids[i] == s).all()
            and (col("temperature") == T).all()
            and (base[c] == col("is_base")).all()
        )
        assert not seen[i, c].any()
        np.add.at(seen, (i, c), 1)
        x, ln_gamma, g, h = vec("mole_fractions"), vec("ln_gamma"), col("gE_RT"), col("gmix_RT")
        assert np.all(x > 0)
        err = np.maximum(
            err,
            [
                abs(x - w[c]).max(),
                abs(x.sum(1) - 1).max(),
                abs((x * ln_gamma).sum(1) - g).max(),
                abs(g + (x * np.log(x)).sum(1) - h).max(),
                abs(ln_gamma).max() if n == 1 else 0,
            ],
        )
        chunks.append(np.column_stack([g, h, ln_gamma.ravel()[::n], s, c]) if n < 3 else g)
    assert (seen == 1).all() and np.isfinite(err).all()
    v = np.concatenate(chunks)
    if n < 3:
        np.save(out / f"{T}_{n}.npy", v)
    g = v[:, 0] if n < 3 else v
    result = dict(
        T=T,
        n=n,
        systems=len(ids),
        rows=len(g),
        errors=err.tolist(),
        mean=float(g.mean()),
        q=np.percentile(g, [0, 5, 25, 50, 75, 95, 100]).tolist(),
        negative=float((g < 0).mean()),
    )
    print(T, n, len(g), flush=True)
    return result


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(scan, sorted((DATA / "thermodynamics").glob("T*/order=*"))))
    assert len(rows) == 20
    assert max(max(r["errors"]) for r in rows) < 1e-12
    (out / "scan.json").write_text(json.dumps(rows, indent=2))
