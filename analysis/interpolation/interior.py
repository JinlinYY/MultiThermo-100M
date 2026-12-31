"""Generate a held-out interior sample and evaluate the release model on it."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from analysis.paths import OUT as RESULTS
from analysis.paths import ROOT
from multithermo.cosmo import ENGINE, PARAM, calculate
from multithermo.grid import POINTS, TEMPS, molecule_ids

OUT = RESULTS / "interpolation"
DATA = ROOT / "data"


SEED = 127630
SCALE = 10**12
N_SYSTEMS = 100
N_QUERIES = 10


def design():
    manifest = json.loads((DATA / "metadata" / "manifest.json").read_text())
    assert ENGINE == manifest["engine"] and PARAM == manifest["parameters"]
    assert list(TEMPS) == manifest["temperatures"]
    for mid, digest in manifest["sources"].items():
        file = DATA / "cosmo" / f"mol{int(mid):02d}.orcacosmo"
        assert hashlib.sha256(file.read_bytes()).hexdigest() == digest
    meta = pq.read_table(DATA / "metadata" / "systems.parquet")
    for n in (2, 3, 4):
        rng = np.random.Generator(np.random.PCG64(SEED + n))
        systems = np.sort(meta["system_id"].to_numpy()[meta["n_components"].to_numpy() == n])
        for sid in rng.choice(systems, N_SYSTEMS, replace=False):
            lower = 0.05 if n == 2 else 0.1
            x = lower + (1 - n * lower) * rng.dirichlet(np.ones(n), size=N_QUERIES)
            w = np.rint(x * SCALE).astype(np.int64)
            w[:, -1] = SCALE - w[:, :-1].sum(axis=1)
            assert np.all(w > lower * SCALE) and np.unique(w, axis=0).shape == w.shape
            known = np.asarray(POINTS[n])
            grid = known / known.sum(axis=1)[:, None]
            assert np.min(np.linalg.norm(w[:, None, :] / SCALE - grid, axis=-1)) > 1e-10
            for t in sorted(TEMPS):
                yield int(sid), n, t, [tuple(map(int, row)) for row in w]


def solve(task):
    sid, n, t, weights = task
    ids = molecule_ids(sid)
    paths = [str(DATA / "cosmo" / f"mol{i:02d}.orcacosmo") for i in ids]
    # Add one genuine grid point as a positive control for each system and T.
    _, result, _, _, error = calculate((ids, paths, weights + [POINTS[n][0]], t))
    if error:
        raise RuntimeError((task, error))
    assert len(result) == N_QUERIES + 1
    return [
        dict(
            system_id=sid,
            n=n,
            T=t,
            query=k,
            control=(k == N_QUERIES),
            mole_fractions=r["mole_fractions"],
            ln_gamma=r["ln_gamma"],
        )
        for k, r in enumerate(result)
    ]


if __name__ == "__main__":
    rows = []
    with ProcessPoolExecutor(3) as pool:
        for i, batch in enumerate(pool.map(solve, list(design())), 1):
            rows.extend(batch)
            if i % 100 == 0:
                print(i, "of", 3 * N_SYSTEMS * len(TEMPS), "system-temperature pairs", flush=True)
    assert len(rows) == 3 * N_SYSTEMS * len(TEMPS) * (N_QUERIES + 1)
    pq.write_table(
        pa.Table.from_pylist(rows), OUT / "interior_evaluations.parquet", compression="zstd"
    )
