"""Recalculate all off-grid and repeated states on the reference COSMO surfaces."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .cosmo import calculate
from .grid import INDEX, TEMPS
from .query import query

FIELDS = (
    "ln_gamma",
    "ln_gamma_combinatorial",
    "ln_gamma_residual",
    "gE_RT",
    "gmix_RT",
    "gamma",
    "activity",
    "gE",
    "gmix",
)


def validate():
    meta = pq.read_table("data/metadata/molecules.parquet")
    catalog = {r["molecule_id"]: r for r in meta.to_pylist()}
    paths = {}
    for i, mol in catalog.items():
        p = Path(mol["cosmo_file_path"])
        if sha256(p.read_bytes()).hexdigest() != mol["cosmo_sha256"]:
            raise ValueError(f"Surface checksum mismatch for molecule {i}.")
        paths[i] = str(p)
    groups = defaultdict(list)
    for name, total in (("off_grid", 35), ("replicates", 5)):
        table = pq.read_table(f"data/validation/{name}.parquet")
        if len(table) != total:
            raise ValueError(f"Unexpected {name} count.")
        for row in table.to_pylist():
            ids = tuple(row["molecule_ids"])
            w = tuple(row["reduced_weights"])
            tid = row["temperature_id"]
            cid = INDEX[len(ids)].get(w)
            if (cid is None) != (name == "off_grid") or TEMPS[tid] != row["temperature"]:
                raise ValueError("Incorrect grid membership or temperature.")
            if cid is not None:
                batches = query(
                    "examples/data", temperature_id=tid, molecules=ids, composition_id=cid
                )
                (saved,) = [state for batch in batches for state in batch.to_pylist()]
                for field in FIELDS:
                    np.testing.assert_allclose(row[field], saved[field], rtol=1e-12, atol=1e-10)
            groups[ids, tid].append(row)
    for (ids, tid), rows in groups.items():
        weights = [r["reduced_weights"] for r in rows]
        _, new, _, _, error = calculate((ids, [paths[i] for i in ids], weights, TEMPS[tid]))
        if error or len(new) != len(rows):
            raise RuntimeError((ids, tid, error))
        for row, fresh in zip(rows, new):
            for field in FIELDS:
                np.testing.assert_allclose(row[field], fresh[field], rtol=1e-12, atol=1e-10)
    print("Verified 50 surfaces, 35 off-grid states and 5 repeated states.")


if __name__ == "__main__":
    validate()
