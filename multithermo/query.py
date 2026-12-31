"""Read one temperature and component count at a time with Arrow predicates."""

import os
from pathlib import Path

import pyarrow.dataset as ds

from .grid import POINTS, TEMPS, system_id


def data_root(root=None):
    if root is None:
        root = os.environ.get("MULTITHERMO_DATA", "data")
    return Path(root).expanduser().resolve()


def partition(root, tid, n):
    return Path(root) / "thermodynamics" / f"T{TEMPS[tid]:.2f}K" / f"order={n}"


def query(
    root=None,
    *,
    temperature_id=None,
    n_components=None,
    molecules=None,
    composition_id=None,
    is_base=None,
    columns=None,
    batch_size=65536,
):
    """Yield nonempty Arrow record batches in canonical component order.

    The root contains thermodynamics/. Each requested partition must exist.
    The order column is derived from the partition directory.
    """
    root = data_root(root)
    filters = []
    if molecules is not None:
        ids = tuple(molecules)
        filters.append(ds.field("system_id") == system_id(ids))
        if n_components is not None and n_components != len(ids):
            raise ValueError("Molecule count and n_components disagree.")
        n_components = len(ids)
    if n_components is not None and n_components not in POINTS:
        raise ValueError("n_components must be 1, 2, 3 or 4.")
    if temperature_id is not None and temperature_id not in range(len(TEMPS)):
        raise ValueError("temperature_id must be between 0 and 4.")
    if composition_id is not None:
        if n_components is None or composition_id not in range(len(POINTS[n_components])):
            raise ValueError("Specify a valid composition ID and its component count.")
        filters.append(ds.field("composition_id") == composition_id)
    if is_base is not None:
        filters.append(ds.field("is_base") == is_base)
    expression = None
    for clause in filters:
        expression = clause if expression is None else expression & clause
    tids = range(len(TEMPS)) if temperature_id is None else [temperature_id]
    sizes = POINTS if n_components is None else [n_components]
    for tid in tids:
        for n in sizes:
            folder = partition(root, tid, n)
            files = sorted(folder.glob("*.parquet"))
            if not files:
                raise FileNotFoundError(
                    f"No state tables in {folder}. Specify a data directory containing thermodynamics/."
                )
            dataset = ds.dataset(files, format="parquet")
            names = columns if columns is not None else dataset.schema.names + ["order"]
            fields = {name: ds.scalar(n) if name == "order" else ds.field(name) for name in names}
            for batch in dataset.to_batches(
                columns=fields, filter=expression, batch_size=batch_size
            ):
                if batch.num_rows:
                    yield batch
