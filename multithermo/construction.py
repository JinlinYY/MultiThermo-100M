"""State tables and metadata for the positive composition grids."""

import json
import os
from math import fsum

import pyarrow as pa
import pyarrow.parquet as pq

from .grid import BASE_IDS, INDEX, POINTS, PROJECTIONS, TEMPS, system_id


def atomic_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(rows), tmp, compression="zstd")
    os.replace(tmp, path)


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def worker(task):
    from .cosmo import calculate

    ids, paths, tid, weights = task
    _, rows, load, elapsed, error = calculate((ids, paths, weights, TEMPS[tid]))
    result = []
    for row in rows:
        cid = INDEX[len(ids)].get(tuple(row.pop("reduced_weights")), -1)
        x = row["mole_fractions"]
        row.pop("sample_id")
        rt = 8.314462618 * TEMPS[tid]
        row.update(
            system_id=system_id(ids),
            composition_id=cid,
            temperature=TEMPS[tid],
            temperature_id=tid,
            excess_chemical_potential=[rt * v for v in row["ln_gamma"]],
            gE_combinatorial=rt * fsum(a * b for a, b in zip(x, row["ln_gamma_combinatorial"])),
            gE_residual=rt * fsum(a * b for a, b in zip(x, row["ln_gamma_residual"])),
            is_base=cid in BASE_IDS[len(ids)],
        )
        result.append(row)
    return result, load, elapsed, error


def metadata(root, catalog, systems):
    atomic_table(root / "metadata" / "molecules.parquet", catalog)
    atomic_table(
        root / "metadata" / "systems.parquet",
        [
            dict(system_id=system_id(s), molecule_ids=s, n_components=n)
            for n, ss in systems.items()
            for s in ss
        ],
    )
    atomic_table(
        root / "metadata" / "temperatures.parquet",
        [
            dict(
                temperature_id=i,
                temperature=t,
                physical_state="unverified",
                reference_state="pure_liquid_possibly_hypothetical",
            )
            for i, t in enumerate(TEMPS)
        ],
    )
    atomic_table(
        root / "metadata" / "compositions.parquet",
        [
            dict(n_components=n, composition_id=i, weights=w, is_base=i in BASE_IDS[n])
            for n, points in POINTS.items()
            for i, w in enumerate(points)
        ],
    )
    atomic_table(
        root / "metadata" / "projection_templates.parquet",
        [
            dict(
                n_components=n,
                composition_id=c,
                positions=p,
                subset_composition_id=s,
                weight_num=m.numerator,
                weight_den=m.denominator,
            )
            for (n, c), entries in PROJECTIONS.items()
            for p, s, m in entries
        ],
    )
