"""Convert the complete MultiThermo-100M Parquet release to independent training targets."""

import argparse
import csv
import gzip
import hashlib
import io
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parents[1]
META = DATA / "metadata"
DESCRIPTORS = DATA.parent / "benchmarks" / "reference" / "splits" / "descriptors.csv"
VECTORS = (
    "ln_gamma",
    "gamma",
    "activity",
    "excess_chemical_potential",
    "ln_gamma_combinatorial",
    "ln_gamma_residual",
)
SCALARS = ("gE_RT", "gE", "gmix_RT", "gmix", "gE_combinatorial", "gE_residual")
TARGETS = VECTORS + SCALARS
INPUTS = (
    "system_id",
    "composition_id",
    "temperature_id",
    "temperature",
    "is_base",
    "mole_fractions",
)


def require(ok, reason):
    if not ok:
        raise ValueError(str(reason))


def records(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def axis(n, name, key):
    table = pq.read_table(META / (name + ".parquet"), filters=[("n_components", "=", n)])
    return table.sort_by([(key, "ascending")])


def vectors(column, n):
    a = column.combine_chunks()
    require(not a.null_count and not a.values.null_count, "Nulls in vector")
    require(np.all(np.diff(a.offsets.to_numpy()) == n), "Unexpected component count")
    return a.values.to_numpy().reshape(-1, n)


def inputs(out):
    molecules = records(META / "molecules.csv")
    desc = records(DESCRIPTORS)
    for table in (molecules, desc):
        require([int(r["molecule_id"]) for r in table] == list(range(1, 51)), "Molecule order")
    names = list(desc[0])[1:]
    features = np.zeros((51, len(names)), dtype=np.float32)
    features[1:] = [[float(r[k]) for k in names] for r in desc]
    require(np.isfinite(features).all() and len(names) == 12, "Invalid descriptors")
    temps = pq.read_table(META / "temperatures.parquet").sort_by("temperature_id")
    require(np.array_equal(temps["temperature_id"].to_numpy(), np.arange(5)), "Temperature IDs")
    smiles = np.array([""] + [r["canonical_smiles"] for r in molecules])
    require(len(set(smiles)) == 51, "Missing or repeated SMILES")
    a = dict(
        smiles=smiles,
        descriptors=features,
        descriptor_names=np.array(names),
        temperature_K=temps["temperature"].to_numpy(),
    )
    with (out / "molecules.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["molecule_id", "name", "canonical_smiles", "inchikey"],
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(molecules)
    (out / "descriptors.csv").write_bytes(DESCRIPTORS.read_bytes().replace(b"\r\n", b"\n"))
    for n in range(1, 5):
        s = axis(n, "systems", "system_id")
        g = axis(n, "compositions", "composition_id")
        sid = s["system_id"].to_numpy()
        mol = vectors(s["molecule_ids"], n).astype(np.int64)
        require(np.all(np.diff(sid) > 0) and np.all(np.diff(mol, axis=1) > 0), "System order")
        require(
            np.array_equal(sid, mol @ (64 ** np.arange(n))) and mol.min() >= 1 and mol.max() <= 50,
            "Invalid system IDs",
        )
        require(
            np.array_equal(g["composition_id"].to_numpy(), np.arange(len(g))), "Composition IDs"
        )
        w = vectors(g["weights"], n)
        require(w.min() > 0 and w.max() < 256, "Invalid composition weights")
        a[f"system_id_{n}"] = sid.astype(np.int32)
        a[f"molecule_ids_{n}"] = mol.astype(np.uint8)
        a[f"weights_{n}"] = w.astype(np.uint8)
        a[f"is_base_{n}"] = g["is_base"].to_numpy()
    np.savez_compressed(out / "axes.npz", **a)
    return a


def convert(root, out, a):
    inventory = {r["member"][5:]: r for r in records(DATA / "validation/parquet_files.csv")}
    require(len(inventory) == 20555, "Unexpected number of Parquet tables")
    stats = {k: [0, 0.0, 0.0, 0.0] for k in TARGETS}
    total = 0
    for k in TARGETS:
        (out / k).mkdir()
    for n in range(1, 5):
        ids, w = a[f"system_id_{n}"], a[f"weights_{n}"]
        x = w / w.sum(axis=1, keepdims=True)
        shape = (5, len(ids), len(w))
        dest = {
            k: np.lib.format.open_memmap(
                out / k / f"order_{n}.npy",
                "w+",
                dtype="<f4",
                shape=shape + ((n,) if k in VECTORS else ()),
            )
            for k in TARGETS
        }
        for t, kelvin in enumerate(a["temperature_K"]):
            folder = root / "thermodynamics" / f"T{kelvin:.2f}K" / f"order={n}"
            seen = np.zeros(shape[1:], dtype=bool)
            for p in sorted(folder.glob("*.parquet")):
                entry = inventory.pop(p.relative_to(root).as_posix())
                raw = p.read_bytes()
                require(hashlib.sha256(raw).hexdigest() == entry["sha256"], p)
                tab = pq.ParquetFile(io.BytesIO(raw)).read(use_threads=False)
                require(
                    set(tab.column_names) == set(INPUTS + TARGETS)
                    and all(not col.null_count for col in tab.columns),
                    p,
                )
                sid, cid = (tab[k].to_numpy() for k in INPUTS[:2])
                row = np.searchsorted(ids, sid)
                require(np.array_equal(ids[row], sid) and cid.min() >= 0 and cid.max() < len(w), p)
                require(
                    np.all(tab["temperature_id"].to_numpy() == t)
                    and np.all(tab["temperature"].to_numpy() == kelvin),
                    p,
                )
                require(np.array_equal(tab["is_base"].to_numpy(), a[f"is_base_{n}"][cid]), p)
                require(np.max(np.abs(vectors(tab["mole_fractions"], n) - x[cid])) < 1e-14, p)
                require(
                    not seen[row, cid].any() and len(np.unique(row * len(w) + cid)) == len(cid),
                    f"Duplicate state in {p}",
                )
                for k in TARGETS:
                    y = vectors(tab[k], n) if k in VECTORS else tab[k].to_numpy()
                    single = y.astype("<f4")
                    require(y.dtype == np.float64 and np.isfinite(single).all(), (p, k))
                    dest[k][t, row, cid] = single
                    err = np.abs(y - single)
                    count, abs_sum, max_abs, max_value = stats[k]
                    stats[k] = [
                        count + y.size,
                        abs_sum + float(err.sum()),
                        max(max_abs, float(err.max())),
                        max(max_value, float(np.abs(y).max())),
                    ]
                seen[row, cid] = True
            require(seen.all(), f"Missing states in {folder}")
            total += seen.size
            print(f"{n} components at {kelvin:.2f} K, {seen.size:,} states verified", flush=True)
        for k in TARGETS:
            dest[k].flush()
        del dest
    require(total == 107647125 and not inventory, "Missing states or files")
    with (out / "precision.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["target", "values", "mean_abs_error", "max_abs_error", "max_abs_original"])
        for k, (count, err, worst, maximum) in stats.items():
            writer.writerow([k, count, err / count, worst, maximum])


def tables(out, a):
    """Export a system index and every state from the four-compound example."""
    with (
        (out / "systems.csv.gz").open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz,
        io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream,
        (out / "example.csv").open("w", newline="", encoding="utf-8") as sample,
    ):
        index = csv.writer(stream, lineterminator="\n")
        rows = csv.writer(sample, lineterminator="\n")
        keys = ["n_components", "system_index", "system_id"]
        ids = [f"molecule_id_{j}" for j in range(1, 5)]
        smiles = [f"smiles_{j}" for j in range(1, 5)]
        index.writerow(keys + ids + smiles)
        cols = [f"{k}_{j}" for k in ("x",) + VECTORS for j in range(1, 5)]
        rows.writerow(
            keys
            + ids
            + smiles
            + ["temperature_id", "temperature_K", "composition_id", "is_base"]
            + cols
            + list(SCALARS)
        )
        for n in range(1, 5):
            y = {k: np.load(out / k / f"order_{n}.npy", mmap_mode="r") for k in TARGETS}
            weights = a[f"weights_{n}"]
            pad = [""] * (4 - n)
            for i, mol in enumerate(a[f"molecule_ids_{n}"]):
                key = [n, i, a[f"system_id_{n}"][i]]
                key += mol.tolist() + pad + a["smiles"][mol].tolist() + pad
                index.writerow(key)
                if mol[-1] > 4:
                    continue
                for t, temp in enumerate(a["temperature_K"]):
                    for c, w in enumerate(weights):
                        row = key + [t, temp, c, a[f"is_base_{n}"][c]] + list(w / w.sum()) + pad
                        for k in VECTORS:
                            row += list(y[k][t, i, c]) + pad
                        rows.writerow(row + [y[k][t, i, c] for k in SCALARS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=os.getenv("MULTITHERMO_DATA", DATA))
    parser.add_argument("--output", type=Path, default=Path("MultiThermo-100M-ML"))
    args = parser.parse_args()
    if not (args.data / "thermodynamics").is_dir():
        parser.error("--data must contain the complete thermodynamics directory")
    args.output.mkdir(parents=True, exist_ok=False)
    axes = inputs(args.output)
    convert(args.data, args.output, axes)
    tables(args.output, axes)


if __name__ == "__main__":
    main()
