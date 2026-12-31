"""Write a selected slice of the state tables with one column per component."""

import argparse
import gzip
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as ac

from .query import query


def flat(table, n):
    cols = {}
    for key in ["system_id", "composition_id", "temperature_id", "temperature", "is_base"]:
        cols[key] = table[key]
    ids = table["system_id"].combine_chunks().to_numpy()
    for i in range(n):
        cols[f"molecule_id_{i + 1}"] = (ids >> (6 * i)) & 63
    for name in table.column_names:
        if name in cols:
            continue
        col = table[name]
        if pa.types.is_list(col.type):
            for i in range(n):
                cols[f"{name}_{i + 1}"] = pc.list_element(col, i)
        else:
            cols[name] = col
    return pa.table(cols)


def export(root, dest, n, tid=None, ids=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    if dest.exists():
        raise FileExistsError(dest)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    opener = gzip.open if dest.suffix == ".gz" else open
    with opener(tmp, "wb") as stream:
        for batch in query(root, temperature_id=tid, n_components=n, molecules=ids):
            table = flat(pa.Table.from_batches([batch]), n)
            buf = pa.BufferOutputStream()
            ac.write_csv(table, buf, write_options=ac.WriteOptions(include_header=count == 0))
            stream.write(buf.getvalue())
            count += len(table)
    if not count:
        tmp.unlink()
        raise ValueError("No matching states.")
    tmp.replace(dest)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--order", type=int, required=True, choices=range(1, 5))
    parser.add_argument("--temperature-id", type=int, choices=range(5))
    parser.add_argument("--molecules", type=int, nargs="+")
    args = parser.parse_args()
    print(export(args.root, args.out, args.order, args.temperature_id, args.molecules), "states")
