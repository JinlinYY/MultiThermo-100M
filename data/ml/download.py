"""Download all ML targets or a selection, together with molecular inputs and sample code."""

import argparse
import csv
import sys
import zipfile
from http.client import IncompleteRead
from pathlib import Path

from data.download import extract, fetch, valid

HERE = Path(__file__).resolve().parent
BASE = "https://github.com/JinlinYY/MultiThermo-100M/releases/download/ml-v1.0.0/"
NAME = "MultiThermo-100M-ML"


def table(filename):
    with (HERE / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def destination(root, member):
    parts = member.split("/")
    if (
        len(parts) not in (2, 3)
        or parts[0] != NAME
        or any(not s or s in (".", "..") or "\\" in s or ":" in s for s in parts)
    ):
        raise ValueError(f"Invalid archive member {member}")
    path = root.joinpath(*parts[1:])
    if path.is_symlink() or root not in path.resolve().parents:
        raise ValueError(f"Unexpected destination for {member}")
    return path


def run(args, archives):
    root = args.output.expanduser().resolve()
    items = table("members.csv")
    cache = root / ".multithermo-downloads"
    targets = args.targets or ([] if args.inputs_only else [a["target"] for a in archives])
    selected = [a for a in archives if a["target"] == "inputs" or a["target"] in targets]
    total = sum(int(a["bytes"]) for a in selected)
    print(f"{len(selected)} ZIP files, {total / 2**30:.4f} GiB", file=sys.stderr)
    for rec in selected:
        name = rec["filename"]
        if name != f"{NAME}-{rec['target']}.zip" or not rec["target"].replace("_", "").isalpha():
            raise ValueError(f"Invalid archive name {name}")
        if args.list:
            print(BASE + name)
            continue
        members = [i for i in items if i["archive"] == name]
        if len(members) != (9 if rec["target"] == "inputs" else 4):
            raise ValueError(f"Unexpected inventory for {name}")
        pending = []
        for item in members:
            p = destination(root, item["member"])
            if not p.exists():
                pending.append((p, item))
            elif not valid(p, item):
                raise ValueError(f"Different local file at {p}. Choose a new --output directory.")
        if pending:
            if args.verify:
                raise FileNotFoundError(f"Missing {pending[0][0]}")
            print(f"Reading {name}", flush=True)
            if args.from_dir:
                archive = args.from_dir / name
                if not valid(archive, rec):
                    raise ValueError(f"Archive verification failed for {archive}")
            else:
                if cache.is_symlink():
                    raise ValueError("Unexpected symbolic link at the download cache")
                cache.mkdir(parents=True, exist_ok=True)
                archive = fetch(rec, cache, BASE)
            extract(archive, pending)
            if not args.from_dir:
                archive.unlink()
        print(f"Verified {rec['target']}", flush=True)


def main():
    archives = table("archives.csv")
    names = [a["target"] for a in archives if a["target"] != "inputs"]
    cli = argparse.ArgumentParser(description=__doc__)
    selection = cli.add_mutually_exclusive_group()
    selection.add_argument("--targets", nargs="+", choices=names)
    selection.add_argument("--all", action="store_true", help="All 12 targets and shared inputs")
    selection.add_argument(
        "--inputs-only", action="store_true", help="Metadata, reader and example"
    )
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="Print URLs without downloading")
    mode.add_argument("--verify", action="store_true", help="Check installed files offline")
    mode.add_argument("--from-dir", type=Path, help="Extract locally saved ZIP files")
    cli.add_argument(
        "--output", type=Path, default=Path(NAME), help="Root for the extracted arrays"
    )
    args = cli.parse_args()
    if not (args.all or args.targets or args.inputs_only or args.verify or args.list):
        cli.print_help()
        return
    try:
        run(args, archives)
    except (OSError, ValueError, KeyError, IncompleteRead, zipfile.BadZipFile) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
