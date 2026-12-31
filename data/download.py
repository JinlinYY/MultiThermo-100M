"""Select, download, and check MultiThermo-100M Parquet tables using only the standard library."""

import argparse
import csv
import hashlib
import re
import shutil
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

DATA = Path(__file__).resolve().parent
BASE_URL = "https://github.com/JinlinYY/MultiThermo-100M/releases/download/v1.0.0/"
TEMPERATURES = (278.15, 298.15, 318.15, 338.15, 358.15)
MEMBER = re.compile(
    r"data/thermodynamics/T(\d{3}\.\d{2})K/order=([1-4])/(?:reuse-)?[a-f0-9]{8}-[a-f0-9]{12}\.parquet"
)
CHUNK = 1024 * 1024


def read_rows(name):
    with (DATA / "validation" / name).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def selection(orders, temperatures):
    """Return only the members and archives required for these thermodynamic partitions."""
    archives = {r["filename"]: r for r in read_rows("archives.csv")}
    groups = defaultdict(list)
    for item in read_rows("parquet_files.csv"):
        match = MEMBER.fullmatch(item["member"])
        name = item["archive"]
        if not match or name not in archives or not re.fullmatch(r"[\w.-]+\.zip", name):
            raise ValueError("Invalid entry in the data inventory")
        t, n = match.groups()
        if int(n) in orders and float(t) in temperatures:
            groups[name].append(item)
    if not groups:
        raise ValueError("No matching state tables")
    return [(archives[name], items) for name, items in groups.items()]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def valid(path, record):
    return path.stat().st_size == int(record["bytes"]) and digest(path) == record["sha256"]


def fetch(record, cache, base_url=BASE_URL):
    """Resume interrupted transfers when the server accepts byte ranges."""
    name = record["filename"]
    target = cache / (name + ".partial")
    size = int(record["bytes"])
    if target.is_symlink():
        raise ValueError(f"Unexpected symbolic link at {target}")
    for attempt in range(5):
        offset = target.stat().st_size if target.exists() else 0
        if offset >= size:
            if valid(target, record):
                return target
            target.unlink()
            offset = 0
        request = Request(base_url + name, headers={"User-Agent": "MultiThermo-100M/1.0"})
        if offset:
            request.add_header("Range", f"bytes={offset}-")
        try:
            with urlopen(request, timeout=120) as response:
                if response.status == 206:
                    expected = f"bytes {offset}-{size - 1}/{size}"
                    if response.headers.get("Content-Range") != expected:
                        raise ValueError(f"Unexpected byte range for {name}")
                elif response.status == 200:
                    offset = 0
                else:
                    raise ValueError(f"Unexpected HTTP status {response.status} for {name}")
                with target.open("ab" if offset else "wb") as f:
                    shutil.copyfileobj(response, f, length=CHUNK)
            if valid(target, record):
                return target
            if target.stat().st_size >= size:
                target.unlink()
                raise ValueError(f"SHA-256 mismatch for {name}. Run the command again.")
        except (OSError, IncompleteRead) as exc:
            if attempt == 4 or (isinstance(exc, HTTPError) and exc.code in (401, 403, 404)):
                raise
        if attempt < 4:
            time.sleep(2**attempt)
    raise OSError(f"Incomplete transfer for {name}. Run the same command to resume.")


def destination(root, item):
    path = root / item["member"][5:]  # The archive begins with data/.
    if path.is_symlink() or root not in path.resolve().parents:
        raise ValueError(f"Unexpected destination for {item['member']}")
    return path


def extract(archive, pending):
    """Check each new table before placing it beside the other state tables."""
    with zipfile.ZipFile(archive) as z:
        for path, item in pending:
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(item["member"]) as source:
                with tempfile.NamedTemporaryFile(
                    dir=path.parent, suffix=".partial", delete=False
                ) as f:
                    tmp = Path(f.name)
                    try:
                        shutil.copyfileobj(source, f, length=CHUNK)
                    except BaseException:
                        f.close()
                        tmp.unlink(missing_ok=True)
                        raise
            try:
                if not valid(tmp, item):
                    raise ValueError(f"Invalid table in {archive.name}: {item['member']}")
                if path.exists():
                    raise FileExistsError(f"Refusing to replace {path}")
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)


def download(args):
    selected = selection(args.order or (1, 2, 3, 4), args.temperature or TEMPERATURES)
    root = args.output.expanduser().resolve()
    cache = root / ".multithermo-downloads"
    total = sum(int(archive["bytes"]) for archive, _ in selected)
    nfiles = sum(len(items) for _, items in selected)
    print(
        f"{len(selected)} archives ({total / 2**30:.3f} GiB), {nfiles:,} Parquet files",
        file=sys.stderr if args.list else sys.stdout,
    )
    if args.list:
        for archive, _ in selected:
            print(BASE_URL + archive["filename"])
        return
    if not args.verify and not args.from_dir:
        if cache.is_symlink():
            raise ValueError(f"Unexpected symbolic link at {cache}")
        cache.mkdir(parents=True, exist_ok=True)
    expected = set()
    for i, (record, items) in enumerate(selected, 1):
        name = record["filename"]
        pending = []
        for item in items:
            path = destination(root, item)
            expected.add(path)
            if not path.exists():
                pending.append((path, item))
            elif not valid(path, item):
                raise ValueError(f"Different file at {path}. Use an empty output directory.")
        if pending:
            if args.verify:
                raise FileNotFoundError(f"Missing table: {pending[0][0]}")
            print(f"[{i}/{len(selected)}] {name}", flush=True)
            if args.from_dir:
                archive = args.from_dir / name
                if not valid(archive, record):
                    raise ValueError(f"Archive verification failed for {archive}")
            else:
                archive = fetch(record, cache)
            extract(archive, pending)
            if not args.from_dir:
                archive.unlink()
    for folder in {p.parent for p in expected}:
        unexpected = set(folder.glob("*.parquet")) - expected
        if unexpected:
            raise ValueError(f"Extra Parquet file in selected partition: {min(unexpected)}")
    print(f"Verified {len(expected):,} Parquet files under {root / 'thermodynamics'}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--output", type=Path, default=DATA, help="Directory containing thermodynamics/"
    )
    cli.add_argument("--order", type=int, nargs="+", choices=(1, 2, 3, 4), help="Component counts")
    cli.add_argument("--temperature", type=float, nargs="+", choices=TEMPERATURES, help="Kelvin")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="List URLs without downloading")
    mode.add_argument("--verify", action="store_true", help="Check installed Parquet files offline")
    mode.add_argument("--from-dir", type=Path, help="Use ZIP files in this directory offline")
    cli.add_argument(
        "--all", action="store_true", help="Select all five temperatures and all orders"
    )
    args = cli.parse_args()
    if args.all and (args.order or args.temperature):
        cli.error("Choose --all or a subset using --order and --temperature.")
    if not (
        args.all or args.order or args.temperature or args.verify or args.list or args.from_dir
    ):
        cli.print_help()
        return
    try:
        download(args)
    except (OSError, ValueError, IncompleteRead, zipfile.BadZipFile, KeyError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
