"""Generate one ORCA surface per molecule using the input SMILES and CPCM radii."""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

PIPE = Path(__file__).resolve().parent / "conformer"
WORK = Path("results/surfaces").resolve()
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")


def generate(job):
    number, smiles = job
    name = f"mol{number:02d}"
    folder = WORK / name
    folder.mkdir(parents=True, exist_ok=True)
    record = folder / "result.json"
    if record.exists():
        saved = json.loads(record.read_text())
        if saved["smiles"] != smiles:
            raise ValueError(f"Changed identity for {name}")
        if sha256((WORK / saved["path"]).read_bytes()).hexdigest() == saved["sha256"]:
            return name, saved
    attempt = folder / f"attempt{len(list(folder.glob('attempt*'))) + 1}"
    attempt.mkdir()
    (attempt / "input.tsv").write_text(f"{name}\t{smiles}\t\t0\n", encoding="ascii")
    start = perf_counter()
    command = [
        sys.executable,
        str(PIPE / "ConformerGenerator.py"),
        "--structures_file",
        "input.tsv",
        "--cpcm_radii_file",
        str(PIPE / "cpcm_radii.inp"),
        "--n_cores",
        "1",
    ]
    with (attempt / "pipeline.log").open("w") as log:
        result = subprocess.run(command, cwd=attempt, env=env, stdout=log, stderr=subprocess.STDOUT)
    outputs = list(attempt.rglob("COSMO_TZVPD/*.orcacosmo"))
    if result.returncode or len(outputs) != 1:
        raise RuntimeError(f"See {attempt}/pipeline.log")
    path = outputs[0]
    info = dict(
        molecule_id=number,
        smiles=smiles,
        path=path.relative_to(WORK).as_posix(),
        seconds=perf_counter() - start,
        sha256=sha256(path.read_bytes()).hexdigest(),
    )
    record.with_suffix(".tmp").write_text(json.dumps(info, indent=2))
    record.with_suffix(".tmp").replace(record)
    return name, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", type=int, nargs="+", choices=range(1, 51))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    with open("methods/surfaces/structures.csv", encoding="utf-8") as f:
        jobs = [
            (int(r["molecule_id"]), r["smiles"])
            for r in csv.DictReader(f)
            if not args.ids or int(r["molecule_id"]) in args.ids
        ]
    if args.plan:
        for i, smiles in jobs:
            print(i, smiles)
        raise SystemExit
    for executable in ("orca", "otool_xtb"):
        if not shutil.which(executable):
            parser.error(f"Add {executable} to PATH before generating surfaces.")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name, info in pool.map(generate, jobs):
            dest = WORK / "cosmo" / (name + ".orcacosmo")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(WORK / info["path"], dest)
            print(name, info["sha256"], flush=True)
