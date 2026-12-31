"""Locations of molecular data, state tables and evaluation results."""

import os
from pathlib import Path

from multithermo.query import data_root

if not __debug__:
    raise RuntimeError("The numerical checks require Python assertions.")

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "analysis/reference"
META = ROOT / "data/metadata"
DATA = data_root(os.environ.get("MULTITHERMO_DATA", ROOT / "data"))
OUT = Path(os.environ.get("MULTITHERMO_ANALYSIS", ROOT / "results/analysis")).resolve()
for name in ("", "matched", "experiments", "interpolation"):
    (OUT / name).mkdir(parents=True, exist_ok=True)


def input_table(name):
    """Use a newly evaluated table if available, otherwise the tabulated reference."""
    path = OUT / name
    if not path.is_file():
        path = REFERENCE / name
    print("Reading", path)
    return path
