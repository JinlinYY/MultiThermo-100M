"""Input tables and calculated results for the separation study."""

import os
from pathlib import Path

if not __debug__:
    raise RuntimeError("The numerical checks require Python assertions.")

home = Path(__file__).resolve().parent
root = home.parents[1]
data = home / "inputs"
reference = home / "reference"
out = Path(os.environ.get("MULTITHERMO_DISTILLATION", root / "results" / "distillation")).resolve()
out.mkdir(exist_ok=True, parents=True)
