"""Select ThermoML records by full standard InChIKey."""

import argparse
import json
import tarfile
from pathlib import Path

import pandas as pd

from analysis.paths import META, OUT

out = OUT / "experiments"
mol = pd.read_parquet(META / "molecules.parquet")
keys = dict(zip(mol.inchikey, mol.molecule_id))


def clean(a):
    return {k: v for k, v in a.items() if k != "tml_elements"}


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path, help="ThermoML JSON tar archive")
parser.add_argument("--lle", action="store_true", help="Select phase equilibrium records")
args = parser.parse_args()
lle = args.lle
terms = ["liquid mixture 2"] if lle else ["activity coefficient"]
with (
    tarfile.open(args.archive) as tar,
    (out / ("tie.jsonl" if lle else "matches.jsonl")).open("w") as file,
):
    for f in tar:
        if not f.isfile() or not f.name.endswith(".json"):
            continue
        raw = tar.extractfile(f).read()
        if not any(x.encode() in raw.lower() for x in terms):
            continue
        d = json.loads(raw, object_hook=clean)
        idx = {
            c["RegNum"]["nOrgNum"]: keys.get(c.get("sStandardInChIKey"))
            for c in d.get("Compound", [])
            if "RegNum" in c
        }
        for r in d.get("PureOrMixtureData", []):
            ids = [idx.get(i["RegNum"]["nOrgNum"]) for i in r.get("Component", [])]
            if 2 <= len(ids) <= 4 and all(ids):
                s = json.dumps(r).lower()
                if any(x in s for x in terms):
                    file.write(
                        json.dumps([Path(f.name).parent.name + "/" + Path(f.name).stem, idx, r])
                        + "\n"
                    )
