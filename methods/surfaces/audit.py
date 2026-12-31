"""Compare COSMO element counts with the hydrogen-complete molecular structures."""

import csv
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from opencosmorspy.input_parsers import SigmaProfileParser
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

from multithermo.construction import atomic_json

DATA = Path("data")
rows = pq.read_table(DATA / "metadata/molecules.parquet").to_pylist()
if not __debug__:
    raise RuntimeError("Surface checks require Python assertions.")
assert len(rows) == len({r["inchikey"] for r in rows}) == 50
with open("methods/surfaces/structures.csv", encoding="utf-8") as stream:
    structures = {int(r["molecule_id"]): r for r in csv.DictReader(stream)}
assert set(structures) == set(range(1, 51))
for row in rows:
    source = structures[row["molecule_id"]]
    mol = Chem.MolFromSmiles(source["smiles"])
    assert Chem.GetFormalCharge(mol) == 0
    assert Chem.MolToSmiles(mol) == row["canonical_smiles"]
    assert Chem.MolToInchiKey(mol) == row["inchikey"]
    assert Chem.MolToInchi(mol) == row["inchi"]
    assert rdMolDescriptors.CalcMolFormula(mol) == row["molecular_formula"]
    assert abs(Descriptors.MolWt(mol) - row["molecular_weight"]) < 1e-8
    assert Lipinski.NumHDonors(mol) == row["hydrogen_bond_donor"]
    assert Lipinski.NumHAcceptors(mol) == row["hydrogen_bond_acceptor"]
    assert source["cas_number"] == row["cas_number"]
    assert row["status"] == "available"
    assert sha256(Path(row["cosmo_file_path"]).read_bytes()).hexdigest() == row["cosmo_sha256"]
radii = defaultdict(list)
for row in rows:
    surface = SigmaProfileParser(str(DATA.parent / row["cosmo_file_path"]))
    elements = [str(e).capitalize() for e in surface["atm_elmnt"]]
    mol = Chem.AddHs(Chem.MolFromSmiles(row["canonical_smiles"]))
    assert Counter(elements) == Counter(a.GetSymbol() for a in mol.GetAtoms()), row["name"]
    corrected = len(surface["seg_sigma_raw"]) > 0
    sigma = np.asarray(surface["seg_sigma_raw" if corrected else "seg_sigma_raw_uncorrected"])
    row["screening_charge_mode"] = "corrected" if corrected else "uncorrected_fallback"
    area = np.asarray(surface["seg_area"])
    assert len(sigma) == len(area) > 0 and np.all(np.isfinite(sigma)) and np.all(area > 0)
    assert surface["area"] > 0 and surface["volume"] > 0
    for e, r in zip(elements, surface["atm_rad"]):
        radii[e].append(float(r))
    row["surface_area_angstrom2"] = float(surface["area"])
    row["volume_angstrom3"] = float(surface["volume"])
    row["segments"] = len(area)
    row["sigma_range_e_per_angstrom2"] = [float(sigma.min()), float(sigma.max())]
    row["atom_radii_raw_by_element"] = {
        e: sorted({float(r) for elem, r in zip(elements, surface["atm_rad"]) if elem == e})
        for e in sorted(set(elements))
    }

atomic_json(Path("results/surfaces/cosmo_inventory.json"), rows)
print("Molecules checked", len(rows))
print("Radius intervals", {e: [min(r), max(r)] for e, r in radii.items()})
