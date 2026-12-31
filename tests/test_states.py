"""Test the supplied data and all projection keys with PyArrow alone."""

import csv
import gzip
import hashlib
import json
import unittest
from fractions import Fraction
from itertools import combinations
from math import comb, exp, fsum, log
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

from multithermo import TEMPS, composition_id, molecule_ids, projection, query, system_id
from multithermo.export import export
from multithermo.grid import BASE_IDS, POINTS

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data/metadata"
EXAMPLE = ROOT / "examples/data"


class StateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [r for b in query(EXAMPLE) for r in b.to_pylist()]
        cls.states = {
            (r["system_id"], r["composition_id"], r["temperature_id"]): r for r in cls.rows
        }

    def test_molecular_identity(self):
        catalog = pq.read_table(META / "molecules.parquet").to_pylist()
        manifest = json.loads((META / "manifest.json").read_text())
        self.assertEqual(len(catalog), 50)
        self.assertEqual(len({r["inchikey"] for r in catalog}), 50)
        self.assertEqual(list(TEMPS), manifest["temperatures"])
        for r in catalog:
            file = ROOT / r["cosmo_file_path"]
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            self.assertEqual(digest, manifest["sources"][str(r["molecule_id"])])
            self.assertEqual(digest, r["cosmo_sha256"])

    def test_grid(self):
        self.assertEqual([len(w) for w in POINTS.values()], [1, 39, 109, 84])
        self.assertEqual([len(w) for w in BASE_IDS.values()], [1, 19, 36, 84])
        self.assertEqual(
            sum(comb(50, n) * len(grid) * len(TEMPS) for n, grid in POINTS.items()), 107647125
        )
        self.assertEqual(pq.ParquetFile(META / "systems.parquet").metadata.num_rows, 251175)
        for row in pq.read_table(META / "compositions.parquet").to_pylist():
            n, cid = row["n_components"], row["composition_id"]
            self.assertEqual(POINTS[n][cid], tuple(row["weights"]))
            self.assertEqual(row["is_base"], cid in BASE_IDS[n])

    def test_all_projection_templates(self):
        expected = {}
        for r in pq.read_table(META / "projection_templates.parquet").to_pylist():
            key = (r["n_components"], r["composition_id"], tuple(r["positions"]))
            self.assertNotIn(key, expected)
            expected[key] = (r["subset_composition_id"], Fraction(r["weight_num"], r["weight_den"]))
        self.assertEqual(len(expected), 2141)
        for n, grid in POINTS.items():
            ids = (1, 7, 32, 50)[:n]
            for cid, w in enumerate(grid):
                matches = projection(system_id(ids), cid, 3)
                self.assertEqual(len(matches), 2**n - 1)
                for pos, (sid, child, tid), mass in matches:
                    self.assertEqual(molecule_ids(sid), tuple(ids[i] for i in pos))
                    self.assertEqual(tid, 3)
                    self.assertEqual((child, mass), expected.pop((n, cid, pos)))
                    self.assertEqual(mass, Fraction(sum(w[i] for i in pos), sum(w)))
                    self.assertEqual(child, composition_id([w[i] for i in pos]))
        self.assertFalse(expected)

    def test_complete_subset(self):
        self.assertEqual(len(self.rows), 3790)
        self.assertEqual(len(self.states), 3790)
        for n in range(1, 5):
            for ids in combinations((1, 2, 3, 4), n):
                for tid in range(5):
                    for cid in range(len(POINTS[n])):
                        row = self.states[system_id(ids), cid, tid]
                        self.assertEqual((row["order"], row["temperature"]), (n, TEMPS[tid]))
                        self.assertEqual(row["is_base"], cid in BASE_IDS[n])
                        w = POINTS[n][cid]
                        self.assertEqual(row["mole_fractions"], [i / sum(w) for i in w])

    def test_thermodynamic_identities(self):
        for row in self.rows:
            x = row["mole_fractions"]
            rt = 8.314462618 * row["temperature"]
            self.assertAlmostEqual(fsum(x), 1)
            for i, xi in enumerate(x):
                ell = row["ln_gamma"][i]
                self.assertAlmostEqual(
                    ell, row["ln_gamma_combinatorial"][i] + row["ln_gamma_residual"][i], places=11
                )
                self.assertAlmostEqual(row["gamma"][i], exp(ell))
                self.assertAlmostEqual(row["activity"][i], xi * exp(ell))
                self.assertAlmostEqual(row["excess_chemical_potential"][i], rt * ell)
            f = fsum(a * b for a, b in zip(x, row["ln_gamma"]))
            mix = f + fsum(a * log(a) for a in x)
            self.assertAlmostEqual(f, row["gE_RT"], places=12)
            self.assertAlmostEqual(mix, row["gmix_RT"], places=12)
            self.assertAlmostEqual(rt * f, row["gE"])
            self.assertAlmostEqual(rt * mix, row["gmix"])
            self.assertAlmostEqual(row["gE"], row["gE_combinatorial"] + row["gE_residual"])

    def test_projection_example(self):
        key = (system_id((1, 2, 3, 4)), composition_id((2, 4, 2, 2)), 0)
        matches = projection(*key, include_parent=False)
        self.assertEqual(len(matches), 14)
        self.assertTrue(all(k in self.states for _, k, _ in matches))
        _, child, mass = next(item for item in matches if item[0] == (0, 2, 3))
        self.assertEqual(mass, Fraction(3, 5))
        self.assertEqual(self.states[child]["mole_fractions"], [1 / 3] * 3)
        self.assertFalse(self.states[child]["is_base"])
        self.assertAlmostEqual(self.states[key]["gE_RT"], 0.06149731, places=8)
        self.assertAlmostEqual(self.states[child]["gE_RT"], 0.10497387, places=8)

    def test_filters(self):
        for base, count in [(True, 19), (False, 20), (None, 39)]:
            rows = [
                row
                for b in query(
                    EXAMPLE,
                    molecules=(3, 1),
                    temperature_id=0,
                    is_base=base,
                    columns=["system_id", "order", "is_base"],
                    batch_size=8,
                )
                for row in b.to_pylist()
            ]
            self.assertEqual(len(rows), count)
            self.assertTrue(all(r["system_id"] == 193 and r["order"] == 2 for r in rows))
        self.assertFalse(list(query(EXAMPLE, molecules=(5, 6), temperature_id=0)))

    def test_invalid_identifiers(self):
        for ids in [(), (0,), (1, 1), (4, 51), (1, 2, 3, 4, 5)]:
            with self.assertRaises(ValueError):
                system_id(ids)
        for sid in [0, -1, 64, 66, 2**24]:
            with self.assertRaises(ValueError):
                molecule_ids(sid)
        for params in [
            dict(temperature_id=-1),
            dict(n_components=5),
            dict(molecules=(1, 2), n_components=3),
            dict(composition_id=39, n_components=2),
        ]:
            with self.assertRaises(ValueError):
                list(query(EXAMPLE, **params))
        with self.assertRaises(ValueError):
            composition_id((1, 10000))
        with self.assertRaises(FileNotFoundError):
            list(query(EXAMPLE / "absent"))

    def test_csv_export(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sample.csv.gz"
            self.assertEqual(export(EXAMPLE, path, 2, 0, (1, 3)), 39)
            with gzip.open(path, "rt") as stream:
                rows = list(csv.DictReader(stream))
            with (ROOT / "examples/water_ethanol.csv").open() as stream:
                reference = list(csv.DictReader(stream))
            self.assertEqual(len(rows), len(reference))
            for record, target in zip(rows, reference):
                self.assertEqual(record.keys(), target.keys())
                for k, value in record.items():
                    if k == "is_base":
                        self.assertEqual(value, target[k])
                    else:
                        self.assertAlmostEqual(float(value), float(target[k]))


if __name__ == "__main__":
    unittest.main()
