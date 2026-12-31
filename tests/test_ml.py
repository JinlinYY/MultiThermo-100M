"""Verify the ML edition against the bundled four-compound Parquet example."""

import csv
import gzip
import tempfile
import unittest
from pathlib import Path

import numpy as np

from data.ml.download import table
from data.ml.multithermo_ml import COMPONENT_TARGETS, MIXTURE_TARGETS, TARGETS, Mixtures
from multithermo import molecule_ids, query

ROOT = Path(__file__).resolve().parents[1]
ML = ROOT / "data" / "ml"


class TrainingDataTests(unittest.TestCase):
    def test_target_inventory(self):
        archives = table("archives.csv")
        self.assertEqual({r["target"] for r in archives}, {"inputs", *TARGETS})
        self.assertEqual(len(archives), 13)
        members = table("members.csv")
        self.assertEqual(len({r["member"] for r in members}), 57)
        self.assertEqual(len(members), 57)
        for name in TARGETS:
            arrays = [r for r in members if f"/{name}/" in r["member"]]
            self.assertEqual(len(arrays), 4)
            count = 419428000 if name in COMPONENT_TARGETS else 107647125
            self.assertEqual(sum(int(r["bytes"]) for r in arrays), 4 * count + 4 * 128)

    def test_system_catalogue(self):
        with (ROOT / "data/metadata/molecules.csv").open(encoding="utf8") as f:
            smiles = {int(r["molecule_id"]): r["canonical_smiles"] for r in csv.DictReader(f)}
        counts = [0] * 5
        last = [0] * 5
        with gzip.open(ML / "systems.csv.gz", "rt", encoding="utf-8") as f:
            catalog = csv.DictReader(f)
            self.assertNotIn("split", catalog.fieldnames)
            for row in catalog:
                n = int(row["n_components"])
                sid = int(row["system_id"])
                self.assertGreater(sid, last[n])
                last[n] = sid
                self.assertEqual(int(row["system_index"]), counts[n])
                counts[n] += 1
                ids = molecule_ids(sid)
                self.assertEqual(len(ids), n)
                for j, i in enumerate(ids, 1):
                    self.assertEqual(int(row[f"molecule_id_{j}"]), i)
                    self.assertEqual(row[f"smiles_{j}"], smiles[i])
        self.assertEqual(counts, [0, 50, 1225, 19600, 230300])

    def test_example_values(self):
        fields = ("system_id", "composition_id", "temperature_id")
        states = {
            tuple(row[k] for k in fields): row
            for b in query(ROOT / "examples/data")
            for row in b.to_pylist()
        }
        self.assertEqual(len(states), 3790)
        with (ML / "example.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                state = states.pop(tuple(int(row[k]) for k in fields))
                for k in MIXTURE_TARGETS:
                    self.assertEqual(np.float32(row[k]), np.float32(state[k]))
                for k in (*COMPONENT_TARGETS, "x"):
                    for j, v in enumerate(state["mole_fractions" if k == "x" else k], 1):
                        self.assertEqual(np.float32(row[f"{k}_{j}"]), np.float32(v))
        self.assertFalse(states)

    def test_complete_batches(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            np.savez(
                root / "axes.npz",
                smiles=np.array(["", "O", "CO", "CCO"]),
                descriptors=np.zeros((4, 12), dtype=np.float32),
                descriptor_names=np.array([str(i) for i in range(12)]),
                temperature_K=np.array([298.15, 278.15]),
                system_id_2=np.array([129, 193]),
                molecule_ids_2=np.array([[1, 2], [1, 3]]),
                weights_2=np.array([[1, 1], [1, 2], [2, 1]]),
                is_base_2=np.array([True, False, True]),
            )
            (root / "gE_RT").mkdir()
            np.save(root / "gE_RT/order_2.npy", np.arange(12, dtype="<f4").reshape(2, 2, 3))
            data = Mixtures(2, targets="gE_RT", root=root, include_smiles=True)
            self.assertEqual(len(data), 12)
            self.assertEqual(list(data[6]["smiles"]), ["O", "CCO"])
            self.assertEqual(data[6]["gE_RT"], 3)
            batches = list(data.batches(5, shuffle=True, seed=42))
            values = np.concatenate([b["gE_RT"] for b in batches])
            np.testing.assert_array_equal(np.sort(values), np.arange(12))
            limited = Mixtures(2, targets="gE_RT", root=root, temperature_id=1)
            self.assertEqual(len(limited), 6)
            self.assertEqual(limited[0]["gE_RT"], 6)
            with self.assertRaises(FileNotFoundError):
                Mixtures(2, targets="activity", root=root)
            with self.assertRaises(IndexError):
                data[len(data)]
            # Release the read-only mappings before Windows closes the temporary directory.
            del data, limited
