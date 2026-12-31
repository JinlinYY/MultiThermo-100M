"""Run after the numeric baselines and the first B-source models have finished."""

import json
import unittest
from copy import deepcopy
from math import comb

import numpy as np
import pandas as pd
import torch

from benchmarks.baselines import physics
from benchmarks.common import CONFIG, RESULTS, SPLITS, TEMP, grid, labels, partition, systems
from benchmarks.evaluation.metrics import bootstrap
from benchmarks.evaluation.paired import confidence
from benchmarks.learning.cross import source_path
from benchmarks.learning.holdout import protocol
from benchmarks.learning.models import MixtureNet, check_networks
from benchmarks.learning.samples import Samples, complete, saved, scaler
from benchmarks.learning.train import Updates
from benchmarks.learning.transfer import choices
from benchmarks.pipeline import jobs


class ProtocolTests(unittest.TestCase):
    def test_audit(self):
        audit = json.loads((RESULTS / "audit.json").read_text())["rows"]
        self.assertEqual(sum(r["states"] for r in audit), 107647125)
        self.assertEqual(sum(r["states"] - r["base"] for r in audit), 7276500)
        self.assertLess(max(r["max_dx"] for r in audit), 1e-14)
        self.assertLess(max(r["max_df"] for r in audit), 1e-12)
        self.assertTrue(all(r["max_pure"] == 0 for r in audit if r["order"] == 1))

    def test_splits(self):
        rng = np.random.default_rng(2026)
        for n, sizes in [
            (2, [980, 122, 123]),
            (3, [15680, 1960, 1960]),
            (4, [184240, 23030, 23030]),
        ]:
            plan = rng.permutation(comb(50, n))
            for name, expected in zip(
                ("train", "val", "test"), np.split(plan, np.cumsum(sizes)[:2])
            ):
                np.testing.assert_array_equal(partition(n, name), np.sort(expected))
            self.assertEqual(len(np.unique(systems(n)[1][partition(n, "train")])), 50)

    def test_molecular_folds(self):
        exposed = np.zeros(51, int)
        for f in range(10):
            for n, size in [(2, 210), (3, 4310), (4, 57605)]:
                ids, b, c, roles = protocol(f"fold{f}", n)
                mol = systems(n)[1]
                self.assertEqual(len(c), size)
                self.assertEqual(len(b), size)
                self.assertFalse((roles[mol[b]] == 2).any())
                self.assertFalse((roles[mol[c]] == 1).any())
                self.assertTrue((roles[mol[c]] == 2).any(1).all())
                self.assertEqual(
                    scaler({n: ids})["molecules"],
                    np.flatnonzero(roles == 0)[1:].tolist(),
                )
            exposed += roles == 2
        self.assertTrue((exposed[1:] == 1).all())

    def test_nested_budgets(self):
        train = partition(4, "train")
        self.assertTrue(np.array_equal(np.sort(saved("systems")), train))
        val = saved("validation")
        self.assertEqual(len(np.unique(val)), 2000)
        self.assertTrue(np.isin(val // 84, partition(4, "val")).all())
        self.assertTrue((np.unique(val // 84, return_counts=True)[1] == 10).all())
        for task, budgets in [
            ("transfer", sorted(CONFIG["percent"])),
            ("scale", CONFIG["scale"]),
        ]:
            prev = np.empty(0, int)
            for budget in budgets:
                curves = choices(task, budget, "scratch", 17)
                size = round(len(train) * budget / 100) * 84 if task == "transfer" else budget // 5
                self.assertEqual(size, len(curves))
                self.assertTrue(np.array_equal(prev, curves[: len(prev)]))
                prev = curves
        self.assertTrue(
            (np.bincount(saved("scale"), minlength=230300 * 84).reshape(-1, 84)[train] == 1).all()
        )
        for seed in CONFIG["seeds"]:
            for points in (420000, 4200000):
                a, b, c = [choices("density", points, k, seed).reshape(-1, k) for k in (7, 21, 84)]
                self.assertEqual(a.size * 5, points)
                self.assertTrue(np.array_equal(a[: len(b)], b[:, :7]))
                self.assertTrue(np.array_equal(b[: len(c)], c[:, :21]))

    def test_bootstrap(self):
        x = np.random.default_rng(1).normal(size=(30, 2))
        np.testing.assert_allclose(bootstrap(x), confidence(x), atol=1e-12)

    def test_b5(self):
        for t in (1, 2, 4):
            w = np.load(SPLITS / f"thermal{t}.npz")
            train = w["train"]
            self.assertEqual(set(train), set(range(5)) - {t})
            for key, func in [
                ("linear", TEMP),
                ("local", TEMP),
                ("quadratic", TEMP**2),
                ("inverse", 1 / TEMP),
            ]:
                self.assertAlmostEqual(w[key] @ func[train], func[t], places=8)
            if t == 2:
                self.assertEqual(w["nearest"] @ TEMP[train], 298.15)

    def test_subsets(self):
        for n in (2, 3):
            with np.load(SPLITS / f"spatial{n}.npz") as saved_weights:
                mask, z = saved_weights["base"], saved_weights["coords"]
                for model in ("linear", "rbf"):
                    w = saved_weights[model]
                    np.testing.assert_allclose(w @ z[mask], z[~mask], atol=1e-10, rtol=0)
                    np.testing.assert_allclose(w.sum(1), 1.0, atol=1e-10, rtol=0)

    def test_physics(self):
        physics.check()
        for n in (2, 3, 4):
            rows = partition(n, "train")[:4]
            self.assertFalse(physics.evaluate(n, rows, "ideal").any())
            for model in ("rk3", "nrtl", "kohler"):
                y = physics.evaluate(n, rows, model)
                np.testing.assert_allclose(
                    np.sum(grid(n)[1] * y[..., :n], axis=-1), y[..., n], atol=1e-11
                )
        for model in ("rk3", "nrtl"):
            p = pd.read_parquet(RESULTS / f"fits/{model}.parquet")
            y = physics.evaluate(2, np.arange(1225), model)
            mae = abs(y[..., :2] - labels(2)[..., :2]).mean((-1, -2))
            np.testing.assert_allclose(mae.ravel(), p.mae, atol=1e-12)

    def test_ml(self):
        check_networks()
        plan = list(jobs())
        self.assertEqual(len(set(plan)), len(plan))
        self.assertEqual(len([j for j in plan if j[0] == "B3"]), 117)
        for arch in ("sets", "graph"):
            for seed in CONFIG["seeds"]:
                root = source_path(arch, "B", seed)
                rec = json.loads((root / "done.json").read_text())
                self.assertEqual(rec["unique_states"], 238875)
                self.assertEqual(rec["validation_states"], 0)
                self.assertTrue((root / "locked.json").exists())

    def test_saved_predictions(self):
        for arch in ("sets", "graph"):
            root = source_path(arch, "B", 17)
            scale = json.loads((root / "scale.json").read_text())
            net = MixtureNet(arch)
            net.load_state_dict(
                torch.load(root / "weights.pt", map_location="cpu", weights_only=True)
            )
            net.eval()
            for n in (3, 4):
                net.set_order(n)
                ids = complete(n, partition(n, "test")[:2])
                data = Samples({n: ids}, scale, "cpu")
                d, x, t, y = data.batch(torch.arange(data.size))
                with torch.no_grad():
                    pred = net(d, x, t).numpy().reshape(2, -1, 5, n).transpose(0, 2, 1, 3)
                ref = np.load(RESULTS / f"B2/{arch}_B_17_{n}/ell.npy", mmap_mode="r")[:2]
                np.testing.assert_allclose(pred, ref, atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA device")
    def test_graph_replay(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            torch.manual_seed(17)
            curves = {2: complete(2, partition(2, "train")[:80])}
            data = Samples(curves, scaler(curves), "cuda")
            a = MixtureNet("sets").cuda()
            b = deepcopy(a)
            eager, replay = Updates(a, data), Updates(b, data)
            for ids in data.epoch(False).split(CONFIG["batch"]):
                replay.step(ids)
                eager.idx.copy_(replay.idx)
                eager.weight.copy_(replay.weight)
                eager.update()
            for left, right in zip(a.parameters(), b.parameters()):
                torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
