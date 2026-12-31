"""Materialize only allowed curves. No expansion of per-state descriptor vectors on disk."""

import numpy as np
import torch

from benchmarks.common import BUDGETS, SPLITS, TEMP, grid, labels, systems


def saved(name):
    return np.load(BUDGETS / (name + ".npy"), mmap_mode="r")


def complete(n, rows=None):
    m = len(grid(n)[0])
    if rows is None:
        return np.arange(len(systems(n)[0]) * m, dtype="int32")
    return (np.asarray(rows, dtype="int32")[:, None] * m + np.arange(m, dtype="int32")).ravel()


def scaler(curves):
    mols = set()
    for n, ids in curves.items():
        rows = np.flatnonzero(np.bincount(ids // len(grid(n)[0])))
        mols.update(systems(n)[1][rows].ravel().tolist())
    raw = np.load(SPLITS / "descriptors.npy")
    train = raw[sorted(mols)]
    mu, sd = train.mean(0), train.std(0)
    sd[sd == 0] = 1
    return dict(molecules=sorted(mols), mean=mu.tolist(), std=sd.tolist())


def standardized(scale):
    return ((np.load(SPLITS / "descriptors.npy") - scale["mean"]) / scale["std"]).astype("float32")


class Samples:
    """Compact device table indexed by 5*curve + temperature_id. Padding has zero mass."""

    def __init__(self, curves, scale, device, slots=None):
        self.slots = slots or max(curves)
        self.device = device
        self.count = sum(map(len, curves.values()))
        self.size = self.count * 5
        self.d = torch.as_tensor(standardized(scale), device=device)
        self.temp = torch.tensor((TEMP - 318.15) / 40, device=device, dtype=torch.float32)
        self.mols = torch.zeros(self.count, self.slots, device=device, dtype=torch.int16)
        self.x = torch.zeros(self.count, self.slots, device=device)
        self.ell = torch.zeros(self.count, 5, self.slots, device=device)
        self.first = len(next(iter(curves.values()))) * 5
        offset = 0
        for n, ids in curves.items():
            x = grid(n)[1]
            mol = systems(n)[1]
            y = labels(n)
            for start in range(0, len(ids), 65536):
                s, c = np.divmod(ids[start : start + 65536], len(x))
                sl = slice(offset, offset + len(s))
                self.mols[sl, :n] = torch.as_tensor(mol[s], device=device)
                self.x[sl, :n] = torch.as_tensor(x[c].astype("float32"), device=device)
                self.ell[sl, :, :n] = torch.as_tensor(
                    y[s, :, c, :n].astype("float32"), device=device
                )
                offset += len(s)
        assert offset == self.count

    def batch(self, idx):
        i, t = idx // 5, idx % 5
        x = self.x[i]
        return self.d[self.mols[i].long()], x, self.temp[t], self.ell[i, t]

    def epoch(self, balanced):
        if not balanced:
            return torch.randperm(self.size, device=self.device)
        a, b = self.first, self.size - self.first
        assert a < b
        low = torch.cat([torch.randperm(a, device=self.device) for _ in range((b + a - 1) // a)])[
            :b
        ]
        high = torch.randperm(b, device=self.device) + a
        return torch.stack([low, high], 1).ravel()
