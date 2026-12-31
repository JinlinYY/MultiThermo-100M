"""Scoring of blocks [system, temperature, composition, channel]."""

import time
from collections import defaultdict

import numpy as np
import pandas as pd

from benchmarks.common import CONFIG, RESULTS, SPLITS, grid, systems


def bootstrap(differences, seed=2026):
    """Shared system resamples for all columns of a paired comparison."""
    a = np.asarray(differences)
    assert a.ndim == 2 and np.isfinite(a).all()
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(CONFIG["bootstrap"]):
        sample = rng.integers(len(a), size=len(a))
        out.append(
            [np.mean(col[sample]) for col in np.ascontiguousarray(a.T)]
            if not a.flags.c_contiguous
            else np.mean(a[sample], axis=0)
        )
    return np.stack([a.mean(0), *np.percentile(out, [2.5, 97.5], axis=0)], axis=1)


def chemistry(n, rows):
    mol = systems(n)[1][rows]
    desc = np.load(SPLITS / "descriptors.npy")
    water = mol == 1
    donor = (desc[mol, 5] > 0) | water
    acceptor = (desc[mol, 6] > 0) | water
    partners = (donor[:, :, None] & acceptor[:, None, :] & ~np.eye(n, dtype=bool)).any((1, 2))
    return water.any(1), partners


class Score:
    """Keep exact state errors until quantiles are computed. Persist system and temperature means."""

    def __init__(self, name, n, rows, temps=range(5), cids=None, roles=None):
        self.name, self.n, self.rows = name, n, rows
        self.folder = RESULTS / name
        self.folder.mkdir(exist_ok=True, parents=True)
        self.temps = np.asarray(list(temps))
        self.x = grid(n)[1] if cids is None else grid(n)[1][cids]
        self.errors = np.empty((2, len(rows), len(self.temps), len(self.x)), dtype=np.float64)
        self.i = 0
        self.sums = np.zeros((2, 4))
        self.groups = defaultdict(lambda: np.zeros(3))
        self.water, self.hb = chemistry(n, rows)
        self.roles = roles
        self.start = time.monotonic()

    def add(self, y, pred):
        size = len(y)
        sl = slice(self.i, self.i + size)
        self.i += size
        assert y.shape == pred.shape == (*self.errors[0, sl].shape, self.n + 1)
        err = np.abs(y - pred)
        valid = np.isfinite(err).all(-1)
        if not valid.all():
            err[~valid] = np.nan
        a, b = self.errors[:, sl]
        a[:] = err[..., :-1].mean(-1)
        b[:] = err[..., -1]
        for j, k in enumerate((slice(None, -1), -1)):
            truth = y[..., k] if valid.all() else y[valid][..., k]
            diff = err[..., k] if valid.all() else err[valid][..., k]
            self.sums[j] += [
                truth.size,
                truth.sum(),
                np.square(truth).sum(),
                np.square(diff).sum(),
            ]

        def group(name, mask):
            mask = valid & mask
            self.groups[name] += [
                mask.sum(),
                np.sum(a, where=mask),
                np.sum(b, where=mask),
            ]

        def component(name, mask):
            mask = valid[..., None] & mask
            self.groups[name] += [mask.sum(), np.sum(err[..., :-1], where=mask), 0.0]

        for code, mask in enumerate(
            (self.x <= 0.1, (self.x > 0.1) & (self.x <= 0.5), self.x > 0.5)
        ):
            component(f"component_x{code}", mask)
        if self.name.startswith(("B1", "B5")):
            for key, attr in (("water", self.water), ("hbond", self.hb)):
                for k in (0, 1):
                    group(f"{key}{k}", attr[sl, None, None] == k)
            level = np.digitize(np.abs(y[..., :-1]).max(-1), CONFIG["nonideality_edges"])
            for k in range(3):
                group(f"nonideal{k}", level == k)
        if self.roles is not None:
            novel = self.roles[systems(self.n)[1][self.rows[sl]]] == 2
            mass = np.round(novel @ self.x.T, 10)
            for k in range(1, self.n + 1):
                group(f"unseen{k}", novel.sum(1)[:, None, None] == k)
            for k, mask in enumerate((mass <= 0.1, (mass > 0.1) & (mass <= 0.5), mass > 0.5)):
                group(f"mass{k}", mask[:, None, :])
            component("component_new", novel[:, None, None, :])
            component("component_known", ~novel[:, None, None, :])

    def finish(self):
        assert self.i == len(self.rows)
        ids, mol = systems(self.n)
        count = np.isfinite(self.errors[0]).sum(-1)
        tab = dict(
            system_id=np.repeat(ids[self.rows], len(self.temps)),
            temperature_id=np.tile(self.temps.astype("int8"), self.i),
            count=count.ravel().astype("int16"),
        )
        summary = dict(
            run=self.name,
            n=self.n,
            systems=self.i,
            planned=self.errors[0].size,
            valid=int(count.sum()),
            coverage=count.sum() / self.errors[0].size,
        )
        if self.roles is not None:
            tab["unseen"] = np.repeat((self.roles[mol[self.rows]] == 2).sum(1), len(self.temps))
        for key, e, (num, s, ss, sse) in zip(("ell", "f"), self.errors, self.sums):
            tab[key] = (np.nansum(e, axis=-1) / np.where(count, count, np.nan)).ravel()
            summary[key] = np.nanmean(np.nanmean(e, axis=(1, 2)))
            summary[key + "_rmse"] = np.sqrt(sse / num)
            summary[key + "_r2"] = 1 - sse / (ss - s * s / num) if ss > s * s / num else np.nan
            for q, value in zip(("p95", "p99", "max"), np.nanpercentile(e, [95, 99, 100])):
                summary[key + "_" + q] = value
        pd.DataFrame(tab).to_parquet(
            self.folder / "system.parquet", index=False, compression="zstd"
        )
        groups = []
        for name, (k, a, b) in self.groups.items():
            if k:
                groups.append(
                    [
                        name,
                        int(k),
                        a / k,
                        b / k if not name.startswith("component") else np.nan,
                    ]
                )
        pd.DataFrame(groups, columns=["group", "count", "ell", "f"]).to_csv(
            self.folder / "groups.csv", index=False
        )
        summary["score_seconds"] = time.monotonic() - self.start
        pd.DataFrame([summary]).to_csv(self.folder / "metrics.csv", index=False)
        print(
            self.name,
            summary["ell"],
            summary["f"],
            "coverage",
            summary["coverage"],
            flush=True,
        )
        return summary
