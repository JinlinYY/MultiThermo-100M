"""Memory-mapped NumPy batches of MultiThermo-100M states, indexed by whole systems."""

import os
from math import gcd
from operator import index
from pathlib import Path

import numpy as np

COMPONENT_TARGETS = (
    "ln_gamma",
    "gamma",
    "activity",
    "excess_chemical_potential",
    "ln_gamma_combinatorial",
    "ln_gamma_residual",
)
MIXTURE_TARGETS = ("gE_RT", "gE", "gmix_RT", "gmix", "gE_combinatorial", "gE_residual")
TARGETS = COMPONENT_TARGETS + MIXTURE_TARGETS


class Mixtures:
    """States of one component count. Targets map directly to the original property names.

    Each order includes every system at every composition and temperature.
    Pass targets as a name or sequence. With no selection all twelve targets are required.
    """

    def __init__(
        self,
        order,
        targets=TARGETS,
        *,
        root=None,
        temperature_id=None,
        include_smiles=False,
    ):
        self.order = index(order)
        if self.order not in range(1, 5):
            raise ValueError("order must be 1, 2, 3 or 4")
        self.root = (
            Path(
                root
                if root is not None
                else os.getenv("MULTITHERMO_ML", Path(__file__).resolve().parent)
            )
            .expanduser()
            .resolve()
        )
        self.targets = (targets,) if isinstance(targets, str) else tuple(targets)
        if (
            not self.targets
            or len(set(self.targets)) != len(self.targets)
            or set(self.targets) - set(TARGETS)
        ):
            raise ValueError(f"Choose distinct targets from {TARGETS}")
        self.include_smiles = include_smiles
        with np.load(self.root / "axes.npz", allow_pickle=False) as axes:
            self.smiles = axes["smiles"]
            self.descriptors = axes["descriptors"]
            self.descriptor_names = axes["descriptor_names"]
            self.temperature_K = axes["temperature_K"]
            self.system_ids = axes[f"system_id_{self.order}"]
            self.molecule_ids = axes[f"molecule_ids_{self.order}"]
            self.weights = axes[f"weights_{self.order}"]
            self.is_base = axes[f"is_base_{self.order}"]
        self.x = (self.weights / self.weights.sum(axis=1, keepdims=True)).astype(np.float32)
        if temperature_id is not None and index(temperature_id) not in range(
            len(self.temperature_K)
        ):
            raise ValueError("temperature_id must be 0, 1, 2, 3 or 4")
        self.tids = (
            np.arange(len(self.temperature_K))
            if temperature_id is None
            else np.array([temperature_id])
        )
        self.width = len(self.x) * len(self.tids)
        self._arrays = None
        self._open()

    def _open(self):
        if self._arrays is not None:
            return
        shape = (len(self.temperature_K), len(self.system_ids), len(self.x))
        arrays = {}
        for name in self.targets:
            file = self.root / name / f"order_{self.order}.npy"
            if not file.is_file():
                raise FileNotFoundError(f"Download the {name} target. Expected {file}")
            array = np.load(file, mmap_mode="r", allow_pickle=False)
            want = shape + ((self.order,) if name in COMPONENT_TARGETS else ())
            if array.shape != want or array.dtype != np.dtype("<f4"):
                raise ValueError(f"Unexpected shape or dtype for {file}")
            arrays[name] = array
        self._arrays = arrays

    def __getstate__(self):
        # Spawned data-loader workers reopen the mappings instead of copying target arrays.
        return dict(self.__dict__, _arrays=None)

    def __len__(self):
        return len(self.system_ids) * self.width

    def __getitem__(self, item):
        """Return one state or a batch given integer indices for this component count."""
        i = np.asarray(item)
        if i.ndim > 1 or i.dtype.kind not in "iu" or (i < 0).any() or (i >= len(self)).any():
            raise IndexError("Use a valid nonnegative index or a vector of indices")
        self._open()
        row, offset = np.divmod(i.astype(np.int64, copy=False), self.width)
        temp, c = np.divmod(offset, len(self.x))
        s, t = row, self.tids[temp]
        mol = self.molecule_ids[s].astype(np.int64)
        result = {
            "n_components": np.full_like(s, self.order),
            "system_index": s,
            "system_id": self.system_ids[s],
            "temperature_id": t,
            "temperature_K": self.temperature_K[t].astype(np.float32),
            "composition_id": c,
            "is_base": self.is_base[c],
            "molecule_ids": mol,
            "descriptors": self.descriptors[mol],
            "x": self.x[c],
        }
        if self.include_smiles:
            result["smiles"] = self.smiles[mol]
        for name, values in self._arrays.items():
            value = values[t, s, c]
            result[name] = value.copy() if i.ndim == 0 else value
        return result

    def batches(self, batch_size=1024, *, shuffle=False, seed=0):
        """Yield every state once, with optional system and within-block shuffling."""
        size = index(batch_size)
        if size < 1:
            raise ValueError("batch_size must be positive")
        if not shuffle:
            for start in range(0, len(self), size):
                yield self[np.arange(start, min(start + size, len(self)))]
            return
        rng = np.random.default_rng(seed)
        systems = rng.permutation(len(self.system_ids))
        # Every block except the last holds an integer multiple of batch_size states.
        unit = size // gcd(size, self.width)
        block = max(1, 1024 // unit) * unit
        for start in range(0, len(systems), block):
            selected = systems[start : start + block]
            idx = (selected[:, None] * self.width + np.arange(self.width)).ravel()
            rng.shuffle(idx)
            for j in range(0, len(idx), size):
                yield self[idx[j : j + size]]
