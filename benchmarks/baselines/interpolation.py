"""B1 hidden subset labels and B5 leave-one-temperature-out."""

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator, RBFInterpolator, interp1d
from scipy.spatial import Delaunay, distance_matrix

from benchmarks.common import RESULTS, SPLITS, TEMP, grid, labels
from benchmarks.evaluation.metrics import Score


def basis(x):
    return np.column_stack(
        [
            x[:, 0] ** (i - j) * (x[:, -1] ** j)
            for i in range(4)
            for j in range(i + 1 if x.shape[1] > 1 else 1)
        ]
    )


def spatial(n):
    _, x, base = grid(n)
    z = x[:, :1] if n == 2 else np.column_stack([x[:, 1] + x[:, 2] / 2, np.sqrt(3) * x[:, 2] / 2])
    train, target = z[base], z[~base]
    eye = np.eye(len(train))
    if n == 2:
        linear = interp1d(train[:, 0], eye, axis=0)(target[:, 0])
        cells = np.argsort(train[:, 0])
    else:
        tri = Delaunay(train)
        linear = LinearNDInterpolator(tri, eye)(target)
        cells = tri.simplices
    dist = distance_matrix(target, train)
    nearest = np.abs(dist - dist.min(1, keepdims=True)) < 1e-13
    weights = dict(
        nearest=nearest / nearest.sum(1, keepdims=True),
        linear=linear,
        cubic=basis(target) @ np.linalg.pinv(basis(train)),
        rbf=RBFInterpolator(train, eye, kernel="thin_plate_spline", degree=1, smoothing=0)(target),
    )
    for key, w in weights.items():
        assert np.max(abs(w.sum(1) - 1)) < 1e-10
        if key != "nearest":
            assert np.max(abs(w @ train - target)) < 1e-10
    np.savez(SPLITS / f"spatial{n}.npz", **weights, cells=cells, base=base, coords=z)
    return weights


def thermal(t):
    train = np.flatnonzero(np.arange(5) != t)
    temp = TEMP[train]
    a, b = np.lexsort((temp, abs(temp - TEMP[t])))[:2]
    eye = np.eye(4)
    frac = (TEMP[t] - temp[a]) / (temp[b] - temp[a])

    def fit(x, degree):
        z = (x - x[train].mean()) / x[train].std()
        design = np.vander(z, degree + 1)
        return design[t] @ np.linalg.pinv(design[train])

    w = dict(
        nearest=eye[a],
        local=(1 - frac) * eye[a] + frac * eye[b],
        linear=fit(TEMP, 1),
        inverse=fit(1 / TEMP, 1),
        quadratic=fit(TEMP, 2),
    )
    assert t not in train and len(train) == 4 and np.allclose(np.array(list(w.values())).sum(1), 1)
    np.savez(SPLITS / f"thermal{t}.npz", **w, train=train)
    return train, w


def recover(n):
    y = labels(n)
    base = grid(n)[2]
    for key, w in spatial(n).items():
        score = Score(f"B1/recover{n}_{key}", n, np.arange(len(y)), cids=~base)
        for i in range(0, len(y), 512):
            block = y[i : i + 512]
            score.add(block[:, :, ~base], w @ block[:, :, base])
        score.finish()
        freq = []
        for p in range(n + 1, 5):
            calls = np.load(SPLITS / f"{p}to{n}.npy")[:, ~base]
            denom = calls.sum() * 5
            for name, err in zip(["ell", "f"], score.errors):
                freq.append(
                    dict(
                        direction=f"{p}to{n}",
                        metric=name,
                        added_calls=denom,
                        mae=(err.sum(1) * calls).sum() / denom,
                    )
                )
        pd.DataFrame(freq).to_csv(score.folder / "calls.csv", index=False)


def temperature(n, t):
    y = labels(n)
    train, weights = thermal(t)
    for key, w in weights.items():
        name = f"B5/order{n}_t{t}_{key}"
        if (RESULTS / name / "metrics.csv").exists():
            continue
        score = Score(name, n, np.arange(len(y)), [t])
        for i in range(0, len(y), 1024):
            block = y[i : i + 1024]
            pred = np.einsum("t,stck->sck", w, block[:, train])
            score.add(block[:, t : t + 1], pred[:, None])
        score.finish()


def smoke():
    from benchmarks.common import partition

    for n in (2, 3, 4):
        y = labels(n)[partition(n, "train")[:4]]
        for t in (2, 1, 4):
            train, w = thermal(t)
            assert np.isfinite(np.einsum("t,stck->sck", w["quadratic"], y[:, train])).all()
        if n < 4:
            base = grid(n)[2]
            assert np.isfinite(spatial(n)["linear"] @ y[:, :, base]).all()


if __name__ == "__main__":
    smoke()
    for order in (2, 3):
        recover(order)
    for order in (2, 3, 4):
        for tid in (2, 1, 4):
            temperature(order, tid)
