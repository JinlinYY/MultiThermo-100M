"""Recheck all release-compatible LLE tie lines using the regular simplex metric."""

from ast import literal_eval

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.interpolate import LinearNDInterpolator

from analysis.paths import input_table

from .evaluate import DATA, GRIDS, OUT, matrix


def main():
    original = input_table("experiments/grid_lle.csv")
    frame = pd.read_csv(original)
    assert len(frame) == 37 and frame.ids.nunique() == 5
    src = GRIDS[GRIDS.n_components == 3].sort_values("composition_id")
    weights = np.stack(src.weights)
    grid = weights / weights.sum(axis=1, keepdims=True)
    all_nodes = np.ones(109, dtype=bool)
    assert grid.shape == (109, 3)
    for t, lines in frame.groupby("T", sort=False):
        sids = {
            s: sum(i << (6 * j) for j, i in enumerate(literal_eval(s))) for s in lines.ids.unique()
        }
        db = ds.dataset(DATA / "thermodynamics" / f"T{t:.2f}K" / "order=3", format="parquet")
        raw = db.to_table(
            columns=["system_id", "temperature", "composition_id", "mole_fractions", "ln_gamma"],
            filter=ds.field("system_id").isin(list(sids.values())),
            use_threads=False,
        ).to_pandas()
        assert raw.temperature.eq(t).all()
        for ids, block in lines.groupby("ids"):
            q = raw[raw.system_id == sids[ids]].sort_values("composition_id")
            assert np.array_equal(q.composition_id, np.arange(109))
            np.testing.assert_allclose(np.stack(q.mole_fractions), grid, rtol=0, atol=1e-14)
            y = np.stack(q.ln_gamma)
            legacy = LinearNDInterpolator(grid[:, :2], y)
            x = np.vstack([np.stack(block[phase].map(literal_eval)) for phase in ("alpha", "beta")])
            assert x.min() >= 0.1 - 1e-12
            np.testing.assert_allclose(x.sum(axis=1), 1, rtol=0, atol=1e-12)
            op, _, _ = matrix(grid, all_nodes, x)

            def residual(pred):
                a, b = np.split(np.log(x) + pred, 2)
                return np.abs(a - b).mean(axis=1)

            np.testing.assert_allclose(residual(legacy(x[:, :2])), block.grid, rtol=0, atol=1e-12)
            frame.loc[block.index, "grid_helmert"] = residual(op @ y)
    assert np.isfinite(frame.grid_helmert).all()
    # Append a column without changing the source file or its field formatting.
    rows = original.read_text(encoding="utf-8-sig").splitlines()
    assert len(rows) == len(frame) + 1
    out = OUT / "grid_lle_compare.csv"
    out.write_text(
        "\n".join(
            line + "," + val
            for line, val in zip(rows, ["grid_helmert", *map(str, frame.grid_helmert)], strict=True)
        )
        + "\n",
        encoding="utf-8",
    )
    pd.testing.assert_frame_equal(frame, pd.read_csv(out), rtol=0, atol=1e-15)
    for k in ("model", "grid", "grid_helmert"):
        delta = (frame[k] - frame.model).abs()
        print(k, "mean", frame[k].mean(), "MAE vs direct", delta.mean(), "max", delta.max())
    shift = (frame.grid_helmert - frame.grid).abs()
    print("changed (>1e-12)", shift.gt(1e-12).sum(), "mean", shift.mean(), "max", shift.max())
    print("averages by system")
    print(frame.groupby("ids")[["model", "grid", "grid_helmert"]].mean())


if __name__ == "__main__":
    main()
