"""Compare activities at reported quaternary tie-line endpoints.
The measured mole fractions are stored in units of 1/10000.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.interpolate import LinearNDInterpolator

from analysis.interpolation.evaluate import GRIDS, matrix
from analysis.paths import DATA, META, OUT, ROOT
from multithermo.cosmo import ENGINE, PARAM, calculate
from multithermo.grid import system_id

HERE = OUT / "experiments"


T = 298.15
DOI = {1992: "10.1021/je00006a038", 1993: "10.1252/kakoronbunshu.19.333"}
# Original component sequence, page number, numbers of rows on planes R1-R3.
TABLES = {
    (1992, 3): ((33, 2, 6, 37), 278, [7, 8, 8]),
    (1992, 7): ((33, 2, 6, 34), 279, [6, 7, 8]),
    (1992, 9): ((33, 2, 41, 34), 280, [6, 7, 8]),
    (1993, 3): ((35, 2, 6, 37), 335, [7, 7, 7]),
    (1993, 4): ((33, 2, 37, 34), 335, [7, 7, 7]),
}
CAS = {
    2: "67-56-1",
    6: "71-43-2",
    33: "142-82-5",
    34: "111-65-9",
    35: "540-84-1",
    37: "108-88-3",
    41: "106-42-3",
}
MOL = pd.read_parquet(META / "molecules.parquet").set_index("molecule_id")


def surface(i):
    assert MOL.at[i, "cas_number"] == CAS[i]
    path = ROOT / MOL.at[i, "cosmo_file_path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == MOL.at[i, "cosmo_sha256"]
    return str(path)


def read_measurements():
    raw = pd.read_csv(Path(__file__).with_name("measurements.csv"), dtype=int)
    assert set(raw.groupby(["year", "table"]).groups) == set(TABLES)
    assert not raw.duplicated(["year", "table", "plane", "position"]).any()
    # All three tables share the binary alkane pair and methanol endpoints
    # once the aromatic component vanishes. This cross-check anchors the
    # 1992 Table VII columns against a legible independent page image.
    boundaries = raw.loc[raw.position == 1].set_index(["year", "table", "plane"]).sort_index()
    for key in [(1992, 7), (1992, 9)]:
        np.testing.assert_array_equal(boundaries.loc[key].values, boundaries.loc[(1993, 4)].values)
    for (year, table), group in raw.groupby(["year", "table"]):
        ids, page, lengths = TABLES[year, table]
        assert group.groupby("plane").size().tolist() == lengths
        assert [list(p.position) for _, p in group.groupby("plane")] == [
            list(range(1, n + 1)) for n in lengths
        ]
        w = group[["a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4"]].to_numpy().reshape(-1, 2, 4)
        assert (w >= 0).all() and (w.sum(axis=-1) == 10000).all()
        keep = (w > 0).all(axis=(1, 2))
        assert np.array_equal(keep, group.position.to_numpy() > 1)
        assert (w[~keep, :, 2] == 0).all()
        assert (w[:, 0, 1] < w[:, 1, 1]).all()  # Phase 2 is methanol-rich.
        canonical = tuple(sorted(ids))
        # Track table position (including the boundaries) before selecting.
        chosen = group.assign(row=np.arange(1, len(group) + 1)).loc[keep]
        ordered = w[keep][:, :, np.argsort(ids)]
        assert np.unique(ordered.reshape(len(chosen), -1), axis=0).shape[0] == len(chosen)
        yield year, table, page, chosen, canonical, ordered


def evaluate():
    rows = []
    for year, table, page, chosen, ids, weights in read_measurements():
        w = [tuple(map(int, v)) for v in weights.reshape(-1, 4)]
        _, result, _, _, error = calculate((ids, [surface(i) for i in ids], w, T))
        if error:
            raise RuntimeError(error)
        x = weights / 10000.0
        assert np.array_equal([v["mole_fractions"] for v in result], x.reshape(-1, 4))
        lng = np.array([v["ln_gamma"] for v in result]).reshape(x.shape)
        model = np.abs(np.diff(np.log(x) + lng, axis=1)[:, 0])
        ideal = np.abs(np.diff(np.log(x), axis=1)[:, 0])
        assert np.isfinite(model).all() and np.isfinite(ideal).all()
        for j, record in enumerate(chosen.itertuples()):
            rows.append(
                dict(
                    doi=DOI[year],
                    year=year,
                    page=page,
                    block=table,
                    row=record.row,
                    plane=record.plane,
                    position=record.position,
                    ids=ids,
                    T=T,
                    unit="Mole fraction",
                    alpha=tuple(x[j, 0].tolist()),
                    beta=tuple(x[j, 1].tolist()),
                    model=model[j].mean(),
                    model_max=model[j].max(),
                    ideal=ideal[j].mean(),
                    ideal_max=ideal[j].max(),
                    ln_gamma_alpha=tuple(lng[j, 0].tolist()),
                    ln_gamma_beta=tuple(lng[j, 1].tolist()),
                    in_hull=bool(weights[j].min() >= 1000),
                    grid=np.nan,
                )
            )
    return pd.DataFrame(rows)


def interpolate_inside_hull(d):
    # Match the regular-simplex test in interpolation/compare_tielines.py.
    weights = np.stack(GRIDS[GRIDS.n_components == 4].sort_values("composition_id").weights)
    grid = weights / weights.sum(axis=1, keepdims=True)
    assert grid.shape == (84, 4)
    db = ds.dataset(DATA / "thermodynamics" / f"T{T:.2f}K" / "order=4", format="parquet")
    for ids, subset in d.loc[d.in_hull].groupby("ids"):
        q = (
            db.to_table(
                columns=["mole_fractions", "ln_gamma", "composition_id"],
                filter=ds.field("system_id") == system_id(ids),
            )
            .to_pandas()
            .sort_values("composition_id")
        )
        assert len(q) == q.composition_id.nunique() == 84
        np.testing.assert_array_equal(q.composition_id, np.arange(84))
        np.testing.assert_allclose(np.stack(q.mole_fractions), grid, atol=1e-14, rtol=0)
        lng = np.stack(q.ln_gamma)
        x = np.vstack([np.stack(subset[phase]) for phase in ("alpha", "beta")])
        op, _, _ = matrix(grid, np.ones(84, dtype=bool), x)

        def residual(pred):
            a, b = np.split(np.log(x) + pred, 2)
            return np.abs(a - b).mean(axis=1)

        d.loc[subset.index, "grid_helmert"] = residual(op @ lng)
        # Preserve the legacy 3-coordinate counterpart for sensitivity.
        interp = LinearNDInterpolator(grid[:, :3], lng)
        d.loc[subset.index, "grid"] = residual(interp(x[:, :3]))
    assert (d.grid.notna() == d.in_hull).all()
    assert (d.grid_helmert.notna() == d.in_hull).all()


def main():
    manifest = json.loads((META / "manifest.json").read_text())
    assert manifest["engine"] == ENGINE and manifest["parameters"] == PARAM
    d = evaluate()
    assert len(d) == 92 and d.ids.nunique() == 5
    interpolate_inside_hull(d)
    assert d.groupby("year").in_hull.sum().to_dict() == {1992: 3, 1993: 1}
    d.to_csv(HERE / "ties4.csv", index=False)
    summary = []
    for name, subset in [("All", d), *d.groupby("year"), *d.groupby(["year", "block"])]:
        grid = subset[subset.in_hull]
        summary.append(
            dict(
                subset=str(name),
                n=len(subset),
                systems=subset.ids.nunique(),
                model_mean=subset.model.mean(),
                model_median=subset.model.median(),
                model_p95=subset.model.quantile(0.95),
                ideal_median=subset.ideal.median(),
                model_lt_ideal=(subset.model < subset.ideal).sum(),
                grid_n=len(grid),
                grid_mean=grid.grid.mean(),
                grid_direct_mean=grid.model.mean(),
                grid_mae=(grid.grid - grid.model).abs().mean(),
                grid_helmert_mean=grid.grid_helmert.mean(),
                grid_helmert_mae=(grid.grid_helmert - grid.model).abs().mean(),
            )
        )
    report = pd.DataFrame(summary)
    print(report.to_string(index=False))
    report.to_csv(HERE / "summary.csv", index=False)


if __name__ == "__main__":
    main()
