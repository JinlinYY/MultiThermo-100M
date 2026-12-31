"""Recalculate selected ternary and quaternary states to check signs and component order."""

from functools import lru_cache
from hashlib import sha256

import numpy as np
import pandas as pd

from analysis.paths import OUT as RESULTS
from analysis.paths import ROOT, input_table
from multithermo.cosmo import ENGINE, PARAM, calculate
from multithermo.grid import molecule_ids

OUT = RESULTS / "matched"


molecules = pd.read_parquet(ROOT / "data/metadata/molecules.parquet").set_index("molecule_id")
files = {}
for idx, row in molecules.iterrows():
    path = ROOT / row.cosmo_file_path
    assert sha256(path.read_bytes()).hexdigest() == row.cosmo_sha256
    files[idx] = str(path)


@lru_cache(None)
def direct(sid, temperature, x, added):
    ids = tuple(molecule_ids(sid))
    weights = (
        (1, 1, 1) if x == 0 else tuple(round((x if i == added else (1 - x) / 3) * 10) for i in ids)
    )
    _, results, _, _, error = calculate((ids, [files[i] for i in ids], [weights], temperature))
    if error:
        raise ValueError(error)
    return {i: v for i, v in zip(ids, results[0]["ln_gamma"], strict=True)}


def main():
    extremes = pd.read_csv(input_table("matched/extremes.csv"))
    ex = pd.read_csv(input_table("matched/examples.csv"))
    rows = []
    for row in pd.concat([extremes, ex[ex.x_D > 0]], ignore_index=True).itertuples():
        three = direct(row.ternary_id, row.T, 0.0, None)
        four = direct(row.system_id, row.T, row.x_D, row.added_id)
        assert set(four) - set(three) == {row.added_id} and len(three) == 3 and len(four) == 4
        a, b = three[row.component_id], four[row.component_id]
        rows.append(
            dict(
                T=row.T,
                x_D=row.x_D,
                system_id=row.system_id,
                added_id=row.added_id,
                component_id=row.component_id,
                err3=abs(a - row.ln3),
                err4=abs(b - row.ln4),
                err_delta=abs(b - a - row.delta),
            )
        )
    out = pd.DataFrame(rows).drop_duplicates()
    errors = out[["err3", "err4", "err_delta"]].to_numpy()
    print(
        f"{ENGINE} {PARAM} {len(out)} comparisons, {direct.cache_info().currsize} solver calls, "
        f"maximum absolute discrepancies {errors.max(0)}"
    )
    assert np.isfinite(errors).all() and errors.max() < 1e-8
    out.to_csv(OUT / "verification.csv", index=False)


if __name__ == "__main__":
    main()
