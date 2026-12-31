"""Evaluate original UNIFAC only where all required main-group interactions exist."""

import ast
from itertools import permutations

import numpy as np
import pandas as pd
import thermo.unifac as uf

from analysis.paths import META, input_table
from analysis.paths import OUT as RESULTS

OUT = RESULTS / "experiments"


def compare(frame, n, molecules):
    groups = {
        m.molecule_id: uf.UNIFAC_group_assignment_DDBST(m.cas_number, "UNIFAC")
        for m in molecules.itertuples()
    }
    out = []
    for rec in frame.itertuples():
        ids = ast.literal_eval(rec.ids)
        assert len(ids) == n
        xs = np.array([ast.literal_eval(rec.alpha), ast.literal_eval(rec.beta)])
        assert xs.min() > 0 and np.isfinite(xs).all()
        xs /= xs.sum(1, keepdims=True)
        np.testing.assert_allclose(abs(np.diff(np.log(xs), axis=0)).mean(), rec.ideal, atol=1e-7)
        sets = [groups[i] for i in ids]
        if not all(sets):
            raise ValueError(f"Missing groups for {ids}")
        main = sorted({uf.UFSG[j].main_group_id for s in sets for j in s})
        missing = [(a, b) for a, b in permutations(main, 2) if b not in uf.UFIP.get(a, {})]
        value = np.nan
        if not missing:
            activities = []
            for x in xs:
                model = uf.UNIFAC.from_subgroups(
                    T=rec.T,
                    xs=x.tolist(),
                    chemgroups=sets,
                    subgroups=uf.UFSG,
                    interaction_data=uf.UFIP,
                    version=0,
                )
                gamma = np.array(model.gammas())
                check = uf.UNIFAC_gammas(
                    rec.T,
                    x.tolist(),
                    sets,
                    subgroup_data=uf.UFSG,
                    interaction_data=uf.UFIP,
                    modified=False,
                )
                np.testing.assert_allclose(gamma, check, rtol=1e-10, atol=1e-12)
                activities.append(np.log(x * gamma))
            value = np.abs(activities[0] - activities[1]).mean()
            assert np.isfinite(value)
        out.append(
            (
                n,
                rec.doi,
                rec.block,
                rec.row,
                rec.ids,
                rec.T,
                rec.model,
                rec.ideal,
                value,
                str(missing),
            )
        )
    frame = pd.DataFrame(out, columns="n doi block row ids T cosmo ideal unifac missing".split())
    frame.to_csv(OUT / f"unifac{n}.csv", index=False)
    for desc, sub in (("all", frame), ("paired", frame.dropna(subset=["unifac"]))):
        print(n, desc, len(sub), sub.ids.nunique(), (sub.cosmo < sub.unifac).sum())
        print(sub[["cosmo", "ideal", "unifac"]].quantile([0.5, 0.95]))
    print(frame.missing.value_counts().head())


if __name__ == "__main__":
    meta = pd.read_parquet(META / "molecules.parquet")
    lookup = meta[["molecule_id", "name", "cas_number"]].copy()
    lookup["assignments"] = lookup.cas_number.map(
        lambda cas: uf.UNIFAC_group_assignment_DDBST(cas, "UNIFAC")
    )
    lookup.to_csv(OUT / "unifac_groups.csv", index=False)
    for n, path in [
        (3, input_table("experiments/ties.csv")),
        (4, input_table("experiments/ties4.csv")),
    ]:
        compare(pd.read_csv(path), n, meta)
