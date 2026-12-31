"""Audit child identities with integer ratios. No thermodynamic values are estimated."""

import json
from fractions import Fraction
from itertools import combinations
from math import comb, gcd

import numpy as np
import pandas as pd

from .paths import META, OUT, input_table


def audit():
    raw = pd.read_parquet(META / "compositions.parquet")
    pool, base, by_id = {}, {}, {}
    for n in range(1, 5):
        grid = raw[raw.n_components == n]
        pool[n] = {tuple(map(int, r.weights)): r.composition_id for r in grid.itertuples()}
        base[n] = {tuple(map(int, r.weights)) for r in grid.itertuples() if r.is_base}
        assert len(pool[n]) == len(grid)
        by_id[n] = {v: k for k, v in pool[n].items()}
    tpl = pd.read_parquet(META / "projection_templates.parquet")
    edges = {
        (r.n_components, r.composition_id, tuple(r.positions)): (
            r.subset_composition_id,
            Fraction(r.weight_num, r.weight_den),
        )
        for r in tpl.itertuples()
    }
    assert len(edges) == len(tpl) == sum(len(pool[n]) * (2**n - 1) for n in pool)
    links = []
    for n in pool:
        for parent, cid in pool[n].items():
            for k in range(1, n + 1):
                for pos in combinations(range(n), k):
                    keep = tuple(parent[i] for i in pos)
                    child = tuple(x // gcd(*keep) for x in keep)
                    assert edges[n, cid, pos] == (pool[k][child], Fraction(sum(keep), sum(parent)))
                    if parent in base[n] and k < n:
                        links.append(
                            (
                                n,
                                k,
                                cid,
                                pos,
                                parent,
                                child,
                                pool[k][child],
                                int(child in base[k]),
                                1,
                            )
                        )
    links = pd.DataFrame(
        links,
        columns="parent_n child_n parent_id positions parent child child_id before after".split(),
    )
    links.to_csv(OUT / "projection_links.csv", index=False)
    totals = links.groupby(["parent_n", "child_n"])[["before", "after"]].sum()
    totals["fraction"] = totals.before / totals.after
    totals.to_csv(OUT / "coverage.csv")
    abc = links[(links.parent_n == 4) & (links.child_n == 3)]
    levels = abc[abc.positions.map(lambda p: p == (0, 1, 2))].copy()
    levels["xD"] = levels.parent.map(lambda p: p[3] / sum(p))
    levels[["xA", "xB", "xC"]] = np.stack(levels.child.map(lambda p: np.array(p) / sum(p)))
    levels.to_csv(OUT / "layers.csv", index=False)
    siblings = links[links.parent_n == 4].groupby("parent_id")
    assert (siblings.after.sum() == 14).all()
    assert set(levels.loc[levels.before == 1, "xD"]) == {0.5}
    assert len(levels) == 84
    idx = abc.groupby("parent_id").before.sum().value_counts().to_dict()
    assert idx == {0: 60, 1: 24}
    assert {
        k: tuple(map(int, v)) for k, v in totals[["before", "after"]].iterrows() if k[1] > 1
    } == {(4, 3): (24, 336), (4, 2): (264, 504), (3, 2): (36, 108)}
    names = pd.read_parquet(META / "molecules.parquet")
    nt = len(pd.read_parquet(META / "temperatures.parquet"))

    def count(grids):
        return sum(nt * comb(len(names), n) * len(grids[n]) for n in range(2, 5))

    extra = count(pool) - count(base)
    scan = json.loads(input_table("scan.json").read_text())
    assert len(scan) == 20 and all(
        r["rows"] == len(pool[r["n"]]) * comb(len(names), r["n"]) for r in scan
    )
    findings = dict(
        mixture_base=count(base),
        added=extra,
        growth=extra / count(base),
        total=count(pool) + len(names) * nt,
        max_errors=np.max([r["errors"] for r in scan], axis=0).tolist(),
        quaternary_ternary_matches_before=idx,
        quaternary_all14_after=len(siblings),
        checked_metadata_links=len(edges),
    )
    (OUT / "counts.json").write_text(json.dumps(findings, indent=2))
    print(totals, levels.groupby("xD").before.agg(["size", "sum"]), findings, sep="\n")


if __name__ == "__main__":
    audit()
