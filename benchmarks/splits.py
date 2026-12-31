"""Freeze protocol splits. A curve ID is system_index * grid_size + composition_id."""

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd

from benchmarks.common import (
    BUDGETS,
    CONFIG,
    SPLITS,
    grid,
    metadata,
    partition,
    save_json,
    systems,
)


def indices(n, positions, parent):
    """Dense indices for the subset at given positions in explicitly ordered parents."""
    ids = systems(n)[0]
    key = (parent[:, positions].astype("int64") * 64 ** np.arange(n)).sum(1)
    idx = ids.searchsorted(key)
    assert (ids[idx] == key).all()
    return idx


def templates():
    records, coverage = [], []
    ref = {
        (r.n_components, r.composition_id, tuple(r.positions)): r.subset_composition_id
        for r in metadata("projection_templates").itertuples()
    }
    for p, n, expected in [
        (3, 2, (36, 3, 20)),
        (4, 2, (264, 16, 14)),
        (4, 3, (24, 0, 73)),
    ]:
        parent = systems(p)[1]
        w, _, base = grid(p)
        sub, _, known = grid(n)
        lookup = {tuple(row): i for i, row in enumerate(sub)}
        calls = np.zeros((len(systems(n)[0]), len(sub)), np.int32)
        hits = []
        for pos in combinations(range(p), n):
            children = indices(n, pos, parent)
            freq = np.bincount(children, minlength=len(calls))
            keys = w[:, pos]
            keys = keys // np.gcd.reduce(keys, axis=1, keepdims=True)
            target = np.array([lookup[tuple(key)] for key in keys])
            for cid, k in enumerate(target):
                assert ref[p, cid, pos] == k
                records.append(
                    (
                        p,
                        cid,
                        base[cid],
                        list(pos),
                        n,
                        k,
                        known[k],
                        int((target[base] == k).sum()),
                    )
                )
            hits.append(known[target[base]])
            calls += freq[:, None] * np.bincount(target[base], minlength=len(sub))[None, :]
        name = f"{p}to{n}"
        np.save(SPLITS / (name + ".npy"), calls)
        hits = np.asarray(hits)
        values = (
            int(hits.sum()),
            int(hits.all(0).sum()),
            int((calls[:, ~known].sum(0) > 0).sum()),
        )
        assert values == expected
        assert calls.sum() == hits.size * len(parent)
        coverage.append(
            dict(
                direction=name,
                hits=values[0],
                total=hits.size,
                complete=values[1],
                parents=hits.shape[1],
                added=values[2],
                after=1.0,
                calls_added_5T=int(calls[:, ~known].sum() * 5),
            )
        )
    pd.DataFrame(
        records,
        columns=[
            "parent",
            "cid",
            "base",
            "positions",
            "child",
            "sub_cid",
            "hit",
            "frequency_at_position",
        ],
    ).to_parquet(SPLITS / "projection_templates.parquet")
    pd.DataFrame(coverage).to_csv(SPLITS / "coverage.csv", index=False)
    print(coverage)


def fixed():
    rng = np.random.default_rng(CONFIG["system_seed"])
    rows = []
    for n, (a, b) in enumerate(((980, 122), (15680, 1960), (184240, 23030)), 2):
        ids, mol = systems(n)
        parts = np.empty(len(ids), "U5")
        train, val, test = np.split(rng.permutation(len(ids)), [a, a + b])
        parts[train], parts[val], parts[test] = "train", "val", "test"
        assert len(np.unique(mol[train])) == 50
        seen = np.zeros(1225, bool)
        for pos in combinations(range(n), 2):
            seen[indices(2, pos, mol[train])] = True
        unseen = sum(~seen[indices(2, pos, mol)] for pos in combinations(range(n), 2))
        rows.append(
            pd.DataFrame(
                dict(
                    index=np.arange(len(ids)),
                    system_id=ids,
                    molecule_ids=list(mol),
                    n_components=n,
                    split=parts,
                    unseen_pairs=unseen,
                )
            )
        )
    pd.concat(rows, ignore_index=True).to_parquet(SPLITS / "system_split.parquet", index=False)


def molecule_split(n, roles):
    mol = roles[systems(n)[1]]
    v, u = (mol == 1).sum(1), (mol == 2).sum(1)
    return (
        np.flatnonzero((v == 0) & (u == 0)),
        np.flatnonzero((v > 0) & (u == 0)),
        np.flatnonzero((u > 0) & (v == 0)),
        u,
    )


def folds():
    groups = np.random.default_rng(CONFIG["fold_seed"]).permutation(np.arange(1, 51)).reshape(10, 5)
    rows = []
    for fold in range(10):
        roles = np.zeros(51, int)
        roles[groups[fold]], roles[groups[(fold + 1) % 10]] = 2, 1
        for i in range(1, 51):
            rows.append((fold, i, ["train", "val", "test"][roles[i]]))
        for n in (2, 3, 4):
            a, b, c, u = molecule_split(n, roles)
            assert len(a) == comb(40, n) and len(b) == len(c) == comb(45, n) - comb(40, n)
            assert [(u[c] == k).sum() for k in range(1, n + 1)] == [
                comb(5, k) * comb(40, n - k) for k in range(1, n + 1)
            ]
            round_robin(f"fold{fold}_{n}", n, a, 200000, 2040 + fold)
        np.save(BUDGETS / f"roles{fold}.npy", roles)
    pd.DataFrame(rows, columns=["fold", "molecule_id", "role"]).to_csv(
        SPLITS / "molecule_folds.csv", index=False
    )


def round_robin(name, n, pool, size, seed):
    rng = np.random.default_rng(seed)
    s = rng.permutation(pool)
    m = len(grid(n)[0])
    choices = rng.permuted(np.broadcast_to(np.arange(m, dtype=np.int16), (len(s), m)), axis=1)
    k = min(size, len(s) * m)
    r = np.arange(k)
    curves = s[r % len(s)] * m + choices[r % len(s), r // len(s)]
    assert len(np.unique(curves)) == k
    np.save(BUDGETS / f"{name}.npy", curves.astype("int32"))
    return curves


def budgets():
    for n in (2, 3, 4):
        curves = round_robin(f"hold_{n}", n, partition(n, "train"), 200000, 2031)
        if n == 2:
            np.save(BUDGETS / "aligned_2.npy", curves[:30420].astype("int32"))
    for name, n, count in (("T", 3, 47775), ("BT", 2, 23888), ("BT", 3, 23887)):
        round_robin(f"equal{name}_{n}", n, np.arange(len(systems(n)[0])), count, 2032)
    train = partition(4, "train")
    val = np.random.default_rng(CONFIG["validation_seed"])
    s = val.choice(partition(4, "val"), 200, replace=False)
    c = np.array([val.choice(84, 10, replace=False) for _ in s])
    np.save(BUDGETS / "validation.npy", (s[:, None] * 84 + c).astype("int32").ravel())
    order = np.random.default_rng(CONFIG["systems_seed"]).permutation(train)
    np.save(BUDGETS / "systems.npy", order.astype("int32"))
    perm = np.random.default_rng(CONFIG["curves_seed"]).permutation(len(train) * 84)
    scale = (train[perm // 84] * 84 + perm % 84).astype("int32")
    assert np.array_equal(
        np.bincount(scale // 84, minlength=230300)[train], np.full(len(train), 84)
    )
    np.save(BUDGETS / "scale.npy", scale)
    save_json(
        BUDGETS / "prefixes.json",
        dict(
            systems={str(p): round(len(order) * p / 100) for p in sorted(CONFIG["percent"])},
            curves={str(k): k // 5 for k in CONFIG["scale"] + [77380800]},
        ),
    )
    for seed in CONFIG["sampling_seeds"]:
        rng = np.random.default_rng(seed)
        s = rng.permutation(train)[:120000]
        c = rng.permuted(np.broadcast_to(np.arange(84, dtype=np.int16), (len(s), 84)), axis=1)
        np.save(BUDGETS / f"density{seed}.npy", (s[:, None] * 84 + c).astype("int32"))


def descriptors():
    from rdkit import Chem, rdBase
    from rdkit.Chem import Descriptors

    names = (
        "MolWt HeavyAtomCount NumRotatableBonds RingCount TPSA NumHDonors NumHAcceptors "
        "MolLogP MolMR FractionCSP3 NumAromaticRings NHOHCount"
    ).split()
    table = metadata("molecules").sort_values("molecule_id")
    assert np.array_equal(table.molecule_id, np.arange(1, 51))
    x = np.zeros((51, len(names)))
    for row in table.itertuples():
        mol = Chem.MolFromSmiles(row.canonical_smiles)
        x[row.molecule_id] = [getattr(Descriptors, k)(mol) for k in names]
    assert np.isfinite(x).all()
    np.save(SPLITS / "descriptors.npy", x)
    pd.DataFrame(x[1:], columns=names, index=range(1, 51)).to_csv(
        SPLITS / "descriptors.csv", index_label="molecule_id"
    )
    print("RDKit", rdBase.rdkitVersion)


if __name__ == "__main__":
    fixed()
    templates()
    descriptors()
    budgets()
    folds()
    print("Splits frozen.")
