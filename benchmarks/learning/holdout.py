"""B4 generalization to new mixtures and to held-out compounds."""

import numpy as np

from benchmarks.common import CONFIG, RESULTS, partition, systems
from benchmarks.learning.samples import complete, saved
from benchmarks.learning.train import predict, train
from benchmarks.splits import molecule_split


def jobs(kind):
    for fold in ("hold", "aligned", *[f"fold{k}" for k in range(10)]):
        for n in (2,) if fold == "aligned" else (2, 3, 4):
            for seed in CONFIG["seeds"] if kind != "xgb" else [17]:
                yield kind, fold, n, seed


def protocol(fold, n):
    ids = saved(f"{fold}_{n}")
    if fold.startswith("fold"):
        roles = saved("roles" + fold[4:])
        a, b, c, _ = molecule_split(n, roles)
        assert len(np.unique(systems(n)[1][a])) == 40
    else:
        roles = None
        a, b, c = [partition(n, key) for key in ("train", "val", "test")]
    from benchmarks.common import grid

    used = np.unique(ids // len(grid(n)[0]))
    assert np.isin(used, a).all() and len(ids) <= 200000
    assert len(used) == len(a) or fold == "aligned"
    if roles is not None:
        assert (roles[systems(n)[1][used]] == 0).all()
    return ids, b, c, roles


def run(kind, fold, n, seed):
    key = f"{kind}_{fold}_{n}_{seed}"
    root = RESULTS / f"models/B4/{key}"
    ids, b, c, roles = protocol(fold, n)
    if kind == "xgb":
        from benchmarks.learning.trees import tree_run

        tree_run(root, n, ids, b, c, roles, f"B4/{key}", seed)
    else:
        train(root, kind, seed, {n: ids}, {n: complete(n, b)})
        predict(root, kind, n, c, f"B4/{key}", roles)
