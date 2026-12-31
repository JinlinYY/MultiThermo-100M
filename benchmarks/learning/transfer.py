"""B3: nested full systems, nested curves and matched allocation strategies."""

import numpy as np

from benchmarks.common import CONFIG, RESULTS, partition, save_json
from benchmarks.learning.cross import source_path
from benchmarks.learning.samples import complete, saved
from benchmarks.learning.train import predict, train


def jobs():
    for p in CONFIG["percent"]:
        for seed in CONFIG["seeds"]:
            for init in ("scratch", "B", "T", "BT"):
                yield "transfer", p, init, seed
    for budget in CONFIG["scale"]:
        for seed in CONFIG["seeds"]:
            yield "scale", budget, "scratch", seed
    for budget in (100000, 1000000, 10000000):
        for seed in CONFIG["seeds"]:
            yield "fixed", budget, "scratch", seed
    for budget in (420000, 4200000):
        for seed in CONFIG["seeds"]:
            for density in (7, 21, 84):
                yield "density", budget, density, seed


def choices(task, budget, init, seed):
    if task == "transfer":
        order = saved("systems")
        return complete(4, order[: round(len(order) * budget / 100)])
    if task in ("scale", "fixed"):
        return saved("scale")[: budget // 5]
    assert task == "density"
    sampling = CONFIG["sampling_seeds"][CONFIG["seeds"].index(seed)]
    return saved(f"density{sampling}")[: budget // (5 * init), :init].ravel()


def run(task, budget, init, seed):
    key = f"{task}_{budget}_{init}_{seed}"
    root = RESULTS / f"models/B3/{key}"
    curves = choices(task, budget, init, seed)
    kwargs = {}
    if task == "transfer" and init != "scratch":
        kwargs["init"] = source_path("sets", init, seed)
        assert (kwargs["init"] / "locked.json").exists()
    if task == "fixed":
        kwargs.update(steps=CONFIG["fixed_steps"], fixed=True)
    if task == "density":
        kwargs.update(epochs=CONFIG["matched_epochs"], fixed=True)
    counts = np.bincount(curves // 84, minlength=230300)
    assert not counts[partition(4, "test")].any() and not counts[partition(4, "val")].any()
    assert task == "transfer" or len(curves) * 5 == budget
    root.mkdir(exist_ok=True, parents=True)
    save_json(
        root / "allocation.json",
        dict(
            systems=int((counts > 0).sum()),
            count_histogram=np.bincount(counts, minlength=85).tolist(),
        ),
    )
    train(root, "sets", seed, {4: curves}, {4: saved("validation")}, **kwargs)
    predict(root, "sets", 4, partition(4, "test"), f"B3/{key}")
