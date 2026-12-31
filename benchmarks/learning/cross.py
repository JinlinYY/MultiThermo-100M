"""B2 source-only selection, fresh retraining, locked predictions, matched controls."""

import argparse

import torch

from benchmarks.common import CONFIG, RESULTS, partition, save_json
from benchmarks.learning.models import check_networks
from benchmarks.learning.samples import complete, saved
from benchmarks.learning.train import predict, train


def source_path(kind, source, seed):
    return RESULTS / f"models/B2/{kind}_{source}_{seed}"


def source_ids(source, split=None):
    return {
        n: complete(n, partition(n, split) if split else None)
        for n, key in [(2, "B"), (3, "T")]
        if key in source
    }


def run(kind, source, seed):
    name = f"{kind}_{source}_{seed}"
    root = source_path(kind, source, seed)
    if (root / "locked.json").exists():
        return
    if "T" in source:
        for arch in ("sets", "graph"):
            for sd in CONFIG["seeds"]:
                assert (source_path(arch, "B", sd) / "locked.json").exists(), "Lock B to T first"
    if source.startswith("equal"):
        pool = (
            source_ids("B")
            if source == "equalB"
            else {n: saved(f"{source}_{n}") for n in (2, 3) if "-PBTQ"[n] in source}
        )
        assert sum(map(len, pool.values())) == 47775
        train(root, kind, seed, pool, epochs=CONFIG["matched_epochs"])
    else:
        balanced = source == "BT"
        selection = train(
            root / "selection",
            kind,
            seed,
            source_ids(source, "train"),
            val=source_ids(source, "val"),
            balanced=balanced,
        )
        train(
            root,
            kind,
            seed,
            source_ids(source),
            epochs=selection["chosen"],
            balanced=balanced,
        )
    targets = (3, 4) if source == "B" else (4,)
    for n in targets:
        predict(root, kind, n, partition(n, "test"), f"B2/{name}_{n}", keep=True)
    save_json(root / "locked.json", dict(name=name, targets=targets))


def smoke():
    check_networks()
    for kind in ("sets", "graph"):
        for n in (2, 3, 4):
            a = partition(n, "train")
            curves = {n: complete(n, a[:80])}
            if n == 3:
                curves = {2: complete(2, partition(2, "train")[:20]), 3: curves[3]}
            root = RESULTS / f"smoke/{kind}{n}"
            val = {n: complete(n, a[80:90])}
            train(root, kind, 17, curves, val, epochs=2, balanced=n == 3)
            predict(root, kind, n, a[90:94], f"smoke/{kind}{n}/check")


def binary():
    for arch in ("sets", "graph"):
        for seed in CONFIG["seeds"]:
            run(arch, "B", seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["smoke", "binary", "main"])
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        smoke()
        if args.stage != "smoke":
            binary()
        if args.stage == "main":
            for src in ("T", "BT"):
                for sd in CONFIG["seeds"]:
                    run("sets", src, sd)
