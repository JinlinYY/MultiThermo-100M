"""Secondary tables: temperature strata, molecular folds and recorded fit provenance."""

import hashlib
import importlib.metadata as pkg
import json
import platform
import sys
from pathlib import Path

import pandas as pd

from benchmarks.common import RESULTS, ROOT, SPLITS, TEMP, save_json


def manifest():
    files = list(ROOT.rglob("*.py")) + [ROOT / "protocol.json"] + list(SPLITS.rglob("*.*"))
    versions = {
        name: pkg.version(name)
        for name in (
            "numpy",
            "pandas",
            "pyarrow",
            "scipy",
            "matplotlib",
            "rdkit",
            "torch",
            "xgboost",
        )
    }
    save_json(
        RESULTS / "environment.json",
        dict(
            python=sys.version,
            platform=platform.platform(),
            packages=versions,
            sha256={
                (
                    f.relative_to(ROOT)
                    if ROOT in f.parents
                    else Path("splits") / f.relative_to(SPLITS)
                ).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in files
            },
        ),
    )


def numeric():
    rows = []
    for path in sorted((RESULTS / "B1").glob("recover*")):
        by_t = (
            pd.read_parquet(path / "system.parquet").groupby("temperature_id")[["ell", "f"]].mean()
        )
        by_t["temperature"] = TEMP[by_t.index]
        rows.append(by_t.assign(method=path.name))
    pd.concat(rows).to_csv(RESULTS / "B1/by_temperature.csv")
    calls = [
        pd.read_csv(p).assign(method=p.parent.name)
        for p in sorted((RESULTS / "B1").glob("*/calls.csv"))
    ]
    pd.concat(calls).to_csv(RESULTS / "B1/call_weighted.csv", index=False)
    fits = []
    for file in sorted((RESULTS / "fits").glob("*.parquet")):
        df = pd.read_parquet(file)
        row = dict(
            model=file.stem,
            pairs=len(df),
            mae=df.mae.mean(),
            p95=df.mae.quantile(0.95),
            maximum=df.mae.max(),
            failures=int(df.mae.isna().sum()),
        )
        if file.stem == "nrtl":
            row.update(
                bound=df.bound.mean(),
                starts_not_converged=int((df.filter(regex="^status") <= 0).sum().sum()),
            )
        else:
            row.update(
                condition=df.condition.max(),
                rank=df["rank"].min(),
                hidden_mae=df.hidden_mae.mean(),
            )
        fits.append(row)
    pd.DataFrame(fits).to_csv(RESULTS / "fits/summary.csv", index=False)
    audit = json.loads((RESULTS / "audit.json").read_text())
    pd.DataFrame(audit["rows"]).to_csv(RESULTS / "audit.csv", index=False)


def folds(tab):
    parts = []
    for kind in ("sets", "graph", "xgb"):
        for n in (2, 3, 4):
            keys = [f"B4/{kind}_fold{i}_{n}" for i in range(10)]
            if not all(key in tab.index for key in keys):
                continue
            part = tab.loc[keys, ["ell", "f", "ell_sd", "f_sd"]].copy()
            part["fold"] = range(10)
            part["model"], part["order"] = kind, n
            parts.append(part)
    if not parts:
        return []
    frame = pd.concat(parts)
    frame.to_csv(RESULTS / "B4/folds.csv")
    records = []
    for (model, n), group in frame.groupby(["model", "order"]):
        row = dict(
            model=model,
            n=n,
            folds=len(group),
            mean=group.ell.mean(),
            sd=group.ell.std(),
            minimum=group.ell.min(),
            maximum=group.ell.max(),
            mean_f=group.f.mean(),
        )
        other = f"B4/{model}_{'aligned' if n == 2 else 'hold'}_{n}"
        if other in tab.index:
            row.update(matched_holdout=tab.loc[other, "ell"])
        records.append(row)
    pd.DataFrame(records).to_csv(RESULTS / "B4/distribution.csv", index=False)
    return records
