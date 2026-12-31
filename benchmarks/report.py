"""Regenerate comparisons without loading test predictions or changing any model."""

import argparse
import json

import pandas as pd

from benchmarks.common import CONFIG, RESULTS
from benchmarks.evaluation.paired import learned
from benchmarks.evaluation.plots import efficiency, generalization, projection
from benchmarks.evaluation.supplement import folds, manifest, numeric


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def key(run):
    task, name = run.split("/")
    fields = name.split("_")
    if task == "B2" and fields[0] in ("graph", "sets"):
        seed = fields.pop(-2)
    elif task in ("B3", "B4"):
        seed = fields.pop()
    else:
        return run, 0
    return task + "/" + "_".join(fields), int(seed)


def tables():
    rows, groups, training = [], [], []
    for path in sorted(RESULTS.glob("B[1-5]/*/metrics.csv")):
        row = pd.read_csv(path).iloc[0].to_dict()
        run = row["run"]
        row["comparison"], row["seed"] = key(run)
        rows.append(row)
        groups.append(pd.read_csv(path.parent / "groups.csv").assign(run=run))
    for path in sorted((RESULTS / "models").rglob("done.json")):
        info = load(path)
        info["run"] = path.parent.relative_to(RESULTS / "models").as_posix()
        training.append(info)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "runs.csv", index=False)
    df[
        [
            "run",
            "planned",
            "valid",
            "coverage",
            "ell_p95",
            "ell_p99",
            "ell_max",
            "f_p95",
            "f_p99",
            "f_max",
        ]
    ].to_parquet(RESULTS / "quantiles.parquet", index=False)
    pd.concat(groups).to_csv(RESULTS / "strata.csv", index=False)
    costs = pd.DataFrame(training).set_index("run") if training else pd.DataFrame()
    costs.to_csv(RESULTS / "training.csv")
    summary = []
    for name, part in df.groupby("comparison"):
        repeats = len(part)
        expected = [17] if "xgb" in name else (CONFIG["seeds"] if part.seed.max() else [0])
        if sorted(part.seed) != expected:
            continue
        rec = dict(
            comparison=name,
            repeats=repeats,
            n=part.n.iloc[0],
            coverage=part.coverage.min(),
            states=part.planned.iloc[0],
            systems=part.systems.iloc[0],
        )
        for col in (
            "ell",
            "f",
            "ell_p95",
            "f_p95",
            "ell_rmse",
            "f_rmse",
            "ell_r2",
            "f_r2",
        ):
            rec[col] = part[col].mean()
            rec[col + "_sd"] = part[col].std()
        if name.startswith("B3/"):
            rec["validation"] = costs.loc[part.run, "val"].mean()
        summary.append(rec)
    tab = pd.DataFrame(summary).set_index("comparison")
    tab.to_csv(RESULTS / "summary.csv")
    return tab


def savings(tab):
    """Do not evaluate thresholds until every planned positive budget is available."""
    pcts = sorted(CONFIG["percent"])
    sources = ("scratch", "B", "T", "BT")
    if not all(f"B3/transfer_{p}_{src}" in tab.index for p in pcts for src in sources):
        return
    rows = []
    for ref in (10, 50):
        threshold = tab.loc[f"B3/transfer_{ref}_scratch"]
        for source in sources:
            reached = [
                p
                for p in pcts
                if tab.loc[f"B3/transfer_{p}_{source}", "validation"] <= threshold.validation
            ]
            rec = dict(
                reference=ref,
                initialization=source,
                threshold=threshold.validation,
                reference_test=threshold.ell,
                status="not reached within budget",
            )
            if reached:
                p = reached[0]
                measured = tab.loc[f"B3/transfer_{p}_{source}", "ell"]
                rec.update(
                    percent=p,
                    systems=round(184240 * p / 100),
                    test=measured,
                    status="not replicated on test",
                )
                if measured <= threshold.ell:
                    rec.update(
                        status="replicated",
                        saving=1 - round(184240 * p / 100) / round(184240 * ref / 100),
                    )
            rows.append(rec)
    pd.DataFrame(rows).to_csv(RESULTS / "label_savings.csv", index=False)


def markdown(tab):
    folds(tab)
    lines = [
        "# Prediction errors by task",
        "",
        "The table includes comparisons with all prescribed seeds. MAE is averaged over states.",
        "For ln gamma, each state contributes the mean absolute error across its components.",
        "",
        "| Comparison | Repeats | States | MAE in ln gamma | MAE in gE/RT | Coverage |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in tab.iterrows():
        lines.append(
            f"| {name} | {int(row.repeats)} | {int(row.states):,} | {row.ell:.6g} | {row.f:.6g} | {row.coverage:.2%} |"
        )
    (RESULTS / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate():
    manifest()
    numeric()
    tab = tables()
    learned()
    savings(tab)
    projection(tab)
    generalization(tab)
    efficiency(tab)
    markdown(tab)
    print("Reported", len(tab), "completed comparisons.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="Read finished score files only")
    ap.parse_args()
    generate()
