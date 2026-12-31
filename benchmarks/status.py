"""Read-only view of the queue. Recount markers even between jobs."""

import json
from collections import Counter
from datetime import datetime

from benchmarks.common import WORK as ROOT

OUT = ROOT / "results"


def progress():
    state = json.loads((OUT / "status.json").read_text())
    jobs = json.loads((OUT / "plan.json").read_text())
    complete = Counter()
    totals = Counter()
    for task, *args in jobs:
        totals[task] += 1
        key = "_".join(map(str, args))
        marker = (
            OUT / "models" / task / key / "locked.json"
            if task == "B2"
            else OUT / task / key / "metrics.csv"
        )
        complete[task] += int(marker.exists())
    print("Completed", sum(complete.values()), "of", len(jobs))
    for name, n in totals.items():
        print(name, complete[name], "/", n)
    print(
        "Last queue record",
        state["time"],
        state["state"],
        state["job"],
        "PID",
        state["pid"],
    )
    if state["job"]:
        task, *args = state["job"]
        root = OUT / "models" / task / "_".join(map(str, args))
        for file in (root / "selection" / "history.json", root / "history.json"):
            if file.exists():
                history = json.loads(file.read_text())
                print(
                    file.relative_to(OUT),
                    datetime.fromtimestamp(file.stat().st_mtime).isoformat(),
                    history[-1] if isinstance(history, list) else "XGBoost finished",
                )
    if (ROOT / "PAUSE").exists():
        print("Pause requested after current job")


if __name__ == "__main__":
    progress()
