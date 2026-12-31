"""One GPU worker. Finalized jobs are reused, unfinished fits restart at their seed."""

import argparse
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime

import torch
from filelock import FileLock

from benchmarks.common import CONFIG, RESULTS, ROOT, WORK, save_json
from benchmarks.learning import cross, holdout, transfer

LOGS = WORK / "logs"
LOGS.mkdir(exist_ok=True)
STATUS = RESULTS / "status.json"


def jobs():
    for arch in ("sets", "graph"):
        for seed in CONFIG["seeds"]:
            yield "B2", arch, "B", seed
    for src in ("equalB", "equalT", "equalBT"):
        for seed in CONFIG["seeds"]:
            yield "B2", "sets", src, seed
    # Evaluate small quaternary budgets and binary holdouts first.
    for seed in CONFIG["seeds"]:
        yield "B3", "scale", 10000, "scratch", seed
        yield "B4", "sets", "hold", 2, seed
        yield "B4", "sets", "fold0", 2, seed
    for src in ("T", "BT"):
        for seed in CONFIG["seeds"]:
            yield "B2", "sets", src, seed
        if src == "T":
            for seed in CONFIG["seeds"]:
                yield "B4", "sets", "aligned", 2, seed
    for args in transfer.jobs():
        if args[0] == "transfer" and args[1] in (1, 10):
            yield "B3", *args
    for arch, src in (("sets", "BTnatural"), ("graph", "T"), ("graph", "BT")):
        for seed in CONFIG["seeds"]:
            yield "B2", arch, src, seed
    for args in transfer.jobs():
        if not ((args[0] == "transfer" and args[1] in (1, 10)) or args[:2] == ("scale", 10000)):
            yield "B3", *args
    for kind in ("sets", "xgb", "graph"):
        for args in holdout.jobs(kind):
            if kind == "sets" and args[1] in ("hold", "fold0", "aligned") and args[2] == 2:
                continue
            yield "B4", *args


def finished(job):
    task, *args = job
    if task == "B2":
        return (cross.source_path(*args) / "locked.json").exists()
    return (RESULTS / task / "_".join(map(str, args)) / "metrics.csv").exists()


def status(state, plan, job=None):
    data = dict(
        time=datetime.now().isoformat(),
        pid=os.getpid(),
        state=state,
        completed=sum(map(finished, plan)),
        total=len(plan),
        job=job,
    )
    save_json(STATUS, data)
    print(data, flush=True)


def report():
    path = ROOT / "report.py"
    if path.exists():
        subprocess.run(
            [sys.executable, "-m", "benchmarks.report", "--refresh"],
            cwd=ROOT.parent,
            check=False,
        )


def run(pilot):
    assert sys.flags.optimize == 0 and (RESULTS / "audit.json").exists()
    plan = list(jobs())
    assert len(set(plan)) == len(plan)
    save_json(RESULTS / "plan.json", plan)
    status("starting", plan)
    dispatch = {"B2": cross.run, "B3": transfer.run, "B4": holdout.run}
    cross.smoke()
    for job in plan:
        if pilot and job[:3] == ("B2", "sets", "T"):
            status("pilot_complete", plan)
            return
        if finished(job):
            continue
        if (WORK / "PAUSE").exists() or shutil.disk_usage(WORK).free < 5 * 1024**3:
            status("paused", plan, job)
            return
        status("running", plan, job)
        start = time.monotonic()
        try:
            dispatch[job[0]](*job[1:])
            assert finished(job)
            torch.cuda.empty_cache()
            if job[-1] == 43 or "xgb" in job:
                report()
        except Exception:
            status("failed", plan, job)
            with (LOGS / "failures.log").open("a", encoding="utf-8") as log:
                print(datetime.now(), job, file=log)
                traceback.print_exc(file=log)
            raise
        print("Job seconds", time.monotonic() - start, flush=True)
    report()
    status("complete", plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("The neural benchmark requires a CUDA-capable device.")
    with FileLock(str(LOGS / "worker.lock"), timeout=0):
        with torch.cuda.stream(torch.cuda.Stream()):
            run(args.pilot)
