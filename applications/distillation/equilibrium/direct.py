"""Direct COSMO-RS evaluations at calculated tray conditions."""

import os

os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import hashlib
from importlib.metadata import version

import numpy as np
import pandas as pd
from opencosmorspy.cosmors import COSMORS

from applications.distillation.paths import out, reference
from applications.distillation.paths import root as base

mol = pd.read_csv(base / "data/metadata/molecules.csv").set_index("molecule_id")
assert version("opencosmorspy") == "1.0.0"


def direct(ids, xs, ts):
    model = COSMORS("default_orca")
    perm = np.argsort(ids)
    for i in perm:
        r = mol.loc[ids[i]]
        p = base / r.cosmo_file_path
        assert hashlib.sha256(p.read_bytes()).hexdigest() == r.cosmo_sha256
        model.add_molecule([str(p)])
    for x, t in zip(xs, ts):
        xx = np.maximum(x[perm], 1.0e-18)
        xx = xx / xx.sum()
        model.add_job(xx, float(t), refst="pure_component")
    return model.calculate()["tot"]["lng"][:, np.argsort(perm)]


if __name__ == "__main__":
    d = pd.read_csv((out if (out / "trays.csv").exists() else reference) / "trays.csv")
    rows = []
    for rec, g in d.groupby("recipe"):
        ids = list(map(int, g.ids.iloc[0].split("-")))
        x = g[["x" + str(i) for i in ids]].values
        fitted = g[["lg" + str(i) for i in ids]].values
        t = g.T_K.values
        calc = []
        for i in range(0, len(x), 10):
            xx = x[i : i + 10]
            tt = t[i : i + 10]
            calc.append(
                direct(
                    ids,
                    np.repeat(xx, 3, axis=0),
                    np.column_stack([tt, tt + 0.1, tt - 0.1]).flatten(),
                ).reshape(len(xx), 3, -1)
            )
        lg = np.vstack(calc)
        h = -0.008314462618 * t**2 * (x * (lg[:, 1] - lg[:, 2])).sum(1) / 0.2
        er = abs(lg[:, 0] - fitted)
        df = g[["recipe", "tower", "tray", "T_K"]].copy()
        df["min_x"] = x.min(1)
        df["mean_abs_lng"] = er.mean(1)
        df["max_abs_lng"] = er.max(1)
        df["bubble_error_pct"] = 100 * abs(
            (g[["y" + str(i) for i in ids]].values * np.exp(lg[:, 0] - fitted)).sum(1) - 1.0
        )
        df["abs_hE_diff_Jmol"] = abs(g.hE_kJmol - h) * 1000
        rows.append(df)
        print(
            rec,
            len(g),
            "lng",
            er.mean(),
            er.max(),
            "hE",
            df.abs_hE_diff_Jmol.mean(),
            "P",
            df.bubble_error_pct.max(),
            flush=True,
        )
    pd.concat(rows).to_csv(out / "direct_check.csv", index=False)
