"""Evaluate experimental ternary tie lines after conversion to mole fractions."""

import json

import numpy as np
import pandas as pd

from analysis.paths import META, OUT, ROOT
from multithermo.cosmo import calculate
from multithermo.grid import TEMPS

out = OUT / "experiments"


m = pd.read_parquet(META / "molecules.parquet")
mw = dict(zip(m.molecule_id, m.molecular_weight))
data = []
for line in open(out / "tie.jsonl"):
    doi, idx, r = json.loads(line)

    def mol(a):
        return idx[str(a["RegNum"]["nOrgNum"])]

    ids = tuple(sorted(mol(c) for c in r["Component"]))
    if len(ids) != 3 or len(r["Property"]) != 3 or len(r["PhaseID"]) != 2:
        continue
    for j, rec in enumerate(r["NumValues"]):
        coords = {"Liquid mixture 1": {}, "Liquid mixture 2": {}}
        units = set()
        cond = {}

        def add(a, typ, phase, v):
            if typ in ["Temperature, K", "Pressure, kPa"]:
                cond[typ] = v
            elif typ in ["Mole fraction", "Mass fraction"] and phase in coords:
                coords[phase][mol(a)] = v
                units.add(typ)
            else:
                units.add("unsupported")

        for c in r.get("Constraint", []):
            a = c["ConstraintID"]
            add(
                a,
                next(iter(a["ConstraintType"].values())),
                c.get("ConstraintPhaseID", {}).get("eConstraintPhase"),
                c["nConstraintValue"],
            )
        for v in rec.get("VariableValue", []):
            b = next(b for b in r["Variable"] if b["nVarNumber"] == v["nVarNumber"])
            a = b["VariableID"]
            add(
                a,
                next(iter(a["VariableType"].values())),
                b.get("VarPhaseID", {}).get("eVarPhase"),
                v["nVarValue"],
            )
        for v in rec["PropertyValue"]:
            b = next(b for b in r["Property"] if b["nPropNumber"] == v["nPropNumber"])
            a = b["Property-MethodID"]
            add(
                a,
                a["PropertyGroup"].get("CompositionAtPhaseEquilibrium", {}).get("ePropName"),
                b.get("PropPhaseID", {}).get("ePropPhase"),
                v["nPropValue"],
            )
        t = cond.get("Temperature, K", 0)
        if not 278.15 <= t <= 358.15 or len(units) != 1 or "unsupported" in units:
            continue
        if any(len(x) != 2 for x in coords.values()):
            continue
        xs = []
        for x in coords.values():
            y = np.array([x.get(i, 1 - sum(x.values())) for i in ids], dtype=float)
            if "Mass fraction" in units:
                y /= np.array([mw[i] for i in ids])
            xs.append(y / y.sum())
        if np.min(xs) < 1e-7 or np.max(abs(xs[0] - xs[1])) < 1e-6:
            continue
        data.append(
            [
                doi,
                r["nPureOrMixtureDataNumber"],
                j + 1,
                ids,
                t,
                cond.get("Pressure, kPa"),
                next(iter(units)),
                *xs,
            ]
        )
d = pd.DataFrame(data, columns="doi block row ids T P unit alpha beta".split())
for (ids, t), g in d.groupby(["ids", "T"]):
    x = np.stack(g[["alpha", "beta"]].values.flatten())
    w = [tuple(map(int, np.round(y * 1e12))) for y in x]
    _, rr, _, _, err = calculate(
        (ids, [str(ROOT / f"data/cosmo/mol{i:02d}.orcacosmo") for i in ids], w, t)
    )
    if err:
        raise ValueError(err)
    lng = np.array([a["ln_gamma"] for a in rr])
    for key, y in [("model", np.log(x) + lng), ("ideal", np.log(x))]:
        dif = abs(y[::2] - y[1::2])
        d.loc[g.index, key] = dif.mean(1)
        d.loc[g.index, key + "_max"] = dif.max(1)
for key in ["alpha", "beta"]:
    d[key] = d[key].map(lambda v: tuple(v.tolist()))
d.to_csv(out / "ties.csv", index=False)
print(d.shape, d.doi.nunique(), d.ids.nunique(), d["T"].nunique(), d["T"].isin(TEMPS).sum())
print(d[["model", "ideal"]].describe())
