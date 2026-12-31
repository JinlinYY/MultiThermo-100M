"""Compare activity coefficients at the measured compositions and temperatures."""

import json

import numpy as np
import pandas as pd

from analysis.paths import OUT, ROOT
from multithermo.cosmo import calculate
from multithermo.grid import TEMPS

out = OUT / "experiments"


rows = []
for line in open(out / "matches.jsonl"):
    doi, idx, r = json.loads(line)
    if "Mass fraction" in str(r):
        continue

    def mol(a):
        return idx[str(a["RegNum"]["nOrgNum"])]

    ids = [mol(c) for c in r["Component"]]
    solute = mol(r["Property"][0]["Property-MethodID"])
    ids = [solute] + sorted(set(ids) - {solute})
    for rec in r["NumValues"]:
        x = {}
        T = None
        P = None

        def put(a, key, val):
            global T, P
            typ = next(iter(a[key + "Type"].values()))
            if typ == "Temperature, K":
                T = val
            elif typ == "Pressure, kPa":
                P = val
            elif typ in ["Mole fraction", "Solvent: Mole fraction"]:
                x[mol(a)] = val
            else:
                raise ValueError(typ)

        for c in r.get("Constraint", []):
            put(c["ConstraintID"], "Constraint", c["nConstraintValue"])
        for v in rec.get("VariableValue", []):
            a = next(b for b in r["Variable"] if b["nVarNumber"] == v["nVarNumber"])
            put(a["VariableID"], "Variable", v["nVarValue"])
        missing = set(ids) - set(x)
        if len(missing) != 1 or not T or not 278.15 <= T <= 358.15:
            continue
        x[missing.pop()] = 1 - sum(x.values())
        if min(x.values()) < 0 or any(x[i] == 0 for i in ids[1:]):
            continue
        val = rec["PropertyValue"][0]["nPropValue"]
        if val <= 0:
            continue
        weights = tuple(round(x[i] * 1e12) for i in ids)
        rows.append(
            (doi, r.get("nPureOrMixtureDataNumber"), len(ids), tuple(ids), weights, T, P, val)
        )
df = pd.DataFrame(rows, columns="doi block n ids weights T P gamma".split())
df["calc"] = np.nan
for (ids, t), g in df.groupby(["ids", "T"]):
    _, rr, _, _, err = calculate(
        (ids, [str(ROOT / f"data/cosmo/mol{i:02d}.orcacosmo") for i in ids], list(g.weights), t)
    )
    if err:
        raise ValueError(err)
    df.loc[g.index, "calc"] = [a["ln_gamma"][0] for a in rr]
df["exp"] = np.log(df.gamma)
df["error"] = df.calc - df.exp
df["limit"] = df.weights.map(lambda a: a[0] == 0)
df["x"] = df.weights.map(lambda a: tuple(w / 1e12 for w in a))
df["grid_T"] = df["T"].isin(TEMPS)
df.drop(columns="weights").to_csv(out / "thermoml.csv", index=False)
for k, a in df.groupby(["n", "limit"]):
    print(
        k,
        len(a),
        a.doi.nunique(),
        a.ids.nunique(),
        a["T"].nunique(),
        abs(a.error).mean(),
        np.sqrt((a.error**2).mean()),
        a.error.mean(),
    )
print(df.groupby("doi").size())
