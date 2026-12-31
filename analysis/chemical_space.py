"""Molecular similarity, binary composition profiles and water activity at 298.15 K."""

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from .paths import META, REFERENCE
from .paths import OUT as out


def read(k):
    return pd.read_parquet(META / (k + ".parquet"))


m = read("molecules")
fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
v = [fp.GetFingerprint(Chem.MolFromSmiles(s)) for s in m.canonical_smiles]
S = np.array([DataStructs.BulkTanimotoSimilarity(i, v) for i in v])
p = leaves_list(linkage(squareform(1 - S), "average", optimal_ordering=True))
pair = S[np.triu_indices(50, 1)]
print(m.molecular_weight.describe(), np.percentile(pair, [25, 50, 75, 100]))
m["cluster_position"] = np.argsort(p) + 1
m["nearest_similarity"] = np.sort(S)[:, -2]
m[
    [
        "molecule_id",
        "name",
        "functional_group",
        "molecular_weight",
        "cluster_position",
        "nearest_similarity",
    ]
].to_csv(out / "molecules.csv", index=False)
np.savetxt(out / "similarity.csv", S, delimiter=",", fmt="%.7g")
sim = np.loadtxt(out / "similarity.csv", delimiter=",")
pairs = sorted(
    [(sim[i, j], m.name.iloc[j], m.name.iloc[i]) for i in range(50) for j in range(i)], reverse=True
)
pd.DataFrame(pairs, columns=["tanimoto", "compound1", "compound2"]).to_csv(
    out / "pair_similarity.csv", index=False
)
W = read("compositions")


def grid(n):
    a = W[W.n_components == n].sort_values("composition_id")
    z = np.stack(a.weights)
    return z / z.sum(1)[:, None], a.is_base.values


x, b = grid(2)
B = pd.DataFrame(np.load(out / "298.15_2.npy"), columns=["g", "mix", "ln1", "sid", "cid"])
B["x"] = x[B.cid.astype(int), 0]
B["class1"] = m.functional_group.values[B.sid.astype(int) % 64 - 1]
B["class2"] = m.functional_group.values[B.sid.astype(int) // 64 - 1]
C = pd.concat([B.assign(group=B[k]) for k in ["class1", "class2"]]).drop_duplicates(
    ["group", "sid", "cid"]
)
C.groupby("group").g.describe().to_csv(out / "binary_classes.csv")
B.groupby("x").g.describe().to_csv(out / "binary_composition.csv")

observed = pd.read_csv(
    REFERENCE / "experiments/water_activity.csv", usecols=["alcohol", "xwater", "observed"]
)
groups = []
for name, sid in [("Methanol", 129), ("Ethanol", 193)]:
    y = B[B.sid == sid].sort_values("x")
    frame = observed[observed.alcohol == name].copy()
    frame["predicted"] = np.interp(frame.xwater, y.x, y.x * np.exp(y.ln1))
    groups.append(frame)
pd.concat(groups).to_csv(out / "experiments/water_activity.csv", index=False)
