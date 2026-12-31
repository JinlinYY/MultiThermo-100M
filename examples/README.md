# Reading and matching mixture states

The [example tables](data/thermodynamics) contain all grid compositions of water (1), methanol (2), ethanol (3) and acetone (4), including pure-component references. Each temperature has 4 pure, 234 binary, 436 ternary and 84 quaternary states. The molecule, composition and temperature identifiers are identical to those in the full data.

Run the examples from the top-level directory after installing [PyArrow](../requirements.txt).

## Water–ethanol at 298.15 K

```python
from multithermo import query

batches = query(
    "examples/data",
    temperature_id=0,
    molecules=(1, 3),
    columns=["composition_id", "mole_fractions", "ln_gamma", "gE_RT", "is_base"],
)
rows = [row for batch in batches for row in batch.to_pylist()]
rows.sort(key=lambda row: row["mole_fractions"][0])
print(len(rows), sum(row["is_base"] for row in rows))
```

The result is `39 19`. The other 20 compositions arise from projection. Component 1 in each vector is water and component 2 is ethanol, even when you request `molecules=(3, 1)`. For a plot against composition, sort on the desired mole fraction. Composition IDs follow integer ratios.

Use `is_base=True` to study the original grid and `is_base=False` to select only the additional compositions. Omit `temperature_id` to keep all five temperatures. The query yields Arrow record batches so that large selections can be processed incrementally.

## Which states share the same mole ratios?

```python
from multithermo import composition_id, molecule_ids, projection, system_id

key = system_id((1, 2, 3, 4)), composition_id((2, 4, 2, 2)), 0
matches = projection(*key, include_parent=False)
for positions, (sid, cid, tid), fraction in matches:
    if positions == (0, 2, 3):
        print(molecule_ids(sid), cid, tid, fraction)
```

Here positions start at zero. The selected molecules are water, ethanol and acetone, and their combined mole fraction in the original mixture is exactly $3/5$. Dividing the retained mole fractions by $3/5$ gives $(1/3,1/3,1/3)$. The integer representation avoids any need for a floating-point tolerance when joining states.

A quaternary state has 14 proper nonempty subsets, including four pure components, six binary mixtures and four ternary mixtures. The default `projection` also returns the original state. See [the complete calculation](matched_states.py) for the lookup and component-wise difference.

## Export a composition curve

```bash
python -m multithermo.export --root examples/data --order 2 --molecules 1 3 --temperature-id 0 --out results/water_ethanol.csv
```

The output contains [one row per composition](water_ethanol.csv). Suffixes `_1` and `_2` follow `molecule_id_1` and `molecule_id_2`. Choose a new filename for each export. A filename ending in `.gz` gives compressed CSV.

[Data dictionary](../data/README.md) · [Return to MultiThermo-100M](../README.md)
