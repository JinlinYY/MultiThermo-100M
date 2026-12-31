# Working with mixture states in Python

The [worked examples](../examples/README.md) use five functions. Each state is identified by `(system_id, composition_id, temperature_id)`.

| Function | Result |
| --- | --- |
| `system_id((1, 3))` | The water–ethanol system ID, 193. Input order does not affect this ID. |
| `molecule_ids(193)` | The tuple `(1, 3)`. Every component vector follows this order. |
| `composition_id((1, 1))` | The equimolar binary composition ID. Supply positive integer amounts in the order returned by `molecule_ids`. |
| `projection(sid, cid, tid, include_parent=False)` | Every proper nonempty subsystem, its exact state key and its retained mole fraction as a rational number. |
| `query(root, molecules=(1, 3), temperature_id=0)` | Arrow batches for water–ethanol at 298.15 K. The directory given by `root` contains `thermodynamics/`. |

## Find the excess Gibbs energy of an equimolar binary mixture

```python
from multithermo import composition_id, query

batches = query(
    "examples/data",
    molecules=(1, 3),
    composition_id=composition_id((1, 1)),
    columns=["temperature", "gE", "gmix"],
)
rows = [row for batch in batches for row in batch.to_pylist()]
for row in sorted(rows, key=lambda r: r["temperature"]):
    print(row["temperature"], row["gE"], row["gmix"])
```

Both energies are molar quantities in J mol⁻¹. The five rows are sorted by physical temperature. For the complete property list and reference state, see the [data dictionary](../data/README.md).

## Select a population

Use `n_components=3` to select all ternary mixtures. Add `is_base=False` to select only the 73 additional compositions per system and temperature. A composition ID is meaningful only within a component count. Supply either `molecules` or `n_components` when specifying `composition_id`.

Keep the batches separate for large populations. For example, the following counts projected ternary states in the example without collecting individual rows.

```python
from multithermo import query

batches = query("examples/data", n_components=3, is_base=False, columns=["system_id"])
print(sum(batch.num_rows for batch in batches))  # 1,460
```

The [calculation protocol](../methods/README.md) describes how to obtain the same quantities from molecular surfaces.
