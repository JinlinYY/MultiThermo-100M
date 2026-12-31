# State variables and thermodynamic properties

A row represents one liquid state. The three integers `(system_id, composition_id, temperature_id)` uniquely identify it. Molecular structures, mole fractions and all component properties use the same ascending order of molecule IDs.

## Reading the full data

The [small example](../examples/data/thermodynamics) and the full tables follow the same layout. For example, `thermodynamics/T298.15K/order=2/` contains binary states at 298.15 K. Each of the five temperature directories has four subdirectories named `order=1` through `order=4`, each containing Parquet files. The order is the number of components with positive mole fractions.

Use a data directory containing `thermodynamics/` as the first argument to `query`. When omitted, the query reads `MULTITHERMO_DATA` or, if unset, `data/`. The full tables may remain on a separate volume. Metadata and molecular surfaces supplied here remain available independently of the state tables.

```python
from multithermo import query

# Substitute the directory containing the full thermodynamics folder when available.
root = "examples/data"
for batch in query(root, molecules=(1, 3), temperature_id=0, columns=["gE_RT"]):
    print(batch.num_rows, batch["gE_RT"][0].as_py())
```

Each full temperature partition contains **21,529,425 states**. The [partition counts and numerical checks](validation/partitions.csv) give expected counts by temperature and order. For the original full tables, use PyArrow 14.0.2 with Python 3.9 or PyArrow 27.0.0 with Python 3.13. PyArrow 19.0.0 failed to read the original Parquet repetition-level histograms in our checks. The example and metadata tables were also tested with 19.0.0.

## Identifiers and composition

| Field | Interpretation |
| --- | --- |
| `system_id` | An unordered set of compounds, encoded using six bits per ID, starting with the smallest ID in the least significant bits. Use `molecule_ids(system_id)` to decode. |
| `composition_id` | A zero-based index within one component count. Join to the composition table on both `n_components` and `composition_id`. |
| `temperature_id` | The integer key in the temperature table. ID order differs from increasing temperature. |
| `temperature` | Absolute temperature in K. |
| `order` | Component count derived from the partition path. The corresponding column in the system table is `n_components`. |
| `is_base` | True for pure references and original grid points. False for additional binary and ternary compositions. |
| `mole_fractions` | A length-$n$ vector of positive $x_i$ with $\sum_i x_i=1$. A zero fraction places a state in a lower-order system. |

| `temperature_id` | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Temperature (K) | 298.15 | 278.15 | 318.15 | 338.15 | 358.15 |

## Properties and units

All logarithms are natural. Energies use $R=8.314462618$ J mol⁻¹ K⁻¹ and the temperature of the row. The standard state is the pure liquid of each component at that temperature.

| Component vector | Definition | Unit |
| --- | --- | --- |
| `ln_gamma_combinatorial` | Combinatorial contribution to $\ln\gamma_i$ | 1 |
| `ln_gamma_residual` | Residual contribution to $\ln\gamma_i$ | 1 |
| `ln_gamma` | Sum of the two contributions | 1 |
| `gamma` | $\exp(\ln\gamma_i)$ | 1 |
| `activity` | $x_i\gamma_i$ | 1 |
| `excess_chemical_potential` | $RT\ln\gamma_i$ | J mol⁻¹ |

| Mixture scalar | Definition | Unit |
| --- | --- | --- |
| `gE_RT` | $g^E/(RT)=\sum_i x_i\ln\gamma_i$ | 1 |
| `gE` | Molar excess Gibbs energy, $RT$ times `gE_RT` | J mol⁻¹ |
| `gE_combinatorial` | $RT\sum_i x_i\ln\gamma_i^{\mathrm{comb}}$ | J mol⁻¹ |
| `gE_residual` | $RT\sum_i x_i\ln\gamma_i^{\mathrm{res}}$ | J mol⁻¹ |
| `gmix_RT` | $\Delta g_{\mathrm{mix}}/(RT)=\sum_i x_i\ln x_i + g^E/(RT)$ | 1 |
| `gmix` | Molar Gibbs energy of mixing, $RT$ times `gmix_RT` | J mol⁻¹ |

## Related tables

| Table | What it identifies |
| --- | --- |
| [Molecules](metadata/molecules.csv) · [Parquet](metadata/molecules.parquet) | All 50 molecule IDs, names, canonical SMILES, InChI, InChIKey, CAS number, functional group, formula, molecular weight in g mol⁻¹, hydrogen-bond donor and acceptor counts, and COSMO surface provenance. |
| [Systems](metadata/systems.parquet) | One row for each of the 251,175 systems including the 50 pure references. `molecule_ids` gives the order for every vector. |
| [Temperatures](metadata/temperatures.parquet) | Temperature IDs, kelvin values, reference state and physical-state qualification. |
| [Compositions](metadata/compositions.parquet) | The 233 distinct templates across the four orders. Divide each integer `weights` vector by its sum to recover mole fractions. |
| [Projection templates](metadata/projection_templates.parquet) | All 2,141 nonempty projections including self-matches. `positions` selects zero-based positions in the parent. Its length gives the child order, and `subset_composition_id` gives the child composition. `weight_num / weight_den` is the retained fraction before renormalization. Temperature is unchanged. |
| [COSMO inventory](metadata/cosmo_inventory.json) · [Calculation settings](metadata/manifest.json) | Surface areas, volumes, screening-charge ranges, model version, parameterization and surface SHA-256 checksums. Paths in the supplied catalogue are relative to the top-level directory. |

## Validation records

The [35 off-grid states](validation/off_grid.parquet) and [five repeats](validation/replicates.parquet) provide independent numerical checks. They store `molecule_ids` and `reduced_weights` directly. A `sample_id` describes the system and ratio, so include `temperature_id` when identifying a record. The repeats are the equimolar water–ethanol–acetone state at each temperature. These 40 records are excluded from the five benchmark tasks.

[Matched-state example](../examples/README.md) · [Calculation methods](../methods/README.md) · [Validation against measurements](../analysis/README.md)
