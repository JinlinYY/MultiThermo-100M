# MultiThermo-100M

**Subsystem-matched thermodynamic data for binary, ternary, and quaternary molecular mixtures**

MultiThermo-100M provides COSMO-RS predictions of activity coefficients and Gibbs energies for liquid mixtures. To study the effect of adding a component, researchers can compare a mixture with its subsystems at the same temperature and the same mole ratios of the shared components.

[Methods](methods/README.md) · [Dataset](data/README.md) · [ML data](data/ml/README.md) · [Downloads](#downloads) · [Examples](examples/README.md) · [Benchmarks](benchmarks/README.md) · [Results](#results-at-a-glance) · [Paper figures](#paper-figures) · [Directory map](#directory-map)

![MultiThermo-100M links quaternary mixtures to their ternary and binary subsystems for thermodynamic validation, model evaluation, and solvent selection.](docs/figures/figure_1.png)

## Research overview

The dataset contains **107,647,125 state points** for **251,125 mixtures** and their **50 pure components**. Each state specifies a set of compounds, a composition, and a temperature. The five temperatures range from 278.15 to 358.15 K in steps of 20 K.

The study uses these matched states in three ways.

1. **Thermodynamic validation** tests Gibbs–Duhem consistency and checks whether the remaining components approach their subsystem values as one component vanishes. Comparisons with measurements cover water activity, activity coefficients at infinite dilution, and liquid–liquid equilibria.
2. **Predictive modeling** examines how well models generalize to new compositions, mixtures, compounds, and temperatures. Five benchmark tasks include transfer from binary and ternary data to quaternary mixtures.
3. **Solvent selection** compares 48 single solvents and 3,384 blend compositions for cyclohexane–benzene separation. Two-column simulations evaluate product purity, recovery, and reboiler duty.

## Matched compositions

Consider an equimolar mixture of water, ethanol, and acetone at 298.15 K. Adding methanol to a mole fraction of 0.4 reduces the mole fraction of each original component from 1/3 to 0.2 while preserving their relative proportions.

| Mixture at 298.15 K | Water | Methanol | Ethanol | Acetone | $g^E/(RT)$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ternary | 1/3 | — | 1/3 | 1/3 | 0.10497387 |
| Quaternary | 0.2 | 0.4 | 0.2 | 0.2 | 0.06149731 |

The equimolar ternary composition falls between points on the original 0.1 mole-fraction grid. Each of the 84 quaternary compositions has four ternary subsystems. Only **24 of these 336 projections** have exact matches on the original grid. Adding 73 ternary compositions gives exact matches for **all 336**. COSMO-RS evaluates each added composition directly.

See [Figure 2](docs/figures/figure_2.png) for the composition grids and [subsystem coverage](analysis/reference/coverage.csv) for the counts at each mixture order.

## Dataset coverage

| System type | Systems | Base compositions | Added compositions | States at five temperatures |
| --- | ---: | ---: | ---: | ---: |
| Pure component | 50 | 1 | 0 | 250 |
| Binary | 1,225 | 19 | 20 | 238,875 |
| Ternary | 19,600 | 36 | 73 | 10,682,000 |
| Quaternary | 230,300 | 84 | 0 | 96,726,000 |
| **Total** | **251,175** | | | **107,647,125** |

Composition counts are per system and temperature. The additional compositions account for 7,276,500 states. The [35 off-grid calculations and five repeats](data/README.md#validation-records) are independent checks and fall outside these totals.

The [thermodynamic properties](data/README.md#properties-and-units) include activities, activity coefficients, excess chemical potentials, molar excess Gibbs energies, and molar Gibbs energies of mixing. The calculations assume a homogeneous liquid and use pure liquids at the same temperature as reference states. Some mixtures may be unstable as a single liquid phase.

## Downloads

Both editions cover **107,647,125 states** and **12 thermodynamic properties**. The [molecular catalogue](data/metadata/molecules.csv) gives canonical SMILES for all 50 molecules. The [system index](data/ml/systems.csv.gz) lists the SMILES in the same order as the mole fractions and component properties for all 251,175 systems.

The [four-compound CSV](data/ml/example.csv) and [Parquet example](examples/data/) contain **3,790 states** covering all 15 nonempty combinations of water, methanol, ethanol and acetone.

### Machine learning · 10.73 GiB

The [NumPy edition](https://github.com/JinlinYY/MultiThermo-100M/releases/tag/ml-v1.0.0) stores each property independently in single precision. The [ML guide](data/ml/README.md) explains how to choose targets and read batches with SMILES, molecular descriptors, compositions and temperatures. Each mixture order includes all its systems without predefined data partitions.

Run the following command from the repository root for all 12 targets. Use `--targets ln_gamma gE_RT` in place of `--all` for an example with two properties.

```bash
python -m data.ml.download --all
```

### Original calculations · 28.02 GiB

The [double-precision Parquet edition](https://github.com/JinlinYY/MultiThermo-100M/releases/tag/v1.0.0) contains 176 independent ZIP files. Choose [pure and binary states](https://github.com/JinlinYY/MultiThermo-100M/releases/download/v1.0.0/MultiThermo-100M-pure-binary.zip) for a first study, or select [ternary and quaternary states by temperature](data/downloads.md). To retrieve all of the original calculations, run the following command from the repository root with Python 3.9 or later.

```bash
python data/download.py --all
```

The [data guide](data/README.md#download-and-verify) explains how to select a subset, resume a transfer, and check the [SHA-256 manifest](https://github.com/JinlinYY/MultiThermo-100M/releases/download/v1.0.0/MultiThermo-100M-SHA256SUMS.txt). If you keep the tables elsewhere, set `MULTITHERMO_DATA` to the directory containing `thermodynamics/`. The [calculation methods](methods/README.md) describe how to regenerate the properties from the supplied surfaces.

## Reproduce the example

Run the following commands from the directory containing this README with Python 3.9 or later. Both examples use the included data and require only PyArrow.

```bash
python -m pip install -r requirements.txt
python -m examples.matched_states
python -m examples.water_ethanol
```

The [first example](examples/matched_states.py) finds all 14 proper subsystems of the quaternary mixture above. On adding methanol, the calculated $\ln\gamma_i$ increases by **0.051907** for water and decreases by **0.021534** for ethanol and **0.033229** for acetone.

The [second example](examples/water_ethanol.py) returns all 39 water–ethanol compositions at 298.15 K. The [same values are available as CSV](examples/water_ethanol.csv). See [Python queries](multithermo/README.md) to select other compounds, compositions, or temperatures.

## Results at a glance

How typical is the effect of methanol in this example? For each of the 230,300 quaternary mixtures, the study treats each component in turn as the fourth component and keeps the other three in equal proportions. At each mole fraction shown below, this gives **921,200 comparisons** with equimolar ternary mixtures at 298.15 K. The percentiles cover the absolute changes in $\ln\gamma_i$ for all three retained components.

| Mole fraction of the added component | Median absolute change in $\ln\gamma_i$ | 95th percentile |
| ---: | ---: | ---: |
| 0.1 | 0.0481 | 0.2097 |
| 0.4 | 0.1939 | 0.9145 |
| 0.7 | 0.3573 | 1.9043 |

At a mole fraction of 0.4, all three changes in the methanol example are smaller in magnitude than the median of 0.1939. The [matched comparisons](analysis/reference/matched/summary.csv) give the corresponding statistics at all five temperatures.

The [benchmark results](benchmarks/reference/summary.csv) report errors for 220 model and task comparisons. In the [distillation study](applications/distillation/README.md), an equimolar blend of DMF and DMSO gave the lowest total reboiler duty among the feasible designs under the nominal constraints, **1.834 MW**.

## Paper figures

| Figure | Data and calculations |
| --- | --- |
| [1 · Research overview](docs/figures/figure_1.png) | [Compound selection](data/metadata/molecules.csv) · [Research methods](methods/README.md) |
| [2 · Dataset construction](docs/figures/figure_2.png) | [Molecular surfaces](methods/surfaces/README.md) · [Composition grids](multithermo/grid.py) · [COSMO-RS](multithermo/cosmo.py) |
| [3 · Thermodynamic properties and validation](docs/figures/figure_3.png) | [Numerical results](analysis/reference/) · [Experimental comparisons](analysis/README.md#experimental-sources) · [Plot](analysis/plot.py) |
| [4 · Solvent screening and extractive distillation](docs/figures/figure_4.png) | [Measurements](applications/distillation/inputs/) · [Designs](applications/distillation/reference/) · [Plot](applications/distillation/plot.py) |

The [reproduction guide](docs/reproducibility.md) lists the data and software needed for each figure and table.

## Directory map

Expand a section to browse the first three directory levels. Each folder name opens its contents. The guides explain the methods, data, and calculations.

<details>
<summary>data/ — Molecular structures, composition grids, and validation records</summary>

[Browse data/](data/) · [Download and verify](data/README.md#download-and-verify) · [Data dictionary](data/README.md#properties-and-units)

- [cosmo/](data/cosmo/) — COSMO surfaces for the 50 compounds.
- [metadata/](data/metadata/) — [Molecules](data/metadata/molecules.csv), [systems](data/metadata/systems.parquet), [temperatures](data/metadata/temperatures.parquet), [compositions](data/metadata/compositions.parquet), and [subsystem projections](data/metadata/projection_templates.parquet).
- [ml/](data/ml/) — [SMILES and system IDs](data/ml/systems.csv.gz), [target selection](data/ml/README.md), [example CSV](data/ml/example.csv), and [rounding errors](data/ml/precision.csv).
- [validation/](data/validation/) — [Archive checksums](data/validation/archives.csv), [partition counts](data/validation/partitions.csv), [off-grid calculations](data/validation/off_grid.parquet), and [repeated states](data/validation/replicates.parquet).

</details>

<details>
<summary>examples/ — Matched mixtures and water–ethanol properties</summary>

[Browse examples/](examples/) · [Worked examples](examples/README.md)

- [data/](examples/data/) — Complete subset for the four example compounds.
  - [thermodynamics/](examples/data/thermodynamics/) — State tables by temperature and number of components.
- [matched_states.py](examples/matched_states.py) — Find the ternary reference for a quaternary state.
- [water_ethanol.py](examples/water_ethanol.py) — Read a binary composition curve at 298.15 K.

</details>

<details>
<summary>multithermo/ — Thermodynamic calculations, subsystem matching, and data queries</summary>

[Browse multithermo/](multithermo/) · [Python examples](multithermo/README.md)

- [Composition grids](multithermo/grid.py) and [state tables](multithermo/construction.py) define the identifiers and subsystem relationships.
- [COSMO-RS calculations](multithermo/cosmo.py), [mixture generation](multithermo/generate.py), and [validation](multithermo/validate.py) give the predicted properties and numerical checks.
- [Queries](multithermo/query.py) and [CSV export](multithermo/export.py) select states by molecule, composition, and temperature.

</details>

<details>
<summary>methods/ — Conformer selection and COSMO surface generation</summary>

[Browse methods/](methods/) · [Calculation methods](methods/README.md)

- [surfaces/](methods/surfaces/) — [Starting structures](methods/surfaces/structures.csv), [surface calculations](methods/surfaces/generate.py), and [molecular identity checks](methods/surfaces/audit.py).
  - [conformer/](methods/surfaces/conformer/) — Conformer generation, CPCM radii, and surface interpretation. See [surface provenance](methods/surfaces/README.md).

</details>

<details>
<summary>analysis/ — Thermodynamic consistency, interpolation, and experimental comparisons</summary>

[Browse analysis/](analysis/) · [Validation methods](analysis/README.md)

- [matched/](analysis/matched/) — Changes in activity coefficients on adding a fourth component.
- [interpolation/](analysis/interpolation/) — Errors at projected compositions, interior points, and phase boundaries.
- [experiments/](analysis/experiments/) — Water activity, infinite dilution, and liquid–liquid equilibria.
- [reference/](analysis/reference/) — Numerical results for [Figure 3](docs/figures/figure_3.png).
  - [matched/](analysis/reference/matched/) — Responses by temperature, composition, and chemical class.
  - [interpolation/](analysis/reference/interpolation/) — Direct evaluations and error distributions.
  - [experiments/](analysis/reference/experiments/) — Measurements and comparisons with COSMO-RS and UNIFAC.

</details>

<details>
<summary>benchmarks/ — Five prediction tasks, fixed data splits, and model comparisons</summary>

[Browse benchmarks/](benchmarks/) · [Benchmark protocol](benchmarks/README.md) · [Scores](benchmarks/reference/summary.csv)

- [baselines/](benchmarks/baselines/) — Interpolation and thermodynamic models.
- [learning/](benchmarks/learning/) — Deep Sets, graph neural networks, and XGBoost.
- [evaluation/](benchmarks/evaluation/) — Error measures, paired comparisons, and uncertainty estimates.
- [reference/](benchmarks/reference/) — Results by task, model, and random seed.
  - [B1/](benchmarks/reference/B1/) — Composition interpolation and its effect on predictions for larger mixtures.
  - [B4/](benchmarks/reference/B4/) — Performance on unseen combinations and held-out compounds.
  - [fits/](benchmarks/reference/fits/) — Binary model fits.
  - [splits/](benchmarks/reference/splits/) — System assignments, molecular folds, and sample sizes.

</details>

<details>
<summary>applications/ — Solvent screening and extractive distillation</summary>

[Browse applications/](applications/) · [Separation study](applications/distillation/README.md)

- [distillation/](applications/distillation/) — Cyclohexane–benzene separation and solvent recovery.
  - [inputs/](applications/distillation/inputs/) — Measurements, physical properties, and [states for the selected designs](applications/distillation/inputs/design_states.npz).
  - [equilibrium/](applications/distillation/equilibrium/) — Vapor–liquid equilibrium comparisons and solvent screening.
  - [model/](applications/distillation/model/) — Gibbs energy model, column balances, and solvent recycle.
  - [design/](applications/distillation/design/) — Operating conditions, purity constraints, and energy demand.
  - [sensitivity/](applications/distillation/sensitivity/) — Relative volatility and liquid stability.
  - [reference/](applications/distillation/reference/) — Solvent rankings, column designs, and results for [Figure 4](docs/figures/figure_4.png).

</details>

<details>
<summary>tests/ — Molecular identities, composition matching, and thermodynamic identities</summary>

[Browse tests/](tests/) · [Numerical checks](docs/reproducibility.md#check-the-numbers)

The [state tests](tests/test_states.py) use the supplied example and molecular surfaces. The [download tests](tests/test_download.py) check the published file counts, subset selection, and recovery from interrupted transfers. The [ML tests](tests/test_ml.py) check component order, target values and batch coverage. The [benchmark tests](benchmarks/test_protocol.py) also require calculated predictions and model weights.

</details>

<details>
<summary>docs/ — Reproduction guide and paper figures</summary>

[Browse docs/](docs/) · [Guide to the figures and tables](docs/reproducibility.md)

- [figures/](docs/figures/) — [Research overview](docs/figures/figure_1.png), [dataset construction](docs/figures/figure_2.png), [validation](docs/figures/figure_3.png), and [distillation](docs/figures/figure_4.png).

</details>

**Python environments** · [Data queries](requirements.txt) · [Thermodynamic calculations](methods/requirements.txt) · [Analysis](analysis/requirements.txt) · [Benchmarks](benchmarks/environment.yml) · [Distillation](applications/distillation/requirements.txt)
