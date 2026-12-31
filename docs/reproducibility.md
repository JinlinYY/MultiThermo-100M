# Reproducing the study

The smallest independent comparison uses four compounds. The same identifiers connect this example to the molecular catalogue, the complete composition grid and the benchmark assignments.

For calculations that use all 107,647,125 states, [download and verify the complete dataset](../data/README.md#download-and-verify) with `python data/download.py --all` from the repository root. The examples and the supplied numerical tables for Figures 3 and 4 can be used independently of that download.

## Which data are needed?

| Study result | Starting material | Calculation or reference |
| --- | --- | --- |
| Figures 1–2 · Molecular surfaces and composition design | [Input structures](../methods/surfaces/structures.csv) and [COSMO surfaces](../data/cosmo) | [Calculation methods](../methods/README.md) |
| Table 1 · State counts and property definitions | [Composition templates](../data/metadata/compositions.parquet) and [partition counts](../data/validation/partitions.csv) | [Field definitions](../data/README.md) and `python -m multithermo.generate --plan` |
| Table 2 · MultiThermo-100M subsystem coverage | [Projection templates](../data/metadata/projection_templates.parquet) | [Base and complete grids](../analysis/reference/coverage.csv) and `python -m analysis.coverage` |
| Figure 3 · Distribution, consistency and experiment | [Tabulated comparisons](../analysis/reference) for the figure, full state tables for the population statistics | [Numerical tests and experimental records](../analysis/README.md) |
| Table 3 · Five generalization tasks | [Fixed assignments](../benchmarks/reference/splits) and [reference scores](../benchmarks/reference/summary.csv) for comparison, full state tables for training | [Benchmark protocol](../benchmarks/README.md) |
| Figure 4 · Solvent selection and separation | [Design subset](../applications/distillation/inputs/design_states.npz) for ten selected designs, full state tables for the complete solvent screen | [Equilibrium calculations and two-column simulations](../applications/distillation/README.md) |

The comparisons with other datasets in Table 2 draw on the studies cited in the manuscript. The coverage calculation here evaluates the MultiThermo-100M grid.

## Choose a calculation

Run commands from the top-level directory. Use separate Python environments for the tasks below because the original numerical calculations, model training and process simulations used different versions of NumPy and related packages.

| Goal | Environment | First calculation |
| --- | --- | --- |
| Read a curve or find an exact subsystem | Python 3.9 or later with [PyArrow](../requirements.txt) | `python -m examples.matched_states` |
| Recalculate properties on the supplied surfaces | Python 3.13 with the [thermodynamic dependencies](../methods/requirements.txt) | `python -m multithermo.validate` |
| Draw Figure 3 or study interpolation | Python 3.13 with the [analysis dependencies](../analysis/requirements.txt) | `python -m analysis.plot --preview` |
| Reproduce splits and train models | [Conda environment for the benchmarks](../benchmarks/environment.yml) | `python -m benchmarks.splits` |
| Draw Figure 4 or repeat the selected designs | Python 3.13 with the [distillation dependencies](../applications/distillation/requirements.txt) | `python -m applications.distillation.verify` |

For the reference calculations, set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 before running the numerical experiments. Leave Python assertions enabled for the checks.

## Read the full data elsewhere

By default, the download places the state tables under `data/thermodynamics/`. If you used `--output` to select another location, point `MULTITHERMO_DATA` to that directory. For example, if a calculation produced `results/full/thermodynamics/T298.15K/order=2/`, choose the following setting in the shell where you run the analyses.

**Bash**

```bash
export MULTITHERMO_DATA="$PWD/results/full"
```

**PowerShell**

```powershell
$env:MULTITHERMO_DATA = (Resolve-Path "results/full").Path
```

Keep this setting consistent between environments. The query function also accepts the directory directly. The supplied examples select `examples/data` explicitly so their results are independent of the full data location.

## Check the numbers

```bash
python -m unittest discover -s tests -v
python -m multithermo.generate --plan
```

The [state tests](../tests/test_states.py) use only the supplied files. They check all 2,141 projection templates, every state in the four-compound subset, the 50 surface checksums, activity and Gibbs energy identities, and the flattened water–ethanol table. The [download tests](../tests/test_download.py) check the published archive and partition inventories offline. The plan should count 107,647,125 states, of which 7,276,500 are additional projections.

With the full data, `python -m analysis.statistics` checks the keys and thermodynamic identities and records maximum deviations in `results/analysis/scan.json`. In each record, `errors` gives the maximum deviations for the composition vector, its sum, $g^E/(RT)$, $\Delta g_{\mathrm{mix}}/(RT)$ and pure-component $\ln\gamma_i$, in that order. The [reference values](../analysis/reference/scan.json) provide a comparison.

The complete benchmark and distillation checks have additional inputs. Run them in the order described in [the benchmark protocol](../benchmarks/README.md#reproducing-the-scores) and [the separation study](../applications/distillation/README.md#full-solvent-screen-and-design-comparison). The tabulated reference results remain available when a calculation is repeated.

[Return to the study overview](../README.md)
