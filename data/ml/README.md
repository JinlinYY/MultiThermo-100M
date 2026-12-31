# MultiThermo-100M for machine learning

Predict component activities, activity coefficients and Gibbs energies from molecular structure, composition and temperature. This edition contains **all 107,647,125 states and all 12 thermodynamic properties** from the [original COSMO-RS calculations](https://github.com/JinlinYY/MultiThermo-100M/releases/tag/v1.0.0). Every system uses the same molecule IDs, composition IDs and temperature IDs in both editions.

[Download the ML data](https://github.com/JinlinYY/MultiThermo-100M/releases/tag/ml-v1.0.0) · [Example CSV](https://github.com/JinlinYY/MultiThermo-100M/raw/refs/heads/main/data/ml/example.csv) · [Systems and SMILES](https://github.com/JinlinYY/MultiThermo-100M/raw/refs/heads/main/data/ml/systems.csv.gz) · [Precision by target](https://github.com/JinlinYY/MultiThermo-100M/blob/main/data/ml/precision.csv) · [Study benchmarks](https://github.com/JinlinYY/MultiThermo-100M/tree/main/benchmarks)

## Download and verify

**Try the [example CSV](https://github.com/JinlinYY/MultiThermo-100M/raw/refs/heads/main/data/ml/example.csv)** for 3,790 states of water, methanol, ethanol and acetone. Each row includes component SMILES, mole fractions and all 12 targets. The suffixes `_1` to `_4` refer to component positions. Empty cells denote absent components.

For the full data, choose the properties needed for the study. The 12 targets with shared inputs require **10.73 GiB to download** and **11.79 GiB after extraction**. All systems are available together without predefined training, validation or test assignments. The reader uses NumPy memory maps so only the requested batches need to be read.

### From a copy of the [repository](https://github.com/JinlinYY/MultiThermo-100M)

Run these commands from its top-level directory with Python 3.9 or later. Allow 14 GiB of free disk space for the complete download. The downloader checks the SHA-256 digest of every ZIP and every extracted file. Repeat the same command to resume an interrupted transfer.

```bash
python -m data.ml.download --all
python -m data.ml.download --verify
```

For a smaller training set with the same state coverage, select specific targets. This example downloads the shared inputs, log activity coefficients and reduced excess Gibbs energies.

```bash
python -m data.ml.download --targets ln_gamma gE_RT
python -m data.ml.download --verify --targets ln_gamma gE_RT
```

### Direct downloads

1. Download [shared inputs and NumPy reader](https://github.com/JinlinYY/MultiThermo-100M/releases/download/ml-v1.0.0/MultiThermo-100M-ML-inputs.zip) once. This archive includes the SMILES, system IDs, composition grids, temperature table, molecular descriptors and example CSV.
2. Choose any of the target ZIPs below. Compare each file with the [SHA-256 manifest](https://github.com/JinlinYY/MultiThermo-100M/releases/download/ml-v1.0.0/MultiThermo-100M-ML-SHA256SUMS.txt) using `sha256sum` on Linux, `shasum -a 256` on macOS or `Get-FileHash -Algorithm SHA256` in PowerShell.
3. Extract the ZIPs into the same parent directory. They share the folder `MultiThermo-100M-ML/`. The file `SHA256SUMS.txt` inside it lists the checksums of individual files. For local ZIPs, `python -m data.ml.download --from-dir /path/to/zips --all` performs verification and extraction from the repository.

### Component targets

Each property has one value per component, totaling **419,428,000 values** across all states. Natural logarithms and pure-liquid reference states are used throughout.

| Download | Quantity | Unit | ZIP size |
| --- | --- | --- | ---: |
| [`ln_gamma`](https://github.com/JinlinYY/MultiThermo-100M/releases/download/ml-v1.0.0/MultiThermo-100M-ML-ln_gamma.zip) | Log activity coefficient | 1 | 1,486.6 MiB |
| [`gamma`](https://github.com/JinlinYY/MultiThermo-100M/releases/download/ml-v1.0.0/MultiThermo-100M-ML-gamma.zip) | Activity coefficient | 1 | 1,394.8 MiB |
| [`activity`](https://github.com/JinlinYY/MultiThermo-100M/releases/download/ml-v1.0.0/MultiThermo-100M-ML-activity.zip) | Activity | 1 | 1,433.3 MiB |
| [`excess_chemical_potential`](https://github.com/JinlinYY/MultiThermo-100M/releases/download/ml-v1.0.0/MultiThermo-100M-ML-excess_chemical_potential.zip) | Excess chemical potential | J mol⁻¹ | 1,486.8 MiB |
| [`ln_gamma_combinatorial`](https://github.com/JinlinYY/MultiThermo-100M/releases/download/ml-v1.0.0/MultiThermo-100M-ML-ln_gamma_combinatorial.zip) | Combinatorial contribution to the log activity coefficient | 1 | 1,494.7 MiB |
| [`ln_gamma_residual`](https://github.com/JinlinYY/MultiThermo-100M/releases/download/ml-v1.0.0/MultiThermo-100M-ML-ln_gamma_residual.zip) | Residual contribution to the log activity coefficient | 1 | 1,486.4 MiB |

### Mixture targets

Each property has one value per state, including the pure-component references.

| Download | Quantity | Unit | ZIP size |
| --- | --- | --- | ---: |
| [`gE_RT`](https://github.com/JinlinYY/MultiThermo-100M/releases/download/ml-v1.0.0/MultiThermo-100M-ML-gE_RT.zip) | Molar excess Gibbs energy divided by RT | 1 | 373.2 MiB |
| [`gE`](https://github.com/JinlinYY/MultiThermo-100M/releases/download/ml-v1.0.0/MultiThermo-100M-ML-gE.zip) | Molar excess Gibbs energy | J mol⁻¹ | 373.1 MiB |
| [`gmix_RT`](https://github.com/JinlinYY/MultiThermo-100M/releases/download/ml-v1.0.0/MultiThermo-100M-ML-gmix_RT.zip) | Molar Gibbs energy of mixing divided by RT | 1 | 349.6 MiB |
| [`gmix`](https://github.com/JinlinYY/MultiThermo-100M/releases/download/ml-v1.0.0/MultiThermo-100M-ML-gmix.zip) | Molar Gibbs energy of mixing | J mol⁻¹ | 353.5 MiB |
| [`gE_combinatorial`](https://github.com/JinlinYY/MultiThermo-100M/releases/download/ml-v1.0.0/MultiThermo-100M-ML-gE_combinatorial.zip) | Combinatorial contribution to the molar excess Gibbs energy | J mol⁻¹ | 376.3 MiB |
| [`gE_residual`](https://github.com/JinlinYY/MultiThermo-100M/releases/download/ml-v1.0.0/MultiThermo-100M-ML-gE_residual.zip) | Residual contribution to the molar excess Gibbs energy | J mol⁻¹ | 373.1 MiB |

## Read a training batch

Run the following examples **inside the extracted `MultiThermo-100M-ML/` directory**. The first example needs only NumPy and the two selected properties. With all targets installed, omit `targets` to receive all twelve in the same batch.

```python
from multithermo_ml import Mixtures

data = Mixtures(4, targets=("ln_gamma", "gE_RT"), include_smiles=True)
state = data[0]
print(state["system_id"], state["temperature_K"])
for smi, x, ell in zip(state["smiles"], state["x"], state["ln_gamma"]):
    print(smi, x, ell)

batch = next(data.batches(512, shuffle=True, seed=17))
print(batch["descriptors"].shape, batch["ln_gamma"].shape, batch["gE_RT"].shape)
```

The first quaternary system is water, methanol, ethanol and acetone. At 298.15 K its first composition has mole fractions (0.2, 0.2, 0.2, 0.4). The SMILES are `O`, `CO`, `CCO` and `CC(C)=O` in that order. The three batch shapes are `(512, 4, 12)`, `(512, 4)` and `(512,)`.

### PyTorch

With PyTorch installed, numeric batches can be converted directly to tensors. The example below uses every target in the complete edition. `inputs` and `labels` are kept separate because several properties are algebraically related. Use a suitable loss scale for each quantity and estimate any normalization statistics on training data alone.

```python
import torch
from multithermo_ml import Mixtures

states = Mixtures(3)
batch = next(states.batches(256, shuffle=True, seed=17))
inputs = {k: torch.from_numpy(batch[k]) for k in ("descriptors", "x", "temperature_K")}
labels = {k: torch.from_numpy(batch[k]) for k in states.targets}
print(inputs["x"].shape, len(labels))
```

Each call to `batches` visits the selected states once. With shuffling enabled, the reader permutes systems and then states within blocks of systems. Vary the seed across epochs. The reader also accepts a vector of indices. To use a PyTorch `DataLoader`, keep `include_smiles=False` and retrieve strings through `states.smiles[batch["molecule_ids"]]` when needed.

## Molecules, systems and compositions

- `molecules.csv` maps IDs 1–50 to names, canonical SMILES and InChIKeys. `systems.csv.gz` gives all 251,175 systems, including 50 pure references, with one molecule ID and SMILES per occupied position. A system is an ordered list of separate molecules for modeling. Its order follows increasing molecule ID.
- `descriptors.csv` provides the 12 unscaled molecular descriptors used in the study. `data.descriptor_names` specifies the order. Descriptor vectors have shape `(batch, components, 12)`. Mole fractions `x`, molecular structures and component targets use identical component positions.
- Use `temperature_id=0` to restrict the selection to 298.15 K. IDs 0–4 correspond to 298.15, 278.15, 318.15, 338.15 and 358.15 K, respectively. `is_base` distinguishes the initial grid from added matching compositions.

| Components | Systems | Compositions per temperature | Total states |
| ---: | ---: | ---: | ---: |
| 1 | 50 | 1 | 250 |
| 2 | 1,225 | 39 | 238,875 |
| 3 | 19,600 | 109 | 10,682,000 |
| 4 | 230,300 | 84 | 96,726,000 |
| **Total** | **251,175** | | **107,647,125** |

## Array layout and numerical precision

The key `(system_id, composition_id, temperature_id)` identifies a state in both editions. `system_index` is the zero-based row number within one component count, sorted by `system_id`. Each target folder contains `order_1.npy` through `order_4.npy`. Array dimensions are `(temperature_id, system_index, composition_id)` followed by a component dimension for vector targets. Use `numpy.load(path, mmap_mode="r", allow_pickle=False)` for direct access.

`axes.npz` stores each grid once. For a component count `n`, the arrays `system_id_n`, `molecule_ids_n`, `weights_n` and `is_base_n` use the numeric suffix, for example `weights_3`. Normalize each row of integer weights by its sum to recover the mole fractions. Row zero in the molecular lookup arrays is reserved. To read data outside the current directory, pass `root=` to `Mixtures` or set `MULTITHERMO_ML`.

Each target was independently rounded from its original double-precision value to `float32`. The [precision table](https://github.com/JinlinYY/MultiThermo-100M/blob/main/data/ml/precision.csv) reports absolute differences in the unit of each property. For consistency tests involving small differences or cancellation, use the [original double-precision tables](https://github.com/JinlinYY/MultiThermo-100M/tree/main/data). The [35 off-grid calculations and five repeats](https://github.com/JinlinYY/MultiThermo-100M/tree/main/data/validation) remain separate from training.

To regenerate the arrays from the original dataset, install NumPy and a [compatible PyArrow version](https://github.com/JinlinYY/MultiThermo-100M/blob/main/data/README.md#reading-the-full-data). From the repository root run `python -m data.ml.build --data /path/to/data --output /path/to/new-directory`. The source directory must contain the full `thermodynamics/` tree. The [conversion script](https://github.com/JinlinYY/MultiThermo-100M/blob/main/data/ml/build.py) checks the original files, compositions, state coverage and system IDs before reporting rounding errors.
