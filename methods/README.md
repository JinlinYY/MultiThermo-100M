# From molecular structures to mixture properties

Each molecule is represented by a single COSMO surface throughout the temperature and composition grids. Changing a mixture changes its composition and the set of interacting surfaces. The molecular conformer remains fixed.

## Recalculate a four-compound subset

Use Python 3.13 with the [reference calculation dependencies](requirements.txt). Run all commands from the top-level directory. The 50 [supplied surfaces](../data/cosmo) are sufficient for these calculations.

```bash
python -m pip install -r methods/requirements.txt
python -m methods.surfaces.audit
python -m multithermo.validate
python -m multithermo.generate --molecules 1 2 3 4 --workers 2 --out results/four_compounds
```

The first check compares the input SMILES, molecular identifiers, elemental composition, surface checksums and screening segments for all 50 compounds. The second recalculates 35 off-grid and five repeated states. It also compares the five repeats with the corresponding rows in the supplied example.

The last calculation gives 3,790 states across five temperatures. Read them with `query("results/four_compounds", molecules=(1, 3), temperature_id=0)`. A list of molecule IDs selects every nonempty combination of up to four of those compounds. For a single binary system and its pure references, use `--molecules 1 3`.

## Molecular structures and surfaces

1. RDKit interprets the [input SMILES](surfaces/structures.csv). Canonical SMILES and standard InChIKeys identify potential duplicates. The [molecular catalogue](../data/metadata/molecules.csv) preserves the numbering used across all experiments.
2. RDKit generates conformers. Screening uses a 6 kcal mol⁻¹ energy window and a 1.0 Å root-mean-square deviation threshold. GFN2-xTB with ALPB implicit solvation in water refines the candidate structures.
3. ORCA 6.1.1 uses BP86 and CPCM with [element-specific radii](surfaces/conformer/cpcm_radii.inp). The first optimization uses def2-TZVP(-f). One conformer per molecule proceeds to optimization with def2-TZVP and a single-point calculation with def2-TZVPD.
4. The surface checks compare atomic composition with the hydrogen-complete structure and verify positive areas and finite screening charge densities. The [inventory](../data/metadata/cosmo_inventory.json) gives the originating calculation and checksum for every surface.

### Optional surface calculations

Regenerating the quantum chemical inputs requires ORCA and the xTB executable available to ORCA as `otool_xtb`. Both must be accessible on `PATH`. See the [conformer method and provenance](surfaces/README.md). The first command below lists structures without running quantum chemistry.

```bash
python -m methods.surfaces.generate --ids 1 3 --plan
python -m methods.surfaces.generate --ids 1 3 --workers 1
python -m multithermo.generate --surfaces results/surfaces/cosmo --molecules 1 3 --out results/new_surfaces
```

Conformer selection and quantum chemical software versions can affect the resulting surfaces. Use the supplied surfaces for a comparison with the tabulated properties. Calculations with new inputs record their own checksums.

## Composition grids

For $n$ components, enumerate positive integer vectors with sum 20 for binary mixtures or 10 for ternary and quaternary mixtures. Normalize by the sum to obtain the base mole fractions. There are 19, 36 and 84 such vectors, respectively.

For any nonempty subset $S$, the retained fraction is $m_S = \sum_{i\in S}x_i$. The corresponding composition is $x_i^{(S)}=x_i/m_S$ for $i\in S$. Divide the retained integer weights by their greatest common divisor before removing duplicates. Sorting the resulting tuples gives stable composition IDs within each order. See [the grid definitions](../multithermo/grid.py) and [a worked example](../examples/README.md).

## Thermodynamic calculations

[openCOSMO-RS_py](https://github.com/TUHH-TVT/openCOSMO-RS_py) 1.0.0 uses `default_orca` and the reference state `pure_component`. Each composition, including each added projection, is evaluated at the indicated temperature. The [property calculation](../multithermo/cosmo.py) combines log activity coefficients with mole fractions to obtain both reduced Gibbs energies. The [data dictionary](../data/README.md) gives the equations and units.

### Complete grid

```bash
python -m multithermo.generate --plan
python -m multithermo.generate --workers 4 --out results/full
```

The plan counts the states without evaluating them. The full calculation evaluates 107,647,125 states and requires substantial CPU time and storage. Choose the worker count for the available memory and processors. Results are written by temperature and component count. Repeating the same command resumes complete groups of systems after checking their state keys and the calculation settings. Choose a different directory if the surface set, molecule selection or model changes.

To use these results for analysis, set `MULTITHERMO_DATA` to `results/full`. [Full-data checks](../analysis/README.md) independently test the state keys, composition values, thermodynamic identities and matched subsystems.
