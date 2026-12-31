# Cyclohexane–benzene extractive distillation

Can a solvent blend reduce reboiler duty while maintaining both product purities and recoveries? The study combines matched binary, ternary and quaternary properties with a steady-state simulation of an extractive distillation column and a solvent recovery column.

![Figure 4. Vapor–liquid equilibrium comparisons, solvent screening, the two-column design and sensitivity to volatility bias.](../../docs/figures/figure_4.png)

## Recalculate the selected designs

The [design subset](inputs/design_states.npz) contains 49 systems at five temperatures, including all required lower-order faces. It supports the experimental comparisons and the ten selected two-column designs independently of the full thermodynamic tables. Use Python 3.13 in a separate environment for the [separation calculations](requirements.txt). Run these commands from the top-level directory.

```bash
python -m pip install -r applications/distillation/requirements.txt
python -m applications.distillation.equilibrium.validation
python -m applications.distillation.verify
python -m applications.distillation.plot --preview
```

The verification recalculates the [five nominal designs](reference/designs.csv) and the [five designs with a solvent limit](reference/capped.csv). It checks heating and cooling duties, product purities, recoveries and residual solvent fractions. The plot reads the [reference tables](reference) and writes to `results/distillation/figures/`. Omit `--preview` for publication-resolution files.

## Model and interpretation

The [free-energy model](model/surface.py) fits a seventh-degree homogeneous polynomial in composition to the log activity coefficients on the mixture and its faces. Its coefficients vary cubically with scaled temperature. Partial molar derivatives give the component activity coefficients. Predictions near dilute endpoints extend beyond the positive-composition grid.

The [column balances](model/column.py) and [solvent recycle calculation](model/process.py) use an equimolar feed of 100 kmol h⁻¹. The two pressures are 32 and 6.4 kPa. A design must remain within 278.15–358.15 K, meet 99% purity and recovery for both hydrocarbons and pass the liquid stability checks. The solvent-constrained comparison also limits total solvent to 0.50 mol% in each distillate.

Of 8,640 candidate operating conditions, 1,419 met the nominal criteria and 949 also met the solvent limits. At the nominal minimum, the equimolar DMF–DMSO blend required 1.834 MW. With the solvent limit, the 3:1 blend required 1.916 MW. These are minima among the simulated conditions. A failed numerical solve leaves feasibility undetermined.

The [sensitivity analysis](reference/sensitivity.csv) applies a relative-volatility bias inferred from single-solvent measurements. The five imposed bias levels are scenarios with no assigned probabilities. The response of blended solvents to this bias has no direct experimental confirmation in these data.

## Measurements and simulation results

| Comparison | Tables |
| --- | --- |
| Bubble pressures at 318.15 K and relative volatilities at 353.15 K | [Measurements](inputs/experimental.csv) · [Single solvents](inputs/cy_exp.csv) · [Sources](inputs/references.bib) · [Calculated pressures](reference/A_VLE.csv) · [Relative volatility](reference/A_entrainers.csv) |
| Solvent screening at 338.15 K with 40 mol% solvent | [48 single solvents and 3,384 blend compositions](reference/main_screen.csv) · [Recovery pressure](reference/regeneration_check.csv) |
| Separation and recovery | [Design counts](reference/final_counts.csv) · [392 equilibrium stages](reference/trays.csv) · [Material streams](reference/streams.csv) · [Reflux ratios](reference/reflux_slice.csv) |
| Sensitivity and verification | [Additional settings](reference/margin_settings.csv) · [Direct COSMO-RS checks](reference/direct_check.csv) · [Alternative liquid compositions](reference/witness_checked.csv) |

The experimental identifiers NT96, NT98 and LH97 refer to the three bubble-pressure studies listed in the [bibliography](inputs/references.bib). The single-solvent measurements refer to Gonfa et al. The [pure-component correlations](inputs/props.csv) and [binary NRTL parameters](inputs/nrtl.csv) accompany the state subset.

### Reading the design tables

- DMF, DMSO and NMP denote N,N-dimethylformamide, dimethyl sulfoxide and N-methyl-2-pyrrolidone. DD50 and DD75 use DMF with DMSO at 1:1 and 3:1 molar ratios. DN50 and DN75 use DMF with NMP at the same ratios.
- `N` and `M` count equilibrium stages including partial reboilers. `fs`, `ff` and `fg` identify the solvent, hydrocarbon and recovery-column feed stages. `R` and `U` are reflux ratios. `S` is the dry-solvent to fresh-hydrocarbon molar ratio.
- `Cy` and `Bz` are product mole fractions. `rCy` and `rBz` are recoveries. `solv1` and `solv2` are total solvent mole fractions in the distillates.
- `Q1` and `Q2` are reboiler duties in MW, and `Qhot` is their sum. `GJt` is the heat input in GJ per tonne of recovered cyclohexane. Stream flows are in kmol h⁻¹ and temperatures are in K. Suffixes on `x`, `y` and `lg` identify [molecules](../../data/metadata/molecules.csv).

## Full solvent screen and design comparison

First run `python -m benchmarks.audit` with the [full data](../../benchmarks/README.md#reproducing-the-scores). In the separation environment, the commands below extract 50 pure, 1,225 binary, 2,306 ternary and 1,130 quaternary systems. Use the same `MULTITHERMO_BENCHMARKS` setting in both environments if you selected a custom location.

```bash
python -m applications.distillation.prepare
python -m applications.distillation.equilibrium.validation
python -m applications.distillation.equilibrium.screen
python -m applications.distillation.design.matched
python -m applications.distillation.design.analyze
python -m applications.distillation.sensitivity.volatility
python -m applications.distillation.sensitivity.margin
python -m applications.distillation.design.refine
python -m applications.distillation.design.checks
python -m applications.distillation.design.regenerator
python -m applications.distillation.sensitivity.phase_witness
```

For the independent COSMO-RS checks, switch to the [thermodynamic calculation environment](../../methods/README.md). Use the same output directory in both environments.

```bash
python -m applications.distillation.equilibrium.direct
python -m applications.distillation.sensitivity.verify_witness
```

Finally, in the separation environment, run the full verification and plot the newly calculated tables.

```bash
python -m applications.distillation.verify --recalculated
python -m applications.distillation.plot --recalculated
```

The default results directory is `results/distillation/`. Set `MULTITHERMO_DISTILLATION` to select another location. The optional exploratory searches in [scan.py](design/scan.py) set the operating ranges and are excluded from the 8,640 matched conditions.
