# Thermodynamic consistency and experimental comparisons

A quaternary mixture has four ternary subsystems. With only the original 0.1 mole-fraction grid, just 24 of the 336 quaternary-to-ternary projections have an exact match. Adding 73 ternary compositions restores all 336 matches. The [coverage table](reference/coverage.csv) also gives the corresponding binary counts.

![Figure 3. Composition coverage, distributions of thermodynamic properties, addition of a fourth component, consistency checks and experimental comparisons.](../docs/figures/figure_3.png)

## Reproduce Figure 3 from the reference tables

Use a Python 3.13 environment with the [analysis dependencies](requirements.txt). Run the commands from the top-level directory.

```bash
python -m pip install -r analysis/requirements.txt
python -m analysis.coverage
python -m analysis.plot --preview
```

The coverage calculation checks all 2,141 projection templates against the integer mole ratios. The plot reads the supplied [numerical results](reference). Omit `--preview` to produce PDF, SVG and PNG files under `results/analysis/figures/`.

## Interpreting the comparisons

| Panels | Question | Numerical results |
| --- | --- | --- |
| a–d | Which projections occur on the base grid, and how similar are the molecular structures? | [Projection layers](reference/layers.csv) · [Molecular pairs](reference/pair_similarity.csv) |
| e–i | How do the property distributions vary with temperature and component count? | [Excess Gibbs energy](reference/scan.json) · [Property quantiles](reference/properties.csv) |
| j–l | How much does adding a fourth component change the other three activity coefficients? | [Matched responses](reference/matched/summary.csv) · [Chemical classes](reference/matched/classes.csv) |
| m–n | Do local composition derivatives satisfy Gibbs–Duhem, and do the retained components approach the subsystem limit? | [Directional residuals](reference/gd.csv) · [Dilution limits](reference/limits_expanded.csv) |
| o–q | How much does interpolation change calculated activities? | [Composition errors](reference/interpolation/summary.csv) · [Paired errors](reference/interpolation/paired_interior.csv) · [37 ternary tie lines](reference/interpolation/grid_lle_compare.csv) |
| r–v | How closely do calculated properties agree with measurements? | [Water activity](reference/experiments/water_activity.csv) · [Infinite dilution](reference/experiments/thermoml.csv) · [Ternary](reference/experiments/unifac3.csv) and [quaternary](reference/experiments/unifac4.csv) tie lines |

**Addition of a fourth component.** For each quaternary system, designate each molecule in turn as the added component. Keep the three other components equimolar and compare their $\ln\gamma_i$ values with the matched ternary reference at the same temperature. This gives 921,200 addition paths at each temperature, with added mole fractions 0.1, 0.4 and 0.7. The signed change is the quaternary value minus the ternary value.

**Numerical consistency.** Central differences exchange material between one component and the last while keeping the total fixed. The residual is the absolute value of the mole-fraction-weighted directional derivative of the log activity coefficients. The design samples 100 systems per mixture order and tests equimolar and enriched compositions. Dilution tests reduce the amount of each removable component relative to each retained component to $10^{-2}$, $10^{-4}$ and $10^{-6}$.

**Interpolation.** The held-out test uses the added binary and ternary points as targets. The interior test samples 100 systems per order, ten compositions per system and five temperatures. The [direct evaluations](reference/interpolation/interior_evaluations.parquet) contain 15,000 independent query states and 1,500 grid controls. Both tests measure interpolation error relative to COSMO-RS. The comparisons below address agreement with experiments.

## Experimental sources

- [Allan and Mauer](https://pmc.ncbi.nlm.nih.gov/articles/PMC5413208/) measured water activity at 298.15 K in aqueous methanol and ethanol. The 31 comparisons use linear interpolation of water activity as a function of water mole fraction.
- The [NIST ThermoML Archive](https://www.nist.gov/mml/acmd/trc/thermoml/thermoml-archive) supplies records matched by full standard InChIKey. The [activity table](reference/experiments/thermoml.csv) includes 454 single-solvent and 42 mixed-solvent observations. The latter come from [Sedov et al.](https://doi.org/10.1016/j.jct.2015.12.034). The solute is listed first. Bias is calculated minus experimental $\ln\gamma_i^\infty$.
- The [1,923 ternary tie lines](reference/experiments/ties.csv) retain the source DOI, data block and row. Reported mass fractions are converted to mole fractions for each phase. Both endpoints of 37 tie lines lie inside the ternary grid at tabulated temperatures.
- The [quaternary measurements](experiments/measurements.csv) come from Higashiuchi et al. ([1992](https://doi.org/10.1021/je00006a038) and [1993](https://doi.org/10.1252/kakoronbunshu.19.333)). The source columns follow the order of each published table and store mole fractions in units of 0.0001. Excluding boundary rows leaves [92 tie lines](reference/experiments/ties4.csv). All 448 mole fractions for the 56 tie lines from 1992 agree with the [indexed text of Tables III, VII, and IX](experiments/transcription.md). **The 1992 page images remain unchecked.** The [year-specific summaries](reference/experiments/summary.csv) allow a separate analysis of the 36 records from 1993.

At measured liquid–liquid coexistence endpoints $\alpha$ and $\beta$, the residual $D_{\mathrm{LLE}}$ is the mean absolute difference between $\ln a_i^\alpha$ and $\ln a_i^\beta$ over components. A small residual indicates closer agreement with equal activities. The test holds the measured endpoints fixed.

## Recalculate from the full state tables

Set `MULTITHERMO_DATA` as described in the [data guide](../data/README.md). The following calculations use the supplied surfaces and the full Parquet tables. Results go to `results/analysis/`. Keep Python assertions enabled. For intermediate tables, the calculation reports whether it is reading a new result or the corresponding reference table.

```bash
python -m analysis.statistics
python -m analysis.coverage
python -m analysis.chemical_space
python -m analysis.consistency
python -m analysis.dilution
python -m analysis.matched.addition
python -m analysis.matched.verify
python -m analysis.interpolation.interior
python -m analysis.interpolation.evaluate
python -m analysis.experiments.grid
python -m analysis.interpolation.tie_lines
python -m analysis.experiments.quaternary
python -m analysis.experiments.unifac
```

The direct interior calculations can be omitted when the supplied reference evaluations are used. The last two comparisons use measured liquid compositions and original UNIFAC group assignments.

### Selecting experimental records again

To repeat the ThermoML selection, supply the JSON tar archive as `thermoml.tar.gz`. The archive version affects which studies are available. The DOI, block and row fields in the reference tables identify the observations used in the study.

```bash
python -m analysis.experiments.extract thermoml.tar.gz
python -m analysis.experiments.activity
python -m analysis.experiments.extract thermoml.tar.gz --lle
python -m analysis.experiments.ternary
```

Run the selection before the grid and UNIFAC comparisons when using newly extracted measurements. Once all plotted tables have been recalculated, `python -m analysis.plot --recalculated` reads them from `results/analysis/`. The default plot always uses the supplied reference tables.
