# Predicting activity coefficients and excess Gibbs energies

How well can a model predict a new composition, a larger mixture, an unseen compound or a different temperature? The five tasks vary what a model can observe before prediction. All targets are homogeneous-liquid COSMO-RS calculations.

[Scores for 220 comparisons](reference/summary.csv) · [Individual runs](reference/runs.csv) · [Fixed system assignments](reference/splits/system_split.parquet) · [Molecular folds](reference/splits/molecule_folds.csv) · [Parameters and seeds](protocol.json)

## Tasks

| Task | Available observations | Evaluation |
| --- | --- | --- |
| B1 · Composition | The 19 binary or 36 ternary base compositions for each system and temperature | Recover the 20 binary or 73 ternary additions. Compare nearest neighbors, linear interpolation, cubic fits and thin-plate splines. Assess how interpolated binary values affect higher-order Köhler predictions. |
| B2 · Mixture order | Binary (B), ternary (T) or combined (BT) training data | Predict ternary systems from binaries and quaternary systems from lower orders. Compare thermodynamic models, Deep Sets and a graph neural network. |
| B3 · Transfer and sample size | Nested fractions of the quaternary training set with different initializations | Compare training from scratch with pretraining on B, T or BT. Vary the number of systems, composition curves and parameter updates. |
| B4 · Mixture or compound | Training systems containing known molecules or a restricted pool of 40 training molecules | Separate previously unseen combinations from mixtures containing held-out molecules. Compare Deep Sets, the graph network and XGBoost. |
| B5 · Temperature | Four of the five temperatures for a given system and composition | Predict 318.15 K by interpolation and 278.15 or 358.15 K by extrapolation. Compare nearest, local linear, global linear, inverse-temperature and quadratic fits. |

The targets are $\ell_i=\ln\gamma_i$ and $f=g^E/(RT)$. B1 and B5 interpolate the two targets separately. In B2–B4, the learned models predict $\ell_i$ and recover $f=\sum_i x_i\ell_i$. The binary thermodynamic baselines include Redlich–Kister expansions of orders 0–3 and NRTL with $\alpha=0.30$. See the [binary fits](reference/fits/summary.csv) and [model equations](baselines/physics.py).

## Sampling and generalization

| Mixture | Training systems | Validation systems | Test systems | Compositions per system |
| --- | ---: | ---: | ---: | ---: |
| Binary | 980 | 122 | 123 | 39 |
| Ternary | 15,680 | 1,960 | 1,960 | 109 |
| Quaternary | 184,240 | 23,030 | 23,030 | 84 |

The [system assignments](reference/splits/system_split.parquet) keep every composition and temperature of a system together. Within each component count, `index` is the zero-based rank of `system_id` in increasing order. A composition curve has one system, one composition and all five temperatures. Its integer ID is `index * m + composition_id`, where `m` is the number of compositions for that order.

- **B2** selects training duration on the source mixtures and refits on the source data. The `equalB`, `equalT` and `equalBT` controls each use 47,775 curves and 30 epochs. `BT` balances the two source orders, and `BTnatural` preserves their observed proportions.
- **B3** uses [nested sample sizes](reference/splits/prefixes.json) of 1%, 5%, 10%, 25%, 50% and 100% of the quaternary training systems. The density comparison allocates 7, 21 or 84 compositions per system at fixed totals of 420,000 and 4,200,000 states. The [sample savings](reference/label_savings.csv) use validation targets and a separate test-set check.
- **B4** assigns 40 compounds to training, five to validation and five to testing in each molecular fold. A test system contains at least one test compound and no validation compound. Mixtures that contain both held-out groups are excluded from that fold. Each molecule belongs to the test group once. See [scores by fold](reference/B4/folds.csv) and [variation across folds](reference/B4/distribution.csv).

The neural models use [12 RDKit descriptors](reference/splits/descriptors.csv), mole fractions and temperature. The graph network passes messages between all distinct components in a mixture. Its nodes represent molecules. Both networks use mole-fraction-weighted aggregation, a hidden width of 128, an effective batch size of 2,048 and AdamW with learning rate 0.001.

## Reading the results

For `ell`, average absolute error over components within each state, then average by system. For `f`, use one error per state. System grids have equal sizes within each order. The `*_p95` and `*_p99` fields are state-error quantiles. RMSE and $R^2$ for log activity coefficients use individual components. `coverage` is the fraction of planned states with finite predictions.

For example, `B2/sets_BT_4` denotes Deep Sets trained on binary and ternary data and tested on 23,030 quaternary systems. Its mean absolute error in $\ln\gamma_i$ is 0.005546 across the three seeds. This comparison tests a change in mixture order. B4 is the appropriate comparison for new molecular identities.

The [summary](reference/summary.csv) gives means and sample standard deviations over seeds 17, 29 and 43 for neural models. XGBoost uses seed 17. The [numerical](reference/paired_static.csv) and [learned-model](reference/paired_ml.csv) contrasts report paired intervals from 2,000 system resamples. Seed averaging precedes resampling. The intervals describe variation across systems and exclude variation across training seeds.

## Reproducing the scores

The reference scores and assignments can be read independently. Recalculation requires the full [state tables](../data/README.md#reading-the-full-data). Use the [benchmark environment](environment.yml) for the following commands from the top-level directory. Set `MULTITHERMO_DATA` to the directory containing `thermodynamics/`. Keep Python assertions enabled.

```bash
conda env create -f benchmarks/environment.yml
conda activate multithermo-benchmarks
python -m benchmarks.audit
python -m benchmarks.splits
python -m benchmarks.baselines.interpolation
python -m benchmarks.baselines.fit
python -m benchmarks.baselines.physics
python -m benchmarks.evaluation.paired
```

The audit checks all 20 partitions and constructs double-precision arrays indexed by system, temperature, composition and property. The first $n$ channels contain $\ell_i$ and the final channel contains $f$. The [split definitions](splits.py) reproduce the stored assignments and generate the nested curve samples. These calculations also support the [solvent screen](../applications/distillation/README.md).

For neural prediction, the reference environment uses PyTorch 2.6.0 with CUDA 12.6. The pilot fits the binary-source models, equal-budget comparisons and selected B3 and B4 models. These results support the prediction and parameter checks in `test_protocol`. The full calculation reuses completed fits.

```bash
python -m benchmarks.pipeline --pilot
python -m benchmarks.test_protocol
python -m benchmarks.pipeline
python -m benchmarks.report
```

The [learning methods](learning) and [evaluation procedures](evaluation) write calculated files under `results/benchmarks/`. Set `MULTITHERMO_BENCHMARKS` to choose another working directory. Use a separate directory for each data selection and protocol to keep the fitted parameters and splits aligned. The resulting `results/summary.csv` and `results/REPORT.md` contain comparisons with all prescribed seeds. The [reference tables](reference) remain separate.
