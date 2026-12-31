# Quaternary liquid–liquid equilibria at 298.15 K

All **448 mole fractions** for the 56 quaternary tie lines in [Higashiuchi et al. (1992)](https://doi.org/10.1021/je00006a038) agree with the indexed text of Tables III, VII, and IX to all four reported decimal places. The [comparison by tie line](../reference/experiments/comparison_1992.csv) identifies each measurement by journal page, table, plane, and position.

**Source limitation.** The 1992 comparison uses text recovered by optical character recognition (OCR). The original page images for pp. 278–280 were unavailable for visual inspection. The text and the initial transcription may share recognition errors. The independent image check covers the three shared boundary rows in [Higashiuchi et al. (1993), Table 4, p. 335](https://www.jstage.jst.go.jp/article/kakoronbunshu1975/19/2/19_2_333/_pdf#page=3).

## Comparison by table

| 1992 table | Components in the published order | Rows including boundaries | Quaternary tie lines | Matching mole fractions |
| --- | --- | ---: | ---: | ---: |
| III, p. 278 | Heptane, methanol, benzene, toluene | 23 | 20 | 160/160 |
| VII, p. 279 | Heptane, methanol, benzene, octane | 21 | 18 | 144/144 |
| IX, p. 280 | Heptane, methanol, p-xylene, octane | 21 | 18 | 144/144 |
| **Total** | | **65** | **56** | **448/448** |

Each plane starts with a boundary composition in which at least one component is absent. These nine rows account for 72 additional values. In these rows the check interpreted the letter O as zero in zero fractions and discarded a trailing dash after 0.2125. The resulting values agree with the measurement table. Boundary rows do not enter the quaternary statistics. Both phases of every row sum to 1.0000 without rescaling.

## Reading the two phases

The [measurement table](measurements.csv) stores the four mole fractions of phase 1 in `a1`–`a4` and those of the methanol-rich phase 2 in `b1`–`b4`. Divide these integers by 10,000. The comparison file gives the corresponding decimal fractions. Both `position` within a plane and `table_row` within a table start at 1 and include boundary rows in their numbering.

Tables III and IX retain row order in the indexed text. In Table VII, the text lists some columns vertically and interleaves two adjacent columns. The reading order differs across the three planes. The reconstruction used the following constraints before comparing with the stored measurements.

1. With benzene absent, the first row of each plane in Table VII describes a heptane–methanol–octane mixture. The same boundary compositions appear in Table IX with p-xylene absent and in Table 4 of the 1993 study with toluene absent. The three rows read from the 1993 page image served as the reference for column assignment.
2. Each phase must sum to exactly 10,000 in the reported integer units, including at the boundary. No mole fraction was inferred by subtraction.
3. For each plane, the check considered all 128 ways of dividing eight columns into consecutive groups. Within each group, the text follows row order. Among column assignments consistent with the boundary, only one grouping and assignment per plane satisfied both phase sums in every row.

| Plane | Rows | Order of the numeric groups in the indexed text |
| --- | ---: | --- |
| R1 | 6 | `b2`, `b4`, `b3`, `a2`, `a3`, `a1`, `(a4, b1)` |
| R2 | 7 | `b2`, `b3`, `b4`, `a1`, `a2`, `a3`, `(a4, b1)` |
| R3 | 8 | `b4`, `b3`, `a1`, `(a4, b1)`, `b2`, `a3`, `a2` |

Parentheses denote values that alternate by row. This uniqueness holds for the stated reading model. It cannot establish that OCR recognized every printed digit correctly.

## Effect on the reported results

The [activity calculations](../reference/experiments/ties4.csv) store components in increasing order of molecule ID. Reversing that permutation for both phases reproduced every retained composition. Recalculation of the [COSMO-RS and ideal-solution residuals](../reference/experiments/summary.csv) and the [UNIFAC comparisons](../reference/experiments/unifac4.csv) reproduced the reference results.

| Model | Median absolute log-activity residual | 95th percentile |
| --- | ---: | ---: |
| COSMO-RS | 0.1048 | 0.2639 |
| UNIFAC | 0.1671 | 0.3321 |
| Ideal solution | 1.0239 | 1.7699 |

These statistics use the 56 tie lines from 1992 only. For each tie line, the residual is the mean over four components of the absolute difference in log activity between the measured phases. Agreement with the stored calculations checks numerical reproducibility. The accuracy of the original transcription remains subject to visual confirmation.

[Experimental comparisons](../README.md#experimental-sources)
