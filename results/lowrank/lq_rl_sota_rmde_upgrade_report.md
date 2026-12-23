# LQ/RL-Motivated RMDE Benchmark

Construction times are medians over seven measured runs after two untimed warmups. They include the shared RADI-CARE stage, the positive-stability certificate, and the method-specific transformed CALE and implicit RMDE setup. Fully costed Ritz totals also include shift selection and cached factorizations. Residual checking is timed separately for each method and excluded from construction totals. IQRs and raw samples are stored in `formal_timing_summary.csv` and `lq_rl_sota_rmde_benchmark_raw.csv`.

## Formal Construction and Residual Timings

| n | MSA total | LR-ADI log-grid | LR-ADI Ritz | RKSM total | max residuals M/L/R/K | residual checks M/L/R/K (s) |
|---:|---:|---:|---:|---:|:---:|:---:|
| 20000 | 0.01686 | 0.02861 | 0.07986 | 0.06207 | 2.61e-09/3.53e-09/3.38e-09/3.85e-09 | 9.32/15.34/12.35/13.76 |
| 50000 | 0.03968 | 0.07451 | 0.22216 | 0.20647 | 4.53e-09/2.24e-09/4.95e-10/5.70e-10 | 71.50/47.70/43.96/56.73 |
| 100000 | 0.08394 | 0.10061 | 0.35092 | 0.25302 | 8.43e-09/1.92e-09/8.39e-10/9.51e-10 | 172.94/205.71/140.83/212.27 |

## Rank and CALE Residual

| n | CARE rank | MSA rank/res | log-grid rank/res | Ritz rank/res | RKSM rank/res | Gal-DM rank/res |
|---:|---:|---:|---:|---:|---:|---:|
| 20000 | 33 | 8/2.48e-09 | 51/5.39e-10 | 7/8.70e-10 | 7/1.74e-09 | 7/2.71e-01 |
| 50000 | 38 | 18/2.25e-09 | 58/1.22e-09 | 5/1.15e-10 | 7/5.68e-10 | 7/2.21e-01 |
| 100000 | 42 | 35/2.80e-09 | 65/8.31e-10 | 4/1.25e-09 | 7/7.74e-10 | 7/2.00e-01 |

Here M/L/R/K denotes MSA, log-grid LR-ADI, fully costed Ritz LR-ADI, and RKSM-CALE. The maximum RMDE residual is evaluated deterministically at all time-grid nodes from signed low-rank CARE and CALE residual factors. Gal-DM is retained as projection context and is not part of the accuracy-matched formal timing claim.
