# Low-Rank MIMO RMDE Benchmark

Construction times are medians over seven measured runs after two untimed warmups. They include the shared RADI-CARE solve, the positive-stability certificate, and the CALE factor construction. The fully costed Ritz totals also include deterministic Arnoldi/Ritz extraction, shift selection, and cached factorizations. Deterministic residual checking is timed separately for each method and excluded from construction totals. The RKSM baseline uses a block rational Krylov basis for MIMO right-hand sides. IQRs and all raw samples are available in `formal_timing_summary.csv` and `mimo_lowrank_rmde_advantage_raw.csv`.

| n | r | MSA total (s) | LR-ADI log-grid (s) | LR-ADI Ritz (s) | block RKSM (s) | ranks M/L/R/K | max RMDE residuals M/L/R/K | residual checks M/L/R/K (s) |
|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| 5000 | 1 | 0.00314 | 0.00468 | 0.00794 | 0.00919 | 5/47/5/8 | 1.69e-09/1.74e-09/1.68e-09/1.87e-09 | 1.08/1.40/1.04/1.42 |
| 5000 | 2 | 0.00760 | 0.01137 | 0.01141 | 0.02032 | 10/94/10/13 | 1.73e-09/1.78e-09/1.72e-09/1.91e-09 | 3.41/4.85/3.38/5.23 |
| 5000 | 5 | 0.01618 | 0.02577 | 0.01783 | 0.07214 | 25/235/25/31 | 1.71e-09/1.76e-09/1.70e-09/1.90e-09 | 25.79/36.08/25.95/41.80 |
| 5000 | 10 | 0.03411 | 0.05439 | 0.03609 | 0.18498 | 50/470/50/56 | 1.72e-09/1.77e-09/1.71e-09/1.90e-09 | 139.67/199.40/139.81/230.29 |
| 10000 | 1 | 0.00385 | 0.00687 | 0.02617 | 0.01386 | 6/48/6/7 | 1.42e-10/1.94e-10/1.84e-10/3.06e-10 | 2.12/2.85/2.47/3.05 |
| 10000 | 2 | 0.01660 | 0.02347 | 0.03801 | 0.04503 | 12/96/12/13 | 1.42e-10/1.91e-10/1.85e-10/3.07e-10 | 9.19/12.42/9.60/12.07 |
| 10000 | 5 | 0.03326 | 0.05513 | 0.05644 | 0.13644 | 30/240/30/31 | 1.38e-10/1.89e-10/1.82e-10/2.98e-10 | 75.71/94.25/81.46/99.44 |
| 10000 | 10 | 0.07047 | 0.11034 | 0.08855 | 0.34026 | 60/480/60/60 | 1.37e-10/1.88e-10/1.81e-10/2.93e-10 | 377.46/424.99/383.12/497.10 |

Here M/L/R/K denotes MSA, log-grid LR-ADI, fully costed Ritz LR-ADI, and block RKSM-CALE. The MSA truncation is selected by the recomputed deterministic CALE residual. The maximum RMDE residual is then evaluated at all 11 time-grid nodes from signed low-rank CARE and CALE residual factors. The increasing residual-check cost reflects the implicit inverse actions on wider MIMO blocks.
