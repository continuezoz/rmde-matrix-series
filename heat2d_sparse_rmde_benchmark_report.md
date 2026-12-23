# Sparse 2D Anisotropic-Laplacian RMDE Benchmark

Finite-difference anisotropic Laplacian (antistable RMDE matrix) with distributed rank-one actuator and sensor. Construction times are medians over seven measured runs after two untimed warmups and include RADI-CARE, the positive-stability certificate, transformed CALE construction, and implicit RMDE setup. Fully costed Ritz totals also include shift selection and cached factorizations. Residual checks are timed separately. IQRs and raw samples are stored in `formal_timing_summary.csv` and `heat2d_sparse_rmde_benchmark_raw.csv`.

| n | grid | MSA total | LR-ADI log-grid | LR-ADI Ritz | RKSM total | ranks M/L/R/K | max residuals M/L/R/K | residual checks M/L/R/K (s) |
|---:|:---:|---:|---:|---:|---:|:---:|:---:|:---:|
| 930 | 30x31 | 0.01679 | 0.03167 | 0.02187 | 0.02239 | 6/27/6/6 | 3.13e-09/4.59e-09/2.35e-09/3.38e-09 | 0.28/0.21/0.19/0.23 |
| 2550 | 50x51 | 0.04223 | 0.08258 | 0.06550 | 0.05567 | 6/27/6/6 | 3.39e-09/4.90e-09/2.51e-09/3.09e-09 | 0.42/0.50/0.46/0.47 |
| 4970 | 70x71 | 0.12228 | 0.22884 | 0.15604 | 0.14301 | 6/27/6/6 | 3.49e-09/5.02e-09/2.54e-09/2.98e-09 | 1.06/1.45/1.25/1.40 |
| 10100 | 100x101 | 0.22892 | 0.42727 | 0.29962 | 0.27501 | 6/27/6/6 | 3.55e-09/5.09e-09/2.57e-09/2.88e-09 | 2.21/2.79/4.41/3.15 |

Here M/L/R/K denotes MSA, log-grid LR-ADI, fully costed Ritz LR-ADI, and RKSM-CALE. The maximum RMDE residual is evaluated deterministically at all time-grid nodes from signed low-rank factors and small dense cores. Dense P(t_j) matrices are not formed.
