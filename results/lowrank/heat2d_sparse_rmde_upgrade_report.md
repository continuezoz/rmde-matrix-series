# Sparse 2D Anisotropic-Laplacian RMDE Benchmark

Finite-difference anisotropic Laplacian (antistable RMDE matrix) with distributed rank-one actuator and sensor. Construction times are medians over seven measured runs after two untimed warmups and include RADI-CARE, the positive-stability certificate, transformed CALE construction, and implicit RMDE setup. Fully costed Ritz totals also include shift selection and cached factorizations. Residual checks are timed separately. IQRs and raw samples are stored in `formal_timing_summary.csv` and `heat2d_sparse_rmde_benchmark_raw.csv`.

| n | grid | MSA total | LR-ADI log-grid | LR-ADI Ritz | RKSM total | ranks M/L/R/K | max residuals M/L/R/K | residual checks M/L/R/K (s) |
|---:|:---:|---:|---:|---:|---:|:---:|:---:|:---:|
| 930 | 30x31 | 0.03988 | 0.06957 | 0.05100 | 0.05550 | 6/27/6/6 | 3.13e-09/4.59e-09/2.35e-09/3.38e-09 | 0.64/0.54/0.50/0.52 |
| 2550 | 50x51 | 0.08873 | 0.16629 | 0.11107 | 0.11128 | 6/27/6/6 | 3.39e-09/4.90e-09/2.51e-09/3.09e-09 | 1.03/1.12/1.08/1.06 |
| 4970 | 70x71 | 0.20620 | 0.39427 | 0.26065 | 0.24477 | 6/27/6/6 | 3.49e-09/5.02e-09/2.54e-09/2.98e-09 | 1.56/2.60/2.58/2.82 |
| 10100 | 100x101 | 0.43702 | 0.80701 | 0.54209 | 0.52087 | 6/27/6/6 | 3.55e-09/5.09e-09/2.57e-09/2.88e-09 | 3.27/4.85/4.19/4.67 |

Here M/L/R/K denotes MSA, log-grid LR-ADI, fully costed Ritz LR-ADI, and RKSM-CALE. The maximum RMDE residual is evaluated deterministically at all time-grid nodes from signed low-rank factors and small dense cores. Dense P(t_j) matrices are not formed.
