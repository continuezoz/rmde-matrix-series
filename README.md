# Reproducibility Code: RMDE-MSA

MATLAB code, unit tests, datasets, and precomputed outputs reproducing the numerical experiments in:

> **Matrix Series Reconstruction for Autonomous Riccati Matrix Differential Equations: Dense and Low-Rank Algorithms with Error Analysis**  
> Z. Zhang, J. Liu, B. Vieublé, and J. Zhang

## Repository Structure

```text
rmde-matrix-series/
├── README.md
├── setup_paths.m
├── src/
│   ├── dense/          # Dense RMDE-MSA, RMDE-BS, KE, BDF2, ROS2, ode45, symmetry/PSD metrics
│   └── lowrank/        # Cached LR-ADI, analytic Wachspress & Ritz shifts, thin-QR residual, online timing
├── experiments/
│   ├── dense/          # Dense fair comparisons, time-stepping baselines, wide-spectrum crossover
│   ├── lowrank/        # Sparse 2D diffusion, convection--diffusion, diagonal modal, MIMO, M-M.E.S.S. check
│   └── bounds/         # Relative Loewner table, horizon-uniform a priori bound, shuttle reentry LQR
├── figures/            # Manuscript & supplement figure generators (MATLAB + Python/mpmath)
├── tests/              # Deterministic low-rank RMDE residual unit test
├── data/
│   └── matrices/       # SuiteSparse .mat test matrices (m <= 3240)
└── results/
    ├── dense/          # Precomputed dense CSV/MAT outputs and environment log
    ├── lowrank/        # Precomputed sparse/modal/MIMO/M-M.E.S.S. CSV/MAT/report outputs
    └── bounds/         # Precomputed Loewner, uniform-bound, Gramian scan, and shuttle outputs
```

Generated figures are written to `results/figures/` (ignored by git).

## Quick Start

From the repository root in MATLAB:

```matlab
paths = setup_paths();
res = runtests('tests/TestRmdeGridResidualExactLowrank.m');
assert(all([res.Passed]));
```

Each experiment, figure script, and unit test also bootstraps `setup_paths()` automatically, so it can be run directly in a fresh MATLAB session.

## Environment

- All MATLAB experiments and figures were generated in **MATLAB R2026b** under single-thread execution (`maxNumCompThreads(1)`).
- Hardware: ASUS ROG Zephyrus G16, Intel Core Ultra 9 185H (16 cores, 22 logical processors), 32 GiB RAM, Windows 11.
- Random seeds are fixed inside each benchmark script.
- Construction/offline timings exclude file I/O, plotting, and residual checks unless explicitly noted.
- Formal sparse 2D, diagonal modal, and MIMO runs use **two warmups followed by seven measured runs** in fixed-seed randomized CALE-method order and report medians. Online ten-node gain evaluations (`src/lowrank/time_online_feedback_action.m`) use **one warmup followed by three measured runs**.
- Dense fair benchmarks (`experiments/dense/run_dense_fair_upgrade_2026b.m`) compute the shared `care(-A,B,Q,R)` and `expm(-A_check*delta_T)` once per matrix and time CALE stages in paired randomized order (one warmup followed by five repeats for `m <= 900` and three for `m > 900`). Wide-spectrum sweeps (`m = 600`) use one warmup followed by three repeats.
- Single-run time-stepping baselines (`BDF2`, `ROS2`, `ode45`) in Supplementary Tables SM1--SM2 come from `experiments/dense/run_dense_article_tables_2026b.m`.

## Manuscript Table and Figure Map

| Manuscript item | Script | Primary output(s) |
| --- | --- | --- |
| Table 2 & Tables SM1--SM2 (dense fair comparison, `m <= 1473`) | `experiments/dense/run_dense_fair_upgrade_2026b.m` (Part A) | `results/dense/dense_fair_upgrade_2026b_results.csv` |
| Tables SM1--SM2 (`BDF2`, `ROS2`, `ode45` time-stepping baselines) | `experiments/dense/run_dense_article_tables_2026b.m` | `results/dense/dense_article_tables_2026b_results.{csv,mat}` |
| Table 3 (dense wide-spectrum crossover sweep, `m = 600`) | `experiments/dense/run_dense_fair_upgrade_2026b.m` (Part C) | `results/dense/dense_fair_crossover_2026b_results.csv` |
| Table 4 (sparse 2D symmetric diffusion fading-memory filter) | `experiments/lowrank/run_heat2d_sparse_rmde_benchmark.m` | `results/lowrank/heat2d_sparse_rmde_upgrade_{results,raw}.csv`, `*_results.mat`, `*_report.md` |
| Table 5 (sparse 2D non-symmetric convection--diffusion filter) | `experiments/lowrank/run_convdiff2d_sparse_rmde_benchmark.m` | `results/lowrank/convdiff2d_sparse_rmde_upgrade_{results,raw}.csv`, `*_results.mat` |
| Table 6 (diagonal modal low-rank implicit RMDE, `m <= 100000`) | `experiments/lowrank/run_lq_rl_sota_rmde_benchmark.m` | `results/lowrank/lq_rl_sota_rmde_upgrade_{results,raw}.csv`, `*_results.mat`, `*_report.md` |
| Table 7 (relative Loewner bounds vs. norm bound) | `experiments/bounds/run_relative_loewner_table.m` | `results/bounds/relative_loewner_table.{csv,txt}` |
| Section 7.4 (horizon-uniform a priori bound values) | `experiments/bounds/verify_uniform_apriori_bound.m` | `results/bounds/uniform_apriori_bound_results.csv` |
| Figure 1 (time evolution of relative error bounds) | `figures/generate_loewner_bounds_figure.m` | `results/bounds/loewner_bounds_figure_summary.csv`, `results/figures/loewner_bounds_time_evolution.{pdf,png}` |
| Section 7.4 / Section SM3 / Figure SM2 (shuttle reentry LQR) | `experiments/bounds/run_shuttle_reentry_case.m` | `results/bounds/shuttle_reentry_{results,trajectories}.csv`, `shuttle_reentry_case.mat`, `results/figures/shuttle_reentry_trajectories.{pdf,png}` |
| Section SM2 / Figure SM1 (Gramian lower bound & crossover) | `figures/generate_gramian_scan_mpmath.py`, `figures/generate_applicability_crossover_figure.m` | `results/bounds/gramian_bound_scan.csv`, `results/bounds/applicability_crossover_results.csv`, `results/figures/applicability_and_crossover.{pdf,png}` |
| Section SM2 (horizon conditioning sweep) | `experiments/lowrank/diagnose_rmde_time_horizon.m` | `results/lowrank/rmde_time_horizon_conditioning.csv` |
| Table SM3 (M-M.E.S.S.-3.1 storage check under `F = I_m`) | `experiments/lowrank/run_mmess_public_modal_fullF_smoketest.m` | `results/lowrank/mmess_public_modal_fullF_smoketest.{csv,mat}`, `*_report.md` |
| Table SM4 (MIMO low-rank benchmark, `p in {1,2,5,10}`) | `experiments/lowrank/test_mimo_lowrank_rmde_advantage.m` | `results/lowrank/mimo_lowrank_rmde_advantage.{csv,mat}`, `*_raw.csv`, `*_report.md` |

## Core Solvers and Helpers

### Dense (`src/dense/`)
- `solve_rmde_msa.m`: dense squared Smith RMDE-MSA solver (Algorithm 6.1) with optimal real shift $q^\star$ (closed-form $q_s$ for real spectra; 65-step golden-section search on $\ln q$ for complex spectra, Proposition 4.2), $\mathcal{O}(m^2)$ Cayley formation, certified Frobenius block-tail check, Cholesky backward loop, and retry cap.
- `solve_rmde_bs.m`: dense RMDE-BS baseline using MATLAB's native `lyap` (Bartels--Stewart) and the unified Cholesky backward loop.
- `solve_rmde_ke.m`, `solve_rmde_bdf2_bs.m`, `solve_rmde_ros2_bs.m`, `solve_rmde_ode.m`, `dsym_dpsd.m`: reference Kalman--Englar solver, time-stepping baselines, and symmetry/PSD defect metrics.

### Low-Rank (`src/lowrank/`)
- `wachspress_shifts_analytic.m`: analytic real Wachspress ADI minimax shifts on an interval or sector using `ellipke`/`ellipj`.
- `lradi_sparse_lowrank_profiled.m`, `lradi_diag_lowrank_profiled.m`: cached multi-shift LR-ADI routines for sparse and diagonal operators.
- `select_penzl_ritz_shifts.m`: Arnoldi/Ritz shift selection for adaptive LR-ADI.
- `time_online_feedback_action.m`: matrix-free left-preconditioned GMRES + Taylor exponential online timing for ten-node LQR/filter gains $\widetilde P(t_j)B$.
- `rmde_grid_residual_exact_lowrank.m` and `rmde_acceptance_diagnostic_row.m`: deterministic thin-QR signed-factor RMDE residual evaluator (Proposition 6.3) and acceptance diagnostics helper.

### Optional Script
- `experiments/dense/run_dense_large_fair_2026b.m`: resumable shared-`care` script for `m = 3000` and `m = 3240` (optional; not included in the main paper tables).

## External Dependency (Optional)

M-M.E.S.S.-3.1 is not redistributed here. To rerun `experiments/lowrank/run_mmess_public_modal_fullF_smoketest.m` (Table SM3), either:

1. Place M-M.E.S.S. at `external/MMESS-3.1/mmess` relative to the repository root, or
2. Set the environment variable `MMESS_ROOT` to the M-M.E.S.S. `mmess` directory, or
3. Add M-M.E.S.S. to the MATLAB path before running the script.

## Notes

- Low-rank benchmark drivers (`run_heat2d_sparse_rmde_benchmark.m`, `run_lq_rl_sota_rmde_benchmark.m`, `test_mimo_lowrank_rmde_advantage.m`) accept a trailing `diagnostics_only = true` argument to run one untimed acceptance check writing `*_acceptance_diagnostics.csv` without overwriting formal timing CSVs.
- Earlier exploratory scripts and pre-upgrade intermediate CSVs from development are retained in git history (initial commit `5b5179a`) to keep the main branch focused on manuscript reproducibility.
