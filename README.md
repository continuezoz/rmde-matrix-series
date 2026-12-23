# Reproducibility Code: RMDE-MSA

MATLAB code, unit tests, and datasets reproducing the numerical experiments in:

> **Matrix Series Reconstruction for Autonomous Riccati Matrix Differential Equations: Dense and Low-Rank Algorithms with Error Analysis**  
> Z. Zhang, J. Liu, B. Vieublé, and J. Zhang

## Environment

- All MATLAB experiments and figures were generated in **MATLAB R2026b** under single-thread execution (`maxNumCompThreads(1)`).
- Hardware: ASUS ROG Zephyrus G16, Intel Core Ultra 9 185H (16 cores, 22 logical processors), 32 GiB RAM, Windows 11.
- Random seeds are fixed inside each benchmark script.
- Construction/offline timings exclude file I/O, plotting, and residual checks unless explicitly noted.
- Formal sparse 2D, diagonal modal, and MIMO runs use **two warmups followed by seven measured runs** in fixed-seed randomized CALE-method order and report medians. Online ten-node gain evaluations (`time_online_feedback_action.m`) use **one warmup followed by three measured runs**.
- Dense fair benchmarks (`run_dense_fair_upgrade_2026b.m`) compute the shared `care(-A,B,Q,R)` and `expm(-A_check*delta_T)` once per matrix and time CALE stages in paired randomized order (one warmup followed by five repeats for `m <= 900` and three for `m > 900`). Wide-spectrum sweeps (`m = 600`) use one warmup followed by three repeats.
- Single-run time-stepping baselines (`BDF2`, `ROS2`, `ode45`) in Supplementary Tables SM1--SM2 come from `run_dense_article_tables_2026b.m`.
- `lradi_sparse_lowrank_profiled.m`, `lradi_diag_lowrank_profiled.m`, and `wachspress_shifts_analytic.m` implement cached multi-shift LR-ADI (both Arnoldi/Ritz and zero-shift-cost analytic real Wachspress shifts).

## Quick Verification

Run the deterministic low-rank RMDE residual unit test from this directory:

```matlab
res = runtests('TestRmdeGridResidualExactLowrank');
assert(all([res.Passed]));
```

## Manuscript Table and Figure Map

| Manuscript item | Script | Primary output(s) |
| --- | --- | --- |
| Table 2 & Tables SM1--SM2 (dense fair comparison, `m <= 1473`) | `run_dense_fair_upgrade_2026b.m` (Part A) | `dense_fair_upgrade_2026b_results.csv` |
| Tables SM1--SM2 (`BDF2`, `ROS2`, `ode45` time-stepping baselines) | `run_dense_article_tables_2026b.m` | `dense_article_tables_2026b_results.csv`, `dense_article_tables_2026b_results.mat` |
| Table 3 (dense wide-spectrum crossover sweep, `m = 600`) | `run_dense_fair_upgrade_2026b.m` (Part C) | `dense_fair_crossover_2026b_results.csv` |
| Table 4 (sparse 2D symmetric diffusion fading-memory filter) | `run_heat2d_sparse_rmde_benchmark.m` | `heat2d_sparse_rmde_upgrade_results.csv`, `heat2d_sparse_rmde_upgrade_raw.csv`, `heat2d_sparse_rmde_upgrade_report.md` |
| Table 5 (sparse 2D non-symmetric convection--diffusion filter) | `run_convdiff2d_sparse_rmde_benchmark.m` | `convdiff2d_sparse_rmde_upgrade_results.csv`, `convdiff2d_sparse_rmde_upgrade_raw.csv`, `convdiff2d_sparse_rmde_upgrade_results.mat` |
| Table 6 (diagonal modal low-rank implicit RMDE, `m <= 100000`) | `run_lq_rl_sota_rmde_benchmark.m` | `lq_rl_sota_rmde_upgrade_results.csv`, `lq_rl_sota_rmde_upgrade_raw.csv`, `lq_rl_sota_rmde_upgrade_report.md` |
| Table 7 (relative Loewner bounds vs. norm bound) | `run_relative_loewner_table.m` | `relative_loewner_table.csv`, `relative_loewner_table.txt` |
| Section 7.4 (horizon-uniform a priori bound values) | `verify_uniform_apriori_bound.m` | `uniform_apriori_bound_results.csv` |
| Figure 1 (time evolution of relative error bounds) | `generate_loewner_bounds_figure.m` | `loewner_bounds_figure_summary.csv`, `loewner_bounds_time_evolution.{pdf,png}` |
| Section 7.4 / Section SM3 / Figure SM2 (shuttle reentry LQR) | `run_shuttle_reentry_case.m` | `shuttle_reentry_results.csv`, `shuttle_reentry_trajectories.csv`, `shuttle_reentry_trajectories.{pdf,png}` |
| Section SM2 / Figure SM1 (Gramian lower bound & crossover) | `generate_gramian_scan_mpmath.py`, `generate_applicability_crossover_figure.m` | `gramian_bound_scan.csv`, `applicability_crossover_results.csv`, `applicability_and_crossover.{pdf,png}` |
| Section SM2 (horizon conditioning sweep) | `diagnose_rmde_time_horizon.m` | `rmde_time_horizon_conditioning.csv` |
| Table SM3 (M-M.E.S.S.-3.1 storage check under `F = I_m`) | `run_mmess_public_modal_fullF_smoketest.m` | `mmess_public_modal_fullF_smoketest.csv`, `mmess_public_modal_fullF_smoketest.mat` |
| Table SM4 (MIMO low-rank benchmark, `p in {1,2,5,10}`) | `test_mimo_lowrank_rmde_advantage.m` | `mimo_lowrank_rmde_advantage.csv`, `mimo_lowrank_rmde_advantage_report.md` |

## Core Solvers and Helpers

- `data20260208/solve_rmde_msa.m`: dense squared Smith RMDE-MSA solver (Algorithm 6.1) with $\mathcal{O}(m^2)$ Cayley formation, certified Frobenius block-tail check, Cholesky backward loop, and retry cap.
- `data20260208/solve_rmde_bs.m`: dense RMDE-BS baseline using MATLAB's native `lyap` (Bartels--Stewart) and the unified Cholesky backward loop.
- `data20260208/solve_rmde_ke.m`, `solve_rmde_bdf2_bs.m`, `solve_rmde_ros2_bs.m`, `solve_rmde_ode.m`, `dsym_dpsd.m`: reference Kalman--Englar solver, time-stepping baselines, and symmetry/PSD defect metrics.
- `wachspress_shifts_analytic.m`: analytic real Wachspress ADI minimax shifts on an interval or sector using `ellipke`/`ellipj`.
- `lradi_sparse_lowrank_profiled.m`, `lradi_diag_lowrank_profiled.m`: cached multi-shift LR-ADI routines for sparse and diagonal operators.
- `time_online_feedback_action.m`: matrix-free GMRES + Taylor exponential online timing for ten-node LQR/filter gains $\widetilde P(t_j)B$.
- `rmde_grid_residual_exact_lowrank.m` and `TestRmdeGridResidualExactLowrank.m`: deterministic thin-QR signed-factor RMDE residual evaluator (Proposition 6.3) and dense-reference unit test.
- `run_dense_large_fair_2026b.m`: resumable shared-`care` script for `m = 3000` and `m = 3240` (optional; not included in the main paper tables).

Figure-generation scripts write to `../../01_Paper/figures/` when located inside the manuscript repository, and automatically fall back to `./figures/` when run inside the standalone code repository.

## External Dependency (Optional)

M-M.E.S.S.-3.1 is not redistributed here. To rerun `run_mmess_public_modal_fullF_smoketest.m` (Table SM3), either:

1. Place M-M.E.S.S. at `external/MMESS-3.1/mmess` relative to this folder (or its parent `02_Code_and_Data/`), or
2. Set the environment variable `MMESS_ROOT` to the M-M.E.S.S. `mmess` directory, or
3. Add M-M.E.S.S. to the MATLAB path before running the script.

## Notes

- Benchmark drivers accept a trailing `diagnostics_only = true` argument to run one untimed acceptance check writing `*_acceptance_diagnostics.csv` without overwriting formal timing CSVs.
- Scripts prefixed with `compare_`, `confirm_`, `search_`, and legacy `*_benchmark_results.csv` files are retained for auditability and historical comparison.
