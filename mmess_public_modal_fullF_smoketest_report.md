# Public-code compatibility benchmark

All six methods were run in one MATLAB session on the same modal problems. Low-rank totals include the shared RADI-CARE stage, transformed CALE construction, and implicit-representation setup. M-M.E.S.S. entries are direct DRE solver times. Residual evaluation and file output are excluded from all timings.

| n | MSA time/rank | LR-ADI time/rank | RKSM time/rank | BDF1 time/rank | ROS1 time/rank | split2 time/rank |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.0001441 / 5 | 0.0001407 / 47 | 0.0022411 / 8 | 0.19706 / 50 | 0.0766559 / 50 | 0.090119 / 50 |
| 100 | 0.000104 / 5 | 0.0001382 / 47 | 0.0014806 / 8 | 0.641817 / 100 | 0.193219 / 100 | 0.284659 / 100 |
| 200 | 0.0001366 / 5 | 0.000181 / 47 | 0.002056 / 8 | 2.21859 / 200 | 0.688321 / 200 | 1.56598 / 200 |
| 500 | 0.0001731 / 5 | 0.0002444 / 47 | 0.0021414 / 8 | 16.7145 / 500 | 6.15036 / 500 | 17.091 / 500 |

## M-M.E.S.S. scaled finite-difference RMDE defects

| n | BDF1 | ROS1 | split2 | terminal relative error |
|---:|---:|---:|---:|---:|
| 50 | 1.719e-02 | 1.719e-02 | 1.921e-04 | 0.000e+00 |
| 100 | 1.715e-02 | 1.715e-02 | 1.913e-04 | 0.000e+00 |
| 200 | 1.713e-02 | 1.713e-02 | 1.909e-04 | 0.000e+00 |
| 500 | 1.711e-02 | 1.711e-02 | 1.905e-04 | 0.000e+00 |
