# Coupled Mass-Spring-Damper RMDE Benchmark

This benchmark uses a sparse coupled mass-spring-damper chain with endpoint input and endpoint output. The terminal penalty is $F=I$ and $R=1$.

| n | CARE(s) | MSA total | BS total | RKSM total | Gal-DM total | BS/MSA | RKSM/MSA | Gal/MSA | MSA max-res | BS max-res | RKSM max-res | Gal max-res |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.08442 | 0.1154 | 0.1197 | 0.1491 | 21.03 | 1.04 | 1.29 | 182.18 | 1.66e-04 | 2.71e-03 | 2.13e-02 | 5.07e-01 |
| 200 | 0.5615 | 0.6017 | 0.6012 | 0.632 | 32.7 | 1.00 | 1.05 | 54.34 | 2.01e-04 | 3.47e-03 | 5.69e-02 | 9.96e-01 |
| 500 | 9.664 | 9.748 | 9.728 | 9.768 | NaN | 1.00 | 1.00 | NaN | 2.40e-04 | 1.41e-03 | 7.63e-02 | NaN |
| 1000 | 100.5 | 100.8 | 100.6 | 100.6 | NaN | 1.00 | 1.00 | NaN | 1.82e-04 | 3.02e-03 | 7.82e-02 | NaN |

The maximum RMDE residual is estimated on all time-grid nodes using fixed Rademacher probes without forming dense $P(t_j)$.
