# Brauer Periodic Materials Benchmark v1 — Tables

# float64 Invariant & FD Audit

## BrauerPeriodic (O3, poly C2, asinh) — `PASS`

| Category | Property | Max Error |
|---|---|---:|
| Architectural guarantee | SO(3) equivariance (E, F, stress) | `8.88e-16` |
| Architectural guarantee | O(3) improper reflection (E, F, stress) | `8.88e-16` |
| Architectural guarantee | T(3) translation invariance | `1.11e-15` |
| Architectural guarantee | PBC wrapping f_i -> f_i + n_i | `9.21e-16` |
| Architectural guarantee | GL_3(Z) unimodular basis invariance | `8.88e-16` |
| Architectural guarantee | Supercell 2x2x2 extensivity | `8.77e-16` |
| Architectural guarantee | Species-aware S_N permutation | `6.66e-16` |
| Architectural guarantee | Net force conservation sum_i F_i = 0 | `4.77e-17` |
| Architectural guarantee | Cauchy stress symmetry sigma = sigma^T | `0.00e+00` |
| Numerically verified | Central FD force check F == -dE/dR | `5.90e-10` |
| Numerically verified | Central FD stress check sigma == (1/vol) dE/deps | `8.62e-12` |

> **Note:** Global rigid-body torque sum_i R_i x F_i is NOT conserved under periodic wrapping; rotational invariance of E(Rg^T, Lg^T), sum_i F_i = 0, and sigma = sigma^T replace it in PBC.
