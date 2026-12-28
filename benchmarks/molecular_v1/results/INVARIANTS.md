### Numerically Verified Invariants & Reference Gradient Parity (`float64`)

- Device: `cpu` | PyTorch: `2.16.0+cpu` | NumPy: `2.5.5` | Python: `3.12.10` | Commit: `04aa19d` | `all_passed=True`

| Variant | `SO(3)` F | `O(3)` E | `T(3)` F | `S_N` F | `sum F` | `sum r x F` | FD F | Parity E | Parity F | Parity pGrad | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `1h-edge (cos, asinh)` | `1.11e-16` | `0.00e+00` | `7.22e-16` | `1.11e-16` | `1.11e-16` | `7.29e-17` | `1.29e-09` | `1.78e-15` | `1.11e-16` | `1.42e-14` | PASS |
| `1h-undir (poly C2, asinh) [default]` | `2.78e-16` | `1.78e-15` | `4.44e-16` | `9.71e-17` | `1.11e-16` | `1.80e-16` | `6.65e-10` | `0.00e+00` | `1.67e-16` | `5.68e-14` | PASS |
| `1h-undir (nl, poly C2, asinh)` | `1.67e-16` | `1.78e-15` | `4.44e-16` | `1.11e-16` | `1.11e-16` | `1.53e-16` | `1.19e-09` | `1.78e-15` | `2.22e-16` | `4.26e-14` | PASS |
| `1h-undir (nl, poly C2, chiral)` | `1.11e-16` | `2.52e-06` | `3.61e-16` | `1.11e-16` | `8.33e-17` | `6.42e-17` | `3.57e-10` | `8.88e-16` | `4.16e-17` | `2.13e-14` | PASS |
