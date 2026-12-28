# Brauer Rigid-Body Robotics v1 — float64 Invariant & Lie-FD Audit

## BrauerRigidBody (chiral SO3, free) — `PASS`

| Category | Property | Max Error |
|---|---|---:|
| Architectural guarantee | Joint SE(3) equivariance (U, F, body tau) | `3.33e-16` |
| Architectural guarantee | Improper O(3) chirality check (det=-1) | `2.19e-03` |
| Architectural guarantee | T(3) translation invariance | `6.94e-17` |
| Architectural guarantee | Net linear force conservation sum_i F_i = 0 | `1.39e-17` |
| Architectural guarantee | Spatial angular torque balance sum_i (p_i x F_i + R_i tau_i) = 0 | `5.12e-17` |
| Architectural guarantee | Identical-body S_N permutation | `9.71e-17` |
| Numerically verified | Central FD force check F == -dU/dp | `1.40e-10` |
| Numerically verified | Lie-group central FD body torque check | `9.35e-11` |

> **Note:** Body-frame torque tau_i is left-trivialized, so under spatial rotation R_i -> g R_i, tau_i is invariant while spatial torque R_i tau_i rotates as g(R_i tau_i).
> **Note:** Under fixed uniform gravity g, the surviving spatial symmetry subgroup of (F, tau) is SO(2)_{g_hat} |x R^3 (all 3D translations plus rotations about g_hat), not merely SO(2); vertical translation shifts U by -M g.t.

## BrauerRigidBody (chiral SO3, fixed gravity g) — `PASS`

| Category | Property | Max Error |
|---|---|---:|
| Architectural guarantee | Joint SE(3) equivariance (U, F, body tau) | `2.78e-16` |
| Architectural guarantee | Improper O(3) chirality check (det=-1) | `4.64e-03` |
| Architectural guarantee | Fixed-g SO(2) rotation equivariance (about g_hat) | `2.22e-16` |
| Architectural guarantee | Fixed-g T(3) translation equivariance (F, tau) | `2.43e-17` |
| Architectural guarantee | Tilted rotation breaks fixed-g symmetry | `4.84e-03` |
| Architectural guarantee | Identical-body S_N permutation | `1.11e-16` |
| Numerically verified | Central FD force check F == -dU/dp | `1.57e-10` |
| Numerically verified | Lie-group central FD body torque check | `1.24e-10` |

> **Note:** Body-frame torque tau_i is left-trivialized, so under spatial rotation R_i -> g R_i, tau_i is invariant while spatial torque R_i tau_i rotates as g(R_i tau_i).
> **Note:** Under fixed uniform gravity g, the surviving spatial symmetry subgroup of (F, tau) is SO(2)_{g_hat} |x R^3 (all 3D translations plus rotations about g_hat), not merely SO(2); vertical translation shifts U by -M g.t.
