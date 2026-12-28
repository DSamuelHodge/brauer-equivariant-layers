# Brauer Periodic Materials Benchmark v1 — Methodology

> **Important scope label:** The frozen default dataset (`Stillinger-Weber (1985) Silicon`, `Si`, $Z=14$) is an **empirical interatomic potential** (exact 2-body + 3-body tetrahedral angular terms), **not** first-principles DFT validation. Optional external crystal `.npz` datasets can be supplied via `--data-npz` without automatic downloads.

---

## 1. Architectural Guarantees vs Numerically Verified Properties

| Property | Category | Basis / Stated Assumption | Verification |
|---|---|---|---|
| $O(3)$ equivariance on $(E, F, \sigma)$ (`R -> R g^T`, `L -> L g^T`, `sigma -> g sigma g^T`) | **Architectural guarantee** (exact arithmetic) | Shared `BrauerCartesianInteraction` + `BrauerInvariantReadout` + strain autograd | `audit_periodic_crystal` in `float64` (`atol=1e-11`) |
| $T(3)$ translation invariance | **Architectural guarantee** (exact arithmetic) | Edge vectors depend strictly on $R_j + S L - R_i$ | `float64` (`atol=1e-11`) |
| Periodic wrapping invariance ($f_i \mapsto f_i + \mathbf{n}_i$, $\mathbf{n}_i \in \mathbb{Z}^3$) | **Architectural guarantee** (exact arithmetic) | Reciprocal-lattice bounding box with unwrapped integer shift recovery | `float64` (`atol=1e-11`) |
| Unimodular $GL_3(\mathbb{Z})$ basis-change invariance ($L \mapsto U L$, $|\det U| = 1$) | **Architectural guarantee** (exact arithmetic) | Cartesian-sphere image search (never minimum-image convention) | `float64` (`atol=1e-11`) |
| Supercell extensivity (`2×2×2`: $E/K$, $F$, $\sigma$) | **Architectural guarantee** (exact arithmetic) | Intensive local node/pair contributions summed over periodic neighborhoods | `float64` (`atol=1e-11`) |
| Species-aware $S_N$ permutation equivariance | **Architectural guarantee** (exact arithmetic) | Species embeddings + symmetric aggregation over atoms and unordered pairs | `float64` (`atol=1e-11`) |
| Net force conservation ($\sum_i F_i = 0$) | **Architectural guarantee** (exact arithmetic) | Translation-invariant $E$ differentiated via $F = -\nabla_R E$ | `float64` (`atol=1e-11`) |
| Cauchy stress symmetry ($\sigma = \sigma^T$) | **Architectural guarantee** (exact arithmetic) | Differentiation w.r.t. symmetrized infinitesimal strain $\varepsilon_{\mathrm{sym}}$ | `float64` (`atol=1e-12`) |
| Central FD parity for $F$ and $\sigma$ | **Numerically verified** | Exact autograd through both `R` and `cell` (detached integer shifts only) | `float64`: `F <= 1e-7`, `stress <= 1e-6` |
| SW-Si empirical reference equilibrium | **Numerically verified** | Diamond-cubic Si ($a_0 = 5.43095\text{ \AA}$): cohesive energy $\approx -4.336\text{ eV/atom}$, zero forces | `tests/test_periodic_materials.py` |

> **Periodic physics caveat:** Unlike isolated molecules, global rigid-body torque $\sum_i R_i \times F_i$ is **not** conserved under periodic cell wrapping. Rotational invariance of $E(R g^T, L g^T)$, zero net force $\sum_i F_i = 0$, and symmetry of the Cauchy stress $\sigma = \sigma^T$ are the exact periodic conservation/symmetry statements.

---

## 2. Frozen Dataset, Units & Failure Modes

- **Default offline dataset (`config.json`):** Stillinger–Weber (1985) Silicon (`Z=14`), 8-atom diamond cubic conventional cell ($a_0 = 5.43095\text{ \AA}$, SW cutoff $r_c^{\mathrm{SW}} = 3.77118\text{ \AA}$), model cutoff $r_c = 4.2\text{ \AA}$.
- **Splits (`split_seed=2026`):** `n_train=120`, `n_test=40` (isotropic/uniaxial strain $\sigma=0.025$, triclinic shear $\sigma=0.015$, thermal rattling $0.08\text{ \AA}$); **`shear_gl3z_ood`** (`n=32`, stronger shear $\sigma=0.035$ + unimodular cell change $U = [[1,1,0],[0,1,1],[0,0,1]]$); **`supercell_2x2x2_ood`** (`n=8`, 64-atom cell).
- **Units:** `E-MAE` in `eV/atom`, `F-MAE` in `eV/Å`, `Stress-MAE` in `eV/Å^3`.
- **Known failure modes documented explicitly:**
  - `PlainPBCMLP` fails $O(3)$, $GL_3(\mathbb{Z})$, wrapping, and variable-atom `2×2×2` supercell extensivity by construction (reported as `N/A` for supercell transfer).
  - Naive minimum-image convention (not used here) fails on skewed triclinic cells and when $r_c > d_{\min}/2$.
  - Dynamic neighbor lists preclude static CUDA Graph capture until a separate fixed-capacity `max_edges` PR lands.
