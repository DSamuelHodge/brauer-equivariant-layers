# Brauer Rigid-Body Robotics Benchmark v1 — Methodology

> **Scope:** Coupled asymmetric rigid bodies ($N = 4, 6$) on $(T^* SO(3) \times \mathbb{R}^6)^N$ with full SPD (non-diagonal) inertia tensors $I_i^b \in \mathrm{Sym}^+(3)$ and 2,000-step Lie–Poisson splitting rollouts. Articulated chains and MuJoCo inverse dynamics are intentionally deferred to `robotics_v2`.

---

## 1. Architectural Guarantees vs Numerically Verified Properties

| Property | Category | Basis / Stated Assumption | Verification |
|---|---|---|---|
| Joint $SE(3)$ equivariance on $(U, F, \tau_i^{\mathrm{body}})$ | **Architectural guarantee** (exact arithmetic) | Body-frame axes as rank-1 $v_i$, world-frame $I_i^w = R_i I_i^b R_i^T$ as rank-2 $X_i$, relative displacements $p_j - p_i$ | `audit_rigid_body` in `float64` (`atol=1e-11`) |
| Proper $SO(3)$ chirality ($\det g = -1$ sensitivity) | **Architectural guarantee** (exact arithmetic) | `chiral=True` adds pseudoscalar triple product $(v_0 \times v_1) \cdot u$ | `float64` (`o3_diff > 1e-6`) |
| $T(3)$ translation invariance (gravity-free) | **Architectural guarantee** (exact arithmetic) | Edge vectors depend only on $p_j - p_i$ | `float64` (`atol=1e-11`) |
| Surviving spatial subgroup under fixed uniform gravity $\mathbf{g}$ | **Architectural guarantee** (exact arithmetic) | See §2 below: $SO(2)_{\hat{\mathbf{g}}} \ltimes \mathbb{R}^3$ (not merely $SO(2)$!) | `float64` (`so2 <= 1e-11`, `T(3) <= 1e-11`, tilt broken) |
| Identical-body $S_N$ permutation equivariance | **Architectural guarantee** (exact arithmetic) | Shared weights + symmetric aggregation over bodies and unordered pairs | `float64` (`atol=1e-11`) |
| Net force $\sum_i F_i = 0$ & spatial torque balance $\sum_i (p_i \times F_i + R_i \tau_i) = 0$ | **Architectural guarantee** (exact arithmetic) | Left-trivialized differentiation of $SE(3)$-invariant $U$ | `float64` (`atol=1e-11`) |
| $SO(3)$ manifold constraint ($R_i \in SO(3)$) | **Architectural guarantee** (Lie–Poisson splitting) | Elementary rotations $\tilde{R} \leftarrow \tilde{R} S_k$ in principal frame | `float64` 2,000-step rollout (`orth/det <= 1e-11`) |
| Free-rotor body Casimir $\|\pi_i\|_2^2$ ($\tau_i = 0$) | **Architectural guarantee** (Lie–Poisson splitting) | $\tilde{\pi} \leftarrow S_k^T \tilde{\pi}$ preserves $\|\tilde{\pi}\|_2^2$ identically (in coupled motion $\tau_i \ne 0$ transfers angular momentum between bodies while conserving total spatial $L$) | `float64` 2,000-step free-rotor check (`<= 1e-11`) |
| Total linear $P$ & spatial angular momentum $L$ (coupled, gravity-free) | **Architectural guarantee** (Noether + Lie–Poisson) | Exact $SE(3)$-invariant potential + structure-preserving splitting | `float64` 2,000-step coupled rollout (`<= 1e-11`) |
| Central FD parity for $F$ and Lie-group body torque $\tau_i$ | **Numerically verified** | Exact factor-of-2 differential $\tau_i = -\mathrm{vee}(M_i - M_i^T)$ | `float64` (`<= 1e-7`) |

---

## 2. Surviving Spatial Subgroup Under Fixed Uniform Gravity $\mathbf{g}$

When uniform gravity $\mathbf{g} \in \mathbb{R}^3$ is fixed in world coordinates ($\hat{\mathbf{g}} = \mathbf{g} / \|\mathbf{g}\|_2$):

- **Joint symmetry:** $(p, R, \mathbf{g}) \mapsto (g p + t, g R, g \mathbf{g})$ remains a full **$SE(3)$** symmetry of $(U, F, \tau)$.
- **Fixed-$\mathbf{g}$ surviving spatial subgroup:** The surviving subgroup acting on $(p, R)$ alone is **$SO(2)_{\hat{\mathbf{g}}} \ltimes \mathbb{R}^3$** (equivalently $SE(2)_{\hat{\mathbf{g}}} \times \mathbb{R}_{\hat{\mathbf{g}}}$) — **all 3D translations $T(3) = \mathbb{R}^3$ plus proper rotations $SO(2)$ about $\hat{\mathbf{g}}$**, NOT merely $SO(2)$:
  - Horizontal translations ($t \perp \hat{\mathbf{g}}$) leave $(U, F, \tau)$ strictly invariant.
  - Vertical translations ($t \parallel \hat{\mathbf{g}}$) leave $(F, \tau)$ strictly invariant (for the physical gravity term $U_g = -\sum_i m_i \mathbf{g} \cdot p_i$, $U$ shifts by the constant $-M \mathbf{g} \cdot t$; the translation-invariant learned residual `BrauerRigidBodyPotential` leaves $U$ invariant too).
  - Rotations about any axis not parallel to $\hat{\mathbf{g}}$ break the fixed-$\mathbf{g}$ symmetry.
  - Improper reflections are broken for chiral bodies (`chiral=True`).

---

## 3. Known Failure Modes

- **Euler integration (not used here):** Violates $R_i^T R_i = I$, drifts off $\det R_i = 1$, and violates Casimir $\|\pi_i\|_2^2$ conservation immediately.
- **`PlainRigidBodyMLP`:** Breaks $SE(3)$, linear momentum, and spatial angular momentum conservation even when integrated with `LiePoissonSplittingIntegrator` (which preserves only $SO(3)$ and body Casimirs by itself — cleanly separating **integrator structure** from **potential symmetry**!).
- **Missing factor of 2 in torque autograd:** Differentiating $U(R \exp(\epsilon \hat{e}_a))$ yields $\mathrm{tr}(M^T \hat{e}_a) = M_{jk} - M_{kj} = 2\,\mathrm{skew}(M)_{jk}$; `energy_force_torque` uses exact `-so3_vee(M - M^T)`.
