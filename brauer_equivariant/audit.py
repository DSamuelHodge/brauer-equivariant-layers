"""Domain-agnostic float64 guarantee & numerical verification harness.

Strictly separates:
  - **Architectural guarantees** (exact-arithmetic consequences of the construction,
    verified in IEEE-754 ``float64`` against explicit tolerances).
  - **Numerically verified properties** (finite-difference derivatives, parity,
    integrator conservation, etc.).
  - **Empirical predictive performance** (tracked separately in benchmark summaries).
"""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn

from .groups import sample_group_element
from .physical import so3_exp


def _default_periodic_tolerances() -> dict[str, float]:
    return {
        "o3_energy_atol": 1e-11,
        "o3_force_atol": 1e-11,
        "o3_stress_atol": 1e-11,
        "translation_energy_atol": 1e-11,
        "translation_force_atol": 1e-11,
        "translation_stress_atol": 1e-11,
        "wrap_energy_atol": 1e-11,
        "wrap_force_atol": 1e-11,
        "wrap_stress_atol": 1e-11,
        "gl3z_energy_atol": 1e-11,
        "gl3z_force_atol": 1e-11,
        "gl3z_stress_atol": 1e-11,
        "supercell_energy_per_atom_atol": 1e-11,
        "supercell_force_atol": 1e-11,
        "supercell_stress_atol": 1e-11,
        "permutation_energy_atol": 1e-11,
        "permutation_force_atol": 1e-11,
        "permutation_stress_atol": 1e-11,
        "total_force_conservation_atol": 1e-11,
        "stress_symmetry_atol": 1e-12,
        "central_fd_force_atol": 1e-7,
        "central_fd_stress_atol": 1e-6,
        "central_fd_eps": 1e-6,
        "chiral_reflection_min_energy_diff": 1e-6,
    }


def _replicate_supercell(
    R: torch.Tensor,
    cell: torch.Tensor,
    z: torch.Tensor,
    reps: tuple[int, int, int] = (2, 2, 2),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replicate periodic configuration ``(R, cell, z)`` into a ``rx x ry x rz`` supercell."""
    rx, ry, rz = reps
    b_size, n_atoms, _ = R.shape
    shifts_i = torch.stack(
        torch.meshgrid(
            torch.arange(rx, device=R.device, dtype=R.dtype),
            torch.arange(ry, device=R.device, dtype=R.dtype),
            torch.arange(rz, device=R.device, dtype=R.dtype),
            indexing="ij",
        ),
        dim=-1,
    ).reshape(-1, 3)  # (K, 3)
    k = shifts_i.shape[0]
    shift_cart = torch.einsum("kc,bcd->bkd", shifts_i, cell)  # (B, K, 3)
    R_sup = (R.unsqueeze(1) + shift_cart.unsqueeze(2)).reshape(b_size, k * n_atoms, 3)
    scale = torch.tensor([rx, ry, rz], dtype=cell.dtype, device=cell.device).view(1, 3, 1)
    cell_sup = cell * scale
    z_sup = z.repeat(k)
    return R_sup, cell_sup, z_sup


def audit_periodic_crystal(
    model_ctor: Callable[[torch.Tensor], nn.Module],
    R: torch.Tensor,
    cell: torch.Tensor,
    z: torch.Tensor,
    *,
    perm: torch.Tensor | None = None,
    expect_chiral: bool = False,
    tolerances: dict[str, float] | None = None,
    supercell_reps: tuple[int, int, int] = (2, 2, 2),
    seed: int = 101,
) -> dict[str, Any]:
    """Run exact ``float64`` periodic-crystal guarantee & FD verification audit.

    Explicit periodic physics note: global rigid-body torque ``sum_i R_i x F_i`` is
    NOT conserved under periodic cell wrapping. The conserved/invariant properties
    checked here are rotational invariance of ``E(R g^T, cell g^T)``, zero net force
    ``sum_i F_i = 0``, symmetric Cauchy stress ``sigma = sigma^T``, ``GL_3(Z)`` basis
    invariance, periodic wrapping invariance, and supercell extensivity.
    """
    tols = dict(_default_periodic_tolerances())
    if tolerances:
        tols.update(tolerances)

    R64 = R.detach().to(torch.float64)
    L64 = cell.detach().to(torch.float64)
    b_size, n_atoms, _ = R64.shape
    device = R64.device

    model = model_ctor(z).to(device=device, dtype=torch.float64)
    model.eval()

    E0, F0, S0 = model(R64, L64, create_graph=False)

    # Global SO(3) and improper O(3) (row vectors transform as v -> v g^T)
    gen = torch.Generator().manual_seed(seed)
    g_so3 = sample_group_element("SO", 3, generator=gen, dtype=torch.float64).to(device)
    g_ref = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64, device=device))
    g_o3 = g_ref @ g_so3

    R_so = torch.matmul(R64, g_so3.T)
    L_so = torch.matmul(L64, g_so3.T)
    E_so, F_so, S_so = model(R_so, L_so, create_graph=False)
    so3_e = float((E_so - E0).abs().max().item())
    so3_f = float((F_so - torch.matmul(F0, g_so3.T)).abs().max().item())
    so3_s = float((S_so - g_so3 @ S0 @ g_so3.T).abs().max().item())

    R_o3 = torch.matmul(R64, g_o3.T)
    L_o3 = torch.matmul(L64, g_o3.T)
    E_o3, F_o3, S_o3 = model(R_o3, L_o3, create_graph=False)
    o3_e = float((E_o3 - E0).abs().max().item())
    o3_f = float((F_o3 - torch.matmul(F0, g_o3.T)).abs().max().item())
    o3_s = float((S_o3 - g_o3 @ S0 @ g_o3.T).abs().max().item())

    # Translation T(3)
    t_gen = torch.Generator().manual_seed(seed + 1)
    t_shift = torch.randn((b_size, 1, 3), generator=t_gen, dtype=torch.float64).to(device) * 7.3
    E_t, F_t, S_t = model(R64 + t_shift, L64, create_graph=False)
    t3_e = float((E_t - E0).abs().max().item())
    t3_f = float((F_t - F0).abs().max().item())
    t3_s = float((S_t - S0).abs().max().item())

    # Periodic wrapping f_i -> f_i + n_i (n_i in Z^3)
    n_int = torch.randint(-3, 4, (b_size, n_atoms, 3), generator=t_gen, dtype=torch.long).to(device).to(torch.float64)
    R_wrap = R64 + torch.matmul(n_int, L64)
    E_w, F_w, S_w = model(R_wrap, L64, create_graph=False)
    wrap_e = float((E_w - E0).abs().max().item())
    wrap_f = float((F_w - F0).abs().max().item())
    wrap_s = float((S_w - S0).abs().max().item())

    # Unimodular GL_3(Z) lattice-basis change: L' = U L (det U = +1, non-trivial shear)
    U = torch.tensor(
        [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
        device=device,
    )
    assert abs(abs(float(torch.det(U).item())) - 1.0) < 1e-12
    L_gl = torch.matmul(U, L64)
    E_gl, F_gl, S_gl = model(R64, L_gl, create_graph=False)
    gl_e = float((E_gl - E0).abs().max().item())
    gl_f = float((F_gl - F0).abs().max().item())
    gl_s = float((S_gl - S0).abs().max().item())

    # Supercell extensivity (rx x ry x rz)
    K = supercell_reps[0] * supercell_reps[1] * supercell_reps[2]
    R_sup, L_sup, z_sup = _replicate_supercell(R64, L64, z, supercell_reps)
    sup_model = model_ctor(z_sup).to(device=device, dtype=torch.float64)
    sup_model.load_state_dict(model.state_dict())
    sup_model.eval()
    E_sup, F_sup, S_sup = sup_model(R_sup, L_sup, create_graph=False)
    sup_e = float((E_sup / K - E0).abs().max().item()) / max(1, n_atoms)
    sup_f = float((F_sup.view(b_size, K, n_atoms, 3) - F0.unsqueeze(1)).abs().max().item())
    sup_s = float((S_sup - S0).abs().max().item())

    # Species-aware S_N permutation
    if perm is None:
        perm = torch.arange(n_atoms, dtype=torch.long, device=device)
    assert torch.equal(z[perm], z), "perm must preserve atomic species"
    E_p, F_p, S_p = model(R64[:, perm, :], L64, create_graph=False)
    sn_e = float((E_p - E0).abs().max().item())
    sn_f = float((F_p - F0[:, perm, :]).abs().max().item())
    sn_s = float((S_p - S0).abs().max().item())

    # Conservation / symmetry of outputs
    sum_f = float(F0.sum(dim=1).abs().max().item())
    stress_asym = float((S0 - S0.transpose(-1, -2)).abs().max().item())

    # Central finite-difference check for forces and stress
    eps = float(tols["central_fd_eps"])
    fd_f = 0.0
    for i in sorted({0, n_atoms // 2, n_atoms - 1}):
        for a in range(3):
            Rp = R64.clone()
            Rm = R64.clone()
            Rp[:, i, a] += eps
            Rm[:, i, a] -= eps
            fd = -(model.energy(Rp, L64) - model.energy(Rm, L64)) / (2.0 * eps)
            fd_f = max(fd_f, float((fd - F0[:, i, a]).abs().max().item()))

    vol = torch.det(L64).abs().clamp(min=1e-18)
    eye = torch.eye(3, dtype=torch.float64, device=device).unsqueeze(0).expand(b_size, 3, 3)
    fd_s = 0.0
    for a in range(3):
        for c in range(a, 3):
            dp = torch.zeros((b_size, 3, 3), dtype=torch.float64, device=device)
            dp[:, a, c] = 0.5 * eps if a != c else eps
            dp[:, c, a] = 0.5 * eps if a != c else eps
            Ep = model.energy(torch.matmul(R64, eye + dp), torch.matmul(L64, eye + dp))
            Em = model.energy(torch.matmul(R64, eye - dp), torch.matmul(L64, eye - dp))
            # dE/deps_{ac} for symmetric perturbation (off-diagonal enters twice in sum_ij S_ij eps_ij)
            fd_val = (Ep - Em) / (2.0 * eps * vol)
            target = (S0[:, a, c] + S0[:, c, a]) * 0.5 if a != c else S0[:, a, a]
            fd_s = max(fd_s, float((fd_val - target).abs().max().item()))

    o3_ok = (
        (o3_e > tols["chiral_reflection_min_energy_diff"])
        if expect_chiral
        else (
            o3_e <= tols["o3_energy_atol"]
            and o3_f <= tols["o3_force_atol"]
            and o3_s <= tols["o3_stress_atol"]
        )
    )
    passed = (
        so3_e <= tols["o3_energy_atol"]
        and so3_f <= tols["o3_force_atol"]
        and so3_s <= tols["o3_stress_atol"]
        and o3_ok
        and t3_e <= tols["translation_energy_atol"]
        and t3_f <= tols["translation_force_atol"]
        and t3_s <= tols["translation_stress_atol"]
        and wrap_e <= tols["wrap_energy_atol"]
        and wrap_f <= tols["wrap_force_atol"]
        and wrap_s <= tols["wrap_stress_atol"]
        and gl_e <= tols["gl3z_energy_atol"]
        and gl_f <= tols["gl3z_force_atol"]
        and gl_s <= tols["gl3z_stress_atol"]
        and sup_e <= tols["supercell_energy_per_atom_atol"]
        and sup_f <= tols["supercell_force_atol"]
        and sup_s <= tols["supercell_stress_atol"]
        and sn_e <= tols["permutation_energy_atol"]
        and sn_f <= tols["permutation_force_atol"]
        and sn_s <= tols["permutation_stress_atol"]
        and sum_f <= tols["total_force_conservation_atol"]
        and stress_asym <= tols["stress_symmetry_atol"]
        and fd_f <= tols["central_fd_force_atol"]
        and fd_s <= tols["central_fd_stress_atol"]
    )

    return {
        "passed": bool(passed),
        "expect_chiral": bool(expect_chiral),
        "architectural_guarantees": [
            {"property": "SO(3) equivariance (E, F, stress)", "max_err": max(so3_e, so3_f, so3_s), "details": {"E": so3_e, "F": so3_f, "stress": so3_s}},
            {"property": "O(3) improper reflection (E, F, stress)", "max_err": max(o3_e, o3_f, o3_s), "details": {"E": o3_e, "F": o3_f, "stress": o3_s, "chiral": expect_chiral}},
            {"property": "T(3) translation invariance", "max_err": max(t3_e, t3_f, t3_s), "details": {"E": t3_e, "F": t3_f, "stress": t3_s}},
            {"property": "PBC wrapping f_i -> f_i + n_i", "max_err": max(wrap_e, wrap_f, wrap_s), "details": {"E": wrap_e, "F": wrap_f, "stress": wrap_s}},
            {"property": "GL_3(Z) unimodular basis invariance", "max_err": max(gl_e, gl_f, gl_s), "details": {"E": gl_e, "F": gl_f, "stress": gl_s}},
            {"property": f"Supercell {supercell_reps[0]}x{supercell_reps[1]}x{supercell_reps[2]} extensivity", "max_err": max(sup_e, sup_f, sup_s), "details": {"E_per_atom": sup_e, "F": sup_f, "stress": sup_s}},
            {"property": "Species-aware S_N permutation", "max_err": max(sn_e, sn_f, sn_s), "details": {"E": sn_e, "F": sn_f, "stress": sn_s}},
            {"property": "Net force conservation sum_i F_i = 0", "max_err": sum_f},
            {"property": "Cauchy stress symmetry sigma = sigma^T", "max_err": stress_asym},
        ],
        "numerically_verified": [
            {"property": "Central FD force check F == -dE/dR", "max_err": fd_f, "atol": tols["central_fd_force_atol"]},
            {"property": "Central FD stress check sigma == (1/vol) dE/deps", "max_err": fd_s, "atol": tols["central_fd_stress_atol"]},
        ],
        "notes": [
            "Global rigid-body torque sum_i R_i x F_i is NOT conserved under periodic wrapping; rotational invariance of E(Rg^T, Lg^T), sum_i F_i = 0, and sigma = sigma^T replace it in PBC.",
        ],
        "tolerances": tols,
    }


def _default_rigid_body_tolerances() -> dict[str, float]:
    return {
        "se3_energy_atol": 1e-11,
        "se3_force_atol": 1e-11,
        "se3_torque_atol": 1e-11,
        "translation_energy_atol": 1e-11,
        "translation_force_atol": 1e-11,
        "translation_torque_atol": 1e-11,
        "permutation_energy_atol": 1e-11,
        "permutation_force_atol": 1e-11,
        "permutation_torque_atol": 1e-11,
        "total_force_conservation_atol": 1e-11,
        "total_spatial_torque_conservation_atol": 1e-11,
        "central_fd_force_atol": 1e-7,
        "central_fd_torque_atol": 1e-7,
        "central_fd_eps": 1e-6,
        "chiral_reflection_min_diff": 1e-6,
        "gravity_so2_atol": 1e-11,
        "gravity_tilt_min_diff": 1e-5,
    }


def audit_rigid_body(
    model: nn.Module,
    p: torch.Tensor,
    R_body: torch.Tensor,
    I_body: torch.Tensor,
    *,
    gravity: torch.Tensor | None = None,
    perm: torch.Tensor | None = None,
    expect_chiral: bool = True,
    tolerances: dict[str, float] | None = None,
    seed: int = 103,
) -> dict[str, Any]:
    """Run exact ``float64`` rigid-body ``SE(3)`` guarantee & Lie-group FD audit.

    When ``gravity`` is supplied, distinguishes:
      - **Joint ``SE(3)``**: rotating ``(p, R_body, gravity)`` simultaneously.
      - **Surviving fixed-``g`` spatial subgroup ``SO(2) |x R^3``**: rotations about
        ``g_hat`` leave ``(U, F, tau)`` invariant, horizontal translations leave
        ``(U, F, tau)`` invariant, and vertical translations shift ``U`` by a constant
        ``-M g.t`` while leaving ``(F, tau)`` invariant (and tilted rotations break ``U``).
    """
    tols = dict(_default_rigid_body_tolerances())
    if tolerances:
        tols.update(tolerances)

    p64 = p.detach().to(torch.float64)
    R64 = R_body.detach().to(torch.float64)
    I64 = I_body.detach().to(torch.float64)
    g64 = gravity.detach().to(torch.float64) if gravity is not None else None
    b_size, n_bodies, _ = p64.shape
    device = p64.device

    model = model.to(device=device, dtype=torch.float64)
    model.eval()

    def _call(pi, Ri, gi=g64, cg=False):
        if gi is not None:
            return model(pi, Ri, I64, gravity=gi, create_graph=cg)
        return model(pi, Ri, I64, create_graph=cg)

    def _energy(pi, Ri, gi=g64):
        if gi is not None:
            return model.energy(pi, Ri, I64, gravity=gi)
        return model.energy(pi, Ri, I64)

    U0, F0, T0 = _call(p64, R64)

    gen = torch.Generator().manual_seed(seed)
    g_so3 = sample_group_element("SO", 3, generator=gen, dtype=torch.float64).to(device)
    t_shift = torch.randn((b_size, 1, 3), generator=gen, dtype=torch.float64).to(device) * 5.0

    # Joint SE(3) rotation + translation (body-frame torque tau_i is LEFT-trivialized, so
    # under spatial rotation R_i -> g R_i, body-frame tau_i is INVARIANT while spatial R_i tau_i rotates!)
    p_se3 = torch.einsum("ij,bnj->bni", g_so3, p64) + t_shift
    R_se3 = torch.einsum("ij,bnjk->bnik", g_so3, R64)
    g_rot = torch.einsum("ij,bj->bi", g_so3, g64) if g64 is not None else None
    U_s, F_s, T_s = _call(p_se3, R_se3, g_rot)
    se3_u = float((U_s - U0).abs().max().item())
    se3_f = float((F_s - torch.einsum("ij,bnj->bni", g_so3, F0)).abs().max().item())
    se3_t = float((T_s - T0).abs().max().item())  # body-frame tau is invariant under spatial SO(3)

    # Pure translation T(3)
    U_t, F_t, T_t = _call(p64 + t_shift, R64)
    t3_u = float((U_t - U0).abs().max().item())
    t3_f = float((F_t - F0).abs().max().item())
    t3_t = float((T_t - T0).abs().max().item())

    # Improper reflection O(3) parity probe (det = -1; tests chirality of SO(3) model)
    # Note: reflects positions p -> P p and frame column-vectors R -> P R (det = -1)
    P_ref = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64, device=device))
    U_o3, F_o3, T_o3 = _call(
        torch.einsum("ij,bnj->bni", P_ref, p64),
        torch.einsum("ij,bnjk->bnik", P_ref, R64),
        torch.einsum("ij,bj->bi", P_ref, g64) if g64 is not None else None,
    )
    o3_diff = float(
        max(
            (U_o3 - U0).abs().max().item(),
            (F_o3 - torch.einsum("ij,bnj->bni", P_ref, F0)).abs().max().item(),
            (T_o3 - T0).abs().max().item(),
        )
    )

    # Identical-body S_N permutation (only if inertia matches along perm)
    sn_u = sn_f = sn_t = 0.0
    if perm is not None:
        assert torch.allclose(I64[:, perm], I64, atol=1e-12), "perm must preserve body inertia tensors"
        U_p, F_p, T_p = _call(p64[:, perm, :], R64[:, perm, :, :])
        sn_u = float((U_p - U0).abs().max().item())
        sn_f = float((F_p - F0[:, perm, :]).abs().max().item())
        sn_t = float((T_p - T0[:, perm, :]).abs().max().item())

    # Noether conservation (for free/isolated SE(3) system without external gravity)
    sum_f = float(F0.sum(dim=1).abs().max().item())
    spatial_tau = torch.matmul(R64, T0.unsqueeze(-1)).squeeze(-1)
    sum_tau_sp = float((torch.linalg.cross(p64, F0, dim=-1) + spatial_tau).sum(dim=1).abs().max().item())

    # Central finite-difference check for forces and Lie-group body torques
    eps = float(tols["central_fd_eps"])
    fd_f = 0.0
    fd_t = 0.0
    eye3 = torch.eye(3, dtype=torch.float64, device=device)
    for i in sorted({0, n_bodies - 1}):
        for a in range(3):
            pp = p64.clone()
            pm = p64.clone()
            pp[:, i, a] += eps
            pm[:, i, a] -= eps
            val_f = -(_energy(pp, R64) - _energy(pm, R64)) / (2.0 * eps)
            fd_f = max(fd_f, float((val_f - F0[:, i, a]).abs().max().item()))

            dR_p = so3_exp(eye3[a] * eps)
            dR_m = so3_exp(-eye3[a] * eps)
            Rp = R64.clone()
            Rm = R64.clone()
            Rp[:, i] = torch.matmul(R64[:, i], dR_p)
            Rm[:, i] = torch.matmul(R64[:, i], dR_m)
            val_t = -(_energy(p64, Rp) - _energy(p64, Rm)) / (2.0 * eps)
            fd_t = max(fd_t, float((val_t - T0[:, i, a]).abs().max().item()))

    guarantees: list[dict[str, Any]] = [
        {"property": "Joint SE(3) equivariance (U, F, body tau)", "max_err": max(se3_u, se3_f, se3_t), "details": {"U": se3_u, "F": se3_f, "tau_body": se3_t}},
        {"property": "Improper O(3) chirality check (det=-1)", "max_err": o3_diff, "details": {"expect_chiral": expect_chiral}},
    ]
    so2_err = 0.0
    tilt_diff = 0.0
    if g64 is None:
        guarantees.extend([
            {"property": "T(3) translation invariance", "max_err": max(t3_u, t3_f, t3_t), "details": {"U": t3_u, "F": t3_f, "tau_body": t3_t}},
            {"property": "Net linear force conservation sum_i F_i = 0", "max_err": sum_f},
            {"property": "Spatial angular torque balance sum_i (p_i x F_i + R_i tau_i) = 0", "max_err": sum_tau_sp},
        ])
    else:
        # Surviving spatial subgroup under fixed uniform gravity g: SO(2)_{g_hat} |x R^3
        g_hat = g64[0] / torch.linalg.norm(g64[0]).clamp(min=1e-12)
        g_so2 = so3_exp(g_hat * 0.73)
        U_z, F_z, T_z = _call(
            torch.einsum("ij,bnj->bni", g_so2, p64),
            torch.einsum("ij,bnjk->bnik", g_so2, R64),
            g64,
        )
        so2_err = float(
            max(
                (U_z - U0).abs().max().item(),
                (F_z - torch.einsum("ij,bnj->bni", g_so2, F0)).abs().max().item(),
                (T_z - T0).abs().max().item(),
            )
        )
        # Tilted axis breaks fixed-g SO(2) symmetry
        axis_perp = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64, device=device)
        if abs(float(torch.dot(axis_perp, g_hat).item())) > 0.9:
            axis_perp = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64, device=device)
        g_tilt = so3_exp(axis_perp * 0.85)
        U_tilt, _, _ = _call(
            torch.einsum("ij,bnj->bni", g_tilt, p64),
            torch.einsum("ij,bnjk->bnik", g_tilt, R64),
            g64,
        )
        tilt_diff = float((U_tilt - U0).abs().max().item())
        guarantees.extend([
            {"property": "Fixed-g SO(2) rotation equivariance (about g_hat)", "max_err": so2_err},
            {"property": "Fixed-g T(3) translation equivariance (F, tau)", "max_err": max(t3_f, t3_t), "details": {"U_shift": t3_u, "F": t3_f, "tau_body": t3_t}},
            {"property": "Tilted rotation breaks fixed-g symmetry", "max_err": tilt_diff},
        ])
    if perm is not None:
        guarantees.append(
            {"property": "Identical-body S_N permutation", "max_err": max(sn_u, sn_f, sn_t), "details": {"U": sn_u, "F": sn_f, "tau_body": sn_t}}
        )

    chiral_ok = (o3_diff > tols["chiral_reflection_min_diff"]) if expect_chiral else (o3_diff <= tols["se3_energy_atol"])
    grav_ok = True
    if g64 is not None:
        grav_ok = (
            so2_err <= tols["gravity_so2_atol"]
            and t3_f <= tols["translation_force_atol"]
            and t3_t <= tols["translation_torque_atol"]
            and tilt_diff > tols["gravity_tilt_min_diff"]
        )
    else:
        grav_ok = (
            t3_u <= tols["translation_energy_atol"]
            and t3_f <= tols["translation_force_atol"]
            and t3_t <= tols["translation_torque_atol"]
            and sum_f <= tols["total_force_conservation_atol"]
            and sum_tau_sp <= tols["total_spatial_torque_conservation_atol"]
        )

    passed = (
        se3_u <= tols["se3_energy_atol"]
        and se3_f <= tols["se3_force_atol"]
        and se3_t <= tols["se3_torque_atol"]
        and chiral_ok
        and grav_ok
        and sn_u <= tols["permutation_energy_atol"]
        and sn_f <= tols["permutation_force_atol"]
        and sn_t <= tols["permutation_torque_atol"]
        and fd_f <= tols["central_fd_force_atol"]
        and fd_t <= tols["central_fd_torque_atol"]
    )

    return {
        "passed": bool(passed),
        "expect_chiral": bool(expect_chiral),
        "with_gravity": g64 is not None,
        "architectural_guarantees": guarantees,
        "numerically_verified": [
            {"property": "Central FD force check F == -dU/dp", "max_err": fd_f, "atol": tols["central_fd_force_atol"]},
            {"property": "Lie-group central FD body torque check", "max_err": fd_t, "atol": tols["central_fd_torque_atol"]},
        ],
        "notes": [
            "Body-frame torque tau_i is left-trivialized, so under spatial rotation R_i -> g R_i, tau_i is invariant while spatial torque R_i tau_i rotates as g(R_i tau_i).",
            "Under fixed uniform gravity g, the surviving spatial symmetry subgroup of (F, tau) is SO(2)_{g_hat} |x R^3 (all 3D translations plus rotations about g_hat), not merely SO(2); vertical translation shifts U by -M g.t.",
        ],
        "tolerances": tols,
    }


def format_audit_markdown(title: str, reports: dict[str, dict[str, Any]]) -> str:
    """Render audit reports into deterministic Markdown tables."""
    lines = [f"# {title}", ""]
    for name, rep in reports.items():
        status = "PASS" if rep.get("passed") else "FAIL"
        lines.append(f"## {name} — `{status}`")
        lines.append("")
        lines.append("| Category | Property | Max Error |")
        lines.append("|---|---|---:|")
        for item in rep.get("architectural_guarantees", []):
            lines.append(f"| Architectural guarantee | {item['property']} | `{item['max_err']:.2e}` |")
        for item in rep.get("numerically_verified", []):
            lines.append(f"| Numerically verified | {item['property']} | `{item['max_err']:.2e}` |")
        lines.append("")
        for note in rep.get("notes", []):
            lines.append(f"> **Note:** {note}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
