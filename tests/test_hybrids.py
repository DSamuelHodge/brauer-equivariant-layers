"""Tests for BrauerSympGNN, BrauerSympNetHybrid, and implicit midpoint integrator (Phase 3)."""

import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(_ROOT / "examples"))

from baselines.hybrids import (
    BrauerSympGNN,
    BrauerSympNetHybrid,
    implicit_midpoint_rollout,
)
from baselines.symplectic import jacobian_symplecticity_error
from brauer_equivariant import apply_group_action, sample_group_element, symplectic_form


def test_brauer_sympgnn_simultaneous_sn_and_sp_equivariance() -> None:
    torch.manual_seed(0)
    omega = symplectic_form(4, dtype=torch.float64)
    model = BrauerSympGNN(node_dim=4, omega=omega, hidden=16).double()

    gen = torch.Generator().manual_seed(42)
    z = torch.randn(3, 5, 4, generator=gen, dtype=torch.float64)

    # 1. Exact global Sp(4) equivariance
    g_sp = sample_group_element("Sp", 4, generator=gen, dtype=torch.float64)
    lhs_sp = model(apply_group_action(g_sp, z, k=1))
    rhs_sp = apply_group_action(g_sp, model(z), k=1)
    torch.testing.assert_close(lhs_sp, rhs_sp, atol=1e-10, rtol=1e-10)

    # 2. Exact S_5 particle permutation equivariance
    perm = torch.randperm(5, generator=gen)
    lhs_sn = model(z[:, perm, :])
    rhs_sn = model(z)[:, perm, :]
    torch.testing.assert_close(lhs_sn, rhs_sn, atol=1e-10, rtol=1e-10)

    # 3. Not O(4)-equivariant
    g_o = sample_group_element("O", 4, generator=gen, dtype=torch.float64, with_det=-1)
    diff_o = (model(apply_group_action(g_o, z, k=1)) - apply_group_action(g_o, model(z), k=1)).abs().max()
    assert diff_o > 1e-2


def test_implicit_midpoint_conserves_energy_and_symplecticity() -> None:
    # Exact quadratic Sp(4) coupled Hamiltonian: H = 0.5 * (z1^T Omega z2)^2
    omega = symplectic_form(4, dtype=torch.float64)
    omega_full = torch.block_diag(omega, omega)

    def rhs(z: torch.Tensor) -> torch.Tensor:
        z1, z2 = z[..., 0, :], z[..., 1, :]
        w12 = torch.einsum("...a,ab,...b->...", z1, omega, z2).unsqueeze(-1)
        return torch.stack((-w12 * z2, w12 * z1), dim=-2)

    def energy(z: torch.Tensor) -> torch.Tensor:
        z1, z2 = z[..., 0, :], z[..., 1, :]
        w12 = torch.einsum("...a,ab,...b->...", z1, omega, z2)
        return 0.5 * w12 * w12

    def quad_norm(z: torch.Tensor) -> torch.Tensor:
        return (z * z).sum(dim=(-2, -1))

    gen = torch.Generator().manual_seed(7)
    z0 = torch.randn(2, 2, 4, generator=gen, dtype=torch.float64)
    traj = implicit_midpoint_rollout(rhs, z0, dt=0.1, steps=500, max_iters=20, tol=1e-12)
    e_drift = (energy(traj) - energy(z0).unsqueeze(0)).abs().max().item()
    q_drift = (quad_norm(traj) - quad_norm(z0).unsqueeze(0)).abs().max().item()
    # Implicit midpoint preserves ALL quadratic invariants (||z||^2) to solver tolerance!
    assert q_drift < 1e-9, f"Expected exact quadratic conservation, got {q_drift}"
    assert e_drift < 1e-9, f"Expected tight energy conservation, got {e_drift}"

    # Verify BrauerSympNetHybrid preserves canonical symplecticity
    hyb = BrauerSympNetHybrid(node_dim=4, omega=omega, dt=0.05, hidden=12, midpoint_iters=12).double()
    s_err = jacobian_symplecticity_error(
        lambda x: hyb(x, create_graph=True), z0[:1], omega_full
    )
    assert s_err < 1e-5, f"Expected symplectic Jacobian error < 1e-5, got {s_err}"
