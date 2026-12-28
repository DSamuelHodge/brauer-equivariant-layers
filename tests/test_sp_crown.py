"""Strict float64 unit tests for the Collective Sp(2m) Moment-Lattice crown suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(_ROOT / "examples"))

from baselines.hybrids import (
    BrauerAlgSympGNN,
    BrauerSympGNN,
    implicit_midpoint_rollout,
)
from baselines.symplectic import (
    HenonNet,
    PlainHNN,
    WindowSympGNN,
    jacobian_symplecticity_error,
    sample_sp_with_cond,
)
from bench_sp_crown import (
    local_moment_tensors,
    make_fast_ham_rhs,
    ring_window_edges,
    sp_lattice_hamiltonian,
    sp_lattice_rhs,
    sp_moment_map,
)
from brauer_equivariant import (
    SymplecticAlgebraicLayer,
    apply_group_action,
    symplectic_form,
)
from brauer_equivariant.layers import _apply_omega_right


def test_sample_sp_with_cond_exact() -> None:
    gen = torch.Generator().manual_seed(11)
    omega = symplectic_form(4, dtype=torch.float64)
    for target_k in (1.0, 2.0, 5.0, 10.0):
        g = sample_sp_with_cond(4, target_k, generator=gen, dtype=torch.float64)
        torch.testing.assert_close(g.T @ omega @ g, omega, atol=1e-10, rtol=1e-10)
        measured_k = torch.linalg.cond(g).item()
        assert abs(measured_k - target_k) < 1e-6, f"target={target_k}, got={measured_k}"


def test_collective_sp_lattice_invariants_analytic_rhs_and_noether() -> None:
    omega = symplectic_form(4, dtype=torch.float64)
    gen = torch.Generator().manual_seed(17)
    z = torch.randn(3, 8, 4, generator=gen, dtype=torch.float64) * 0.55

    # 1. Exact Sp(4) invariance (non-orthogonal kappa=5) and C_8 cyclic invariance
    h0 = sp_lattice_hamiltonian(z, window=4)
    g_sp = sample_sp_with_cond(4, 5.0, generator=gen, dtype=torch.float64)
    h_sp = sp_lattice_hamiltonian(apply_group_action(g_sp, z, k=1), window=4)
    torch.testing.assert_close(h_sp, h0, atol=1e-10, rtol=1e-10)

    h_shift = sp_lattice_hamiltonian(torch.roll(z, shifts=3, dims=1), window=4)
    torch.testing.assert_close(h_shift, h0, atol=1e-12, rtol=1e-12)

    # 2. Analytic RHS matches autograd.grad to < 1e-11 in float64
    zr = z.clone().requires_grad_(True)
    h_auto = sp_lattice_hamiltonian(zr, window=4)
    grad_auto = torch.autograd.grad(h_auto.sum(), zr)[0]
    rhs_auto = torch.einsum("ij,...nj->...ni", omega, grad_auto)
    rhs_ana = sp_lattice_rhs(z, omega, window=4)
    torch.testing.assert_close(rhs_ana, rhs_auto, atol=1e-11, rtol=1e-11)

    # 3. Implicit midpoint conserves H(z) and ALL 10 Noether Casimirs mu(z) = sum z_i z_i^T
    z0 = z[:2]
    traj = implicit_midpoint_rollout(
        lambda s: sp_lattice_rhs(s, omega, window=4),
        z0,
        dt=0.02,
        steps=400,
        max_iters=16,
        tol=1e-12,
    )
    h_init = sp_lattice_hamiltonian(z0, window=4)
    h_traj = sp_lattice_hamiltonian(traj, window=4)
    rel_e = ((h_traj - h_init.unsqueeze(0)).abs() / h_init.abs().unsqueeze(0)).max().item()
    assert rel_e < 3e-3, f"Expected tight bounded energy oscillation, got {rel_e}"

    mu0 = sp_moment_map(z0)
    mu_traj = sp_moment_map(traj)
    rel_c = (
        (mu_traj - mu0.unsqueeze(0)).norm(dim=(-2, -1))
        / mu0.norm(dim=(-2, -1)).unsqueeze(0)
    ).max().item()
    assert rel_c < 1e-9, f"Expected exact quadratic Noether Casimir conservation, got {rel_c}"


def test_w4_independence_of_i2_i4_and_cross_j() -> None:
    # Construct two rank-4 local moment windows with identical I2 but distinct I4
    # Via Williamson normal form: X = diag(nu1, nu1, nu2, nu2)
    z_a = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    # nu1=sqrt(1.6), nu2=sqrt(0.4) -> nu1^2 + nu2^2 = 2.0 == 1^2 + 1^2, but nu1^4 + nu2^4 = 2.72 != 2.0
    s1, s2 = (1.6) ** 0.25, (0.4) ** 0.25
    z_b = torch.tensor(
        [
            [s1, 0.0, 0.0, 0.0],
            [0.0, s1, 0.0, 0.0],
            [0.0, 0.0, s2, 0.0],
            [0.0, 0.0, 0.0, s2],
        ],
        dtype=torch.float64,
    )

    def _i2_i4(z: torch.Tensor) -> tuple[float, float]:
        x = local_moment_tensors(z.unsqueeze(0), window=4)[0, 0]
        a = _apply_omega_right(x, 4)
        a2 = a @ a
        a4 = a2 @ a2
        return float(-0.5 * a2.trace()), float(0.5 * a4.trace())

    i2_a, i4_a = _i2_i4(z_a)
    i2_b, i4_b = _i2_i4(z_b)
    assert abs(i2_a - i2_b) < 1e-12
    assert abs(i4_a - i4_b) > 0.5


def test_symplectic_algebraic_layer_ablation_flags() -> None:
    gen = torch.Generator().manual_seed(5)
    g = sample_sp_with_cond(4, 3.0, generator=gen, dtype=torch.float64)
    x = torch.randn(3, 2, 4, 4, generator=gen, dtype=torch.float64) * 0.4
    x = 0.5 * (x + x.transpose(-1, -2))

    for enable_q, even_only in ((True, False), (True, True), (False, True), (False, False)):
        layer = SymplecticAlgebraicLayer(
            n=4,
            in_channels=2,
            out_channels=2,
            max_trace_order=4,
            residual=False,
            enable_quadratic=enable_q,
            even_traces_only=even_only,
        ).double()
        if not enable_q:
            assert layer.proj_left is None and layer.proj_right is None
        gx = apply_group_action(g, x, k=2)
        torch.testing.assert_close(layer(gx), apply_group_action(g, layer(x), k=2), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("mode", ("full", "no_quad", "trace_r2", "no_alg"))
def test_brauer_alg_sympgnn_equivariance_and_fast_grad_parity(mode: str) -> None:
    torch.manual_seed(0)
    omega = symplectic_form(4, dtype=torch.float64)
    model = BrauerAlgSympGNN(
        node_dim=4, omega=omega, window=4, hidden_channels=2, mlp_hidden=16, mode=mode
    ).double().eval()

    gen = torch.Generator().manual_seed(23)
    z = torch.randn(2, 8, 4, generator=gen, dtype=torch.float64) * 0.5

    # 1. Exact global Sp(4) equivariance (non-orthogonal kappa=4)
    g_sp = sample_sp_with_cond(4, 4.0, generator=gen, dtype=torch.float64)
    torch.testing.assert_close(
        model(apply_group_action(g_sp, z, 1), create_graph=False),
        apply_group_action(g_sp, model(z, create_graph=False), 1),
        atol=1e-10,
        rtol=1e-10,
    )

    # 2. Exact C_8 cyclic shift equivariance
    torch.testing.assert_close(
        model(torch.roll(z, shifts=2, dims=1), create_graph=False),
        torch.roll(model(z, create_graph=False), shifts=2, dims=1),
        atol=1e-11,
        rtol=1e-11,
    )

    # 3. Hard float64 parity check with NONZERO bias_weight (catches trained-state regressions!)
    with torch.no_grad():
        if getattr(model.alg.linear, "bias_weight", None) is not None:
            model.alg.linear.bias_weight.normal_(0.0, 0.3)
        model.alg.gate_mlp[2].bias.normal_(0.0, 0.2)
    assert model._fast_sp22_ok, "Expected 0-indexed canonical Sp(4) (2,2) fast path to engage!"
    torch.testing.assert_close(model.fast_energy(z), model.energy(z), atol=1e-12, rtol=1e-12)
    rhs_auto = model(z, create_graph=False)
    torch.testing.assert_close(
        make_fast_ham_rhs(model, omega, backend="auto")(z), rhs_auto, atol=1e-11, rtol=1e-11
    )
    torch.testing.assert_close(
        make_fast_ham_rhs(model, omega, backend="func")(z), rhs_auto, atol=1e-11, rtol=1e-11
    )
    torch.testing.assert_close(
        make_fast_ham_rhs(model, omega, backend="autograd")(z), rhs_auto, atol=1e-11, rtol=1e-11
    )


def test_baselines_fast_grad_parity_and_henon_symplecticity() -> None:
    torch.manual_seed(0)
    omega = symplectic_form(4, dtype=torch.float64)
    omega_full = torch.block_diag(*([omega] * 4))
    gen = torch.Generator().manual_seed(31)
    z = torch.randn(2, 4, 4, generator=gen, dtype=torch.float64) * 0.4

    # HenonNet identity init and exact canonical symplecticity
    hnet = HenonNet(half_dim=8, num_blocks=2, width=16).double()
    torch.testing.assert_close(hnet(z), z, atol=1e-12, rtol=1e-12)
    with torch.no_grad():
        for mod in hnet.layers:
            mod.a.normal_(0.0, 0.15)
            mod.eta.normal_(0.0, 0.05)
    s_err = jacobian_symplecticity_error(lambda x: hnet(x), z[:1], omega_full)
    assert s_err < 1e-10, f"Expected exact HenonNet symplecticity, got {s_err}"

    # Fast torch.func.grad parity < 1e-11 across all Hamiltonian baselines
    edges = ring_window_edges(4)
    for model in (
        BrauerSympGNN(4, omega, edge_index=edges, hidden=16).double().eval(),
        WindowSympGNN(4, omega, window=4, hidden=16).double().eval(),
        PlainHNN(16, omega, hidden=24).double().eval(),
    ):
        rhs_fast = make_fast_ham_rhs(model, omega)(z)
        rhs_auto = model(z, create_graph=False)
        torch.testing.assert_close(rhs_fast, rhs_auto, atol=1e-11, rtol=1e-11)


def test_cuda_v4_predictor_and_source_sanity() -> None:
    from baselines import sp4_alg_cuda

    # 3rd-order Lagrange midpoint predictor must be exact on arbitrary quadratics z(t) = c0 + c1*t + c2*t^2
    gen = torch.Generator().manual_seed(42)
    c0 = torch.randn(4, 8, 4, generator=gen, dtype=torch.float64)
    c1 = torch.randn(4, 8, 4, generator=gen, dtype=torch.float64)
    c2 = torch.randn(4, 8, 4, generator=gen, dtype=torch.float64)
    z_nm2 = c0 + c1 * (-2.0) + c2 * 4.0
    z_nm1 = c0 + c1 * (-1.0) + c2 * 1.0
    z_n = c0
    z_mid_true = c0 + c1 * 0.5 + c2 * 0.25
    z_mid_pred = sp4_alg_cuda.quadratic_midpoint_predictor(z_n, z_nm1, z_nm2)
    torch.testing.assert_close(z_mid_pred, z_mid_true, atol=1e-14, rtol=1e-14)

    # Structural sanity checks on CUDA v4 source (always run, even on CPU-only hosts)
    src = sp4_alg_cuda._CUDA_SRC
    for sym in (
        "cooperative_groups.h",
        "Sp4WeightsT",
        "load_weights_smem",
        "sp4_alg_site_v4_noncoop",
        "sp4_alg_midpoint_v4_coop",
        "cudaLaunchCooperativeKernel",
        "__syncwarp(MASK4)",
    ):
        assert sym in src, f"Missing expected CUDA v4 symbol: {sym}"

    # Verify template shape helper matches BrauerAlgSympGNN defaults
    omega = symplectic_form(4, dtype=torch.float64)
    for mode, expected in (("full", True), ("trace_r2", True)):
        m = BrauerAlgSympGNN(node_dim=4, omega=omega, window=4, hidden_channels=2, mlp_hidden=24, mode=mode).double()
        g1 = m.alg.gate_mlp[0]
        s1 = m.site_mlp[0]
        assert (
            sp4_alg_cuda._matches_v4_template(
                m.window, m.use_i4, g1.weight.shape[1], g1.weight.shape[0], s1.weight.shape[1], s1.weight.shape[0]
            )
            is expected
        )

    # Live CUDA parity check when running on a GPU host
    if torch.cuda.is_available():
        m = BrauerAlgSympGNN(node_dim=4, omega=omega.cuda(), window=4, hidden_channels=2, mlp_hidden=24, mode="full").double().cuda().eval()
        with torch.no_grad():
            m.alg.linear.bias_weight.normal_(0.0, 0.25)
        zt = torch.randn(6, 16, 4, dtype=torch.float64, device="cuda") * 0.4
        res = sp4_alg_cuda.benchmark_sp4_cuda_kernels(m, zt, dt=0.02, max_iters=12, warmup=2, repeats=5)
        for kn in ("v3b", "v4_noncoop", "v4_coop"):
            if kn in res:
                assert res[kn]["rhs_parity"] <= 1e-11, f"{kn} RHS parity failed: {res[kn]}"
                assert res[kn]["step_parity"] <= 1e-11, f"{kn} step parity failed: {res[kn]}"
