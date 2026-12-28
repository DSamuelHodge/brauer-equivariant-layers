"""Tests for PR #14: arbitrary leading batch dims, O/Sp (2,2) closed-form fast path, and BrauerAlg O(3) MD17."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(_ROOT / "examples"))

from bench_molecular_o3 import BrauerAlgMD17EnergyForce, BrauerPairMD17EnergyForce
from brauer_equivariant import (
    EquivariantLinear,
    OrthogonalAlgebraicLayer,
    apply_group_action,
    sample_group_element,
)


@pytest.mark.parametrize("group,n,k,l,signed_cap", [
    ("O", 3, 2, 2, False),
    ("O", 4, 2, 2, False),
    ("Sp", 4, 2, 2, False),
    ("Sp", 4, 2, 2, True),
    ("O", 3, 2, 0, False),
    ("SO", 3, 1, 1, False),
])
def test_arbitrary_leading_batch_dims_match_dense(
    group: str, n: int, k: int, l: int, signed_cap: bool
) -> None:
    torch.manual_seed(7)
    lin_a = EquivariantLinear(
        group, n=n, k=k, l=l, in_channels=3, out_channels=4,
        bias=True, backend="algorithm1", signed_cap=signed_cap,
    ).double()
    lin_d = EquivariantLinear(
        group, n=n, k=k, l=l, in_channels=3, out_channels=4,
        bias=True, backend="dense", signed_cap=signed_cap,
    ).double()
    with torch.no_grad():
        lin_d.weight.copy_(lin_a.weight)
        if lin_a.bias_weight is not None:
            lin_a.bias_weight.normal_(0.0, 0.3)
            lin_d.bias_weight.copy_(lin_a.bias_weight)

    if k == 2 and l == 2 and group in ("O", "Sp"):
        assert lin_a._fast_22_mode == group

    # Test 0, 1, 2, and 3 leading batch dims (e.g. (B, N, C, n, ..., n))
    for prefix in ((), (5,), (2, 9), (2, 3, 4)):
        x = torch.randn(*prefix, 3, *((n,) * k), dtype=torch.float64, requires_grad=True)
        xa = x
        xd = x.detach().clone().requires_grad_(True)
        ya = lin_a(xa)
        yd = lin_d(xd)
        torch.testing.assert_close(ya, yd, atol=1e-12, rtol=1e-12)

        # Verify higher-order autograd (create_graph=True) matches dense identically
        loss_a = (ya * ya).sum()
        loss_d = (yd * yd).sum()
        ga = torch.autograd.grad(loss_a, xa, create_graph=True)[0]
        gd = torch.autograd.grad(loss_d, xd, create_graph=True)[0]
        torch.testing.assert_close(ga, gd, atol=1e-11, rtol=1e-11)
        (ga * xa).sum().backward()
        (gd * xd).sum().backward()
        torch.testing.assert_close(lin_a.weight.grad, lin_d.weight.grad, atol=1e-11, rtol=1e-11)


def test_orthogonal_algebraic_layer_arbitrary_prefix_equivariance() -> None:
    torch.manual_seed(11)
    layer = OrthogonalAlgebraicLayer(n=3, in_channels=4, out_channels=4, max_trace_order=3, residual=True).double()
    assert layer.linear._fast_22_mode == "O"
    x = torch.randn(2, 9, 4, 3, 3, dtype=torch.float64)
    gen = torch.Generator().manual_seed(19)
    g = sample_group_element("O", 3, generator=gen, dtype=torch.float64)
    gx = apply_group_action(g, x, k=2)
    torch.testing.assert_close(layer(gx), apply_group_action(g, layer(x), k=2), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("n_hops,readout,chiral", [
    (1, "node", False),
    (1, "edge", False),
    (1, "undirected_edge", False),
    (2, "edge", False),
    (2, "undirected_edge", False),
    (1, "edge", True),
    (1, "undirected_edge", True),
])
def test_brauer_alg_md17_equivariance_and_chirality(n_hops: int, readout: str, chiral: bool) -> None:
    torch.manual_seed(29)
    z_types = torch.tensor([6, 6, 8, 1, 1, 1, 1, 1, 1], dtype=torch.long)
    model = BrauerAlgMD17EnergyForce(
        z_types, c_s=8, c_v=4, c_m=3, n_hops=n_hops, readout=readout, chiral=chiral, hidden=16
    ).double()
    R = torch.randn(2, 9, 3, dtype=torch.float64) * 0.8
    R = R - R.mean(dim=1, keepdim=True)

    # Proper SO(3) rotation: MUST be strictly invariant/equivariant in ALL modes
    gen = torch.Generator().manual_seed(91)
    g_so = sample_group_element("SO", 3, generator=gen, dtype=torch.float64)
    E0, F0 = model(R, create_graph=False)
    E_so, F_so = model(torch.einsum("ij,bnj->bni", g_so, R), create_graph=False)
    torch.testing.assert_close(E_so, E0, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(F_so, torch.einsum("ij,bnj->bni", g_so, F0), atol=1e-11, rtol=1e-11)

    # Reflection (det = -1): O(3) mode stays invariant; chiral SO(3) mode distinguishes enantiomers!
    ref = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64))
    E_ref, _ = model(torch.einsum("ij,bnj->bni", ref, R), create_graph=False)
    if not chiral:
        torch.testing.assert_close(E_ref, E0, atol=1e-11, rtol=1e-11)
    else:
        assert (E_ref - E0).abs().max().item() > 1e-6, "Chiral SO(3) model failed to distinguish mirror image!"

    # Verify create_graph=True force training loss backpropagates finite gradients
    E_tr, F_tr = model(R, create_graph=True)
    loss = E_tr.pow(2).mean() + F_tr.pow(2).mean()
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_brauer_pair_baseline_runs_with_multi_prefix() -> None:
    torch.manual_seed(3)
    z_types = torch.tensor([6, 6, 8, 1, 1, 1, 1, 1, 1], dtype=torch.long)
    m = BrauerPairMD17EnergyForce(z_types, hidden=16).double()
    R = torch.randn(2, 9, 3, dtype=torch.float64)
    E, F = m(R, create_graph=True)
    assert E.shape == (2,) and F.shape == (2, 9, 3)
    (E.pow(2).mean() + F.pow(2).mean()).backward()


@pytest.mark.parametrize("n_hops,readout,chiral", [
    (1, "node", False),
    (1, "edge", False),
    (1, "undirected_edge", False),
    (2, "edge", False),
    (2, "undirected_edge", False),
    (1, "edge", True),
    (1, "undirected_edge", True),
])
def test_brauer_alg_fast_matches_reference_parity_and_double_backward(
    n_hops: int, readout: str, chiral: bool
) -> None:
    torch.manual_seed(17)
    z_types = torch.tensor([6, 6, 8, 1, 1, 1, 1, 1, 1], dtype=torch.long)
    m_ref = BrauerAlgMD17EnergyForce(
        z_types, c_s=8, c_v=4, c_m=3, n_hops=n_hops, readout=readout, chiral=chiral, hidden=16, impl="reference"
    ).double()
    with torch.no_grad():
        for alg in m_ref.alg_layers:
            alg.linear.bias_weight.normal_(0.0, 0.2)
    m_fast = BrauerAlgMD17EnergyForce(
        z_types, c_s=8, c_v=4, c_m=3, n_hops=n_hops, readout=readout, chiral=chiral, hidden=16, impl="fast"
    ).double()
    m_fast.load_state_dict(m_ref.state_dict())

    R0 = torch.randn(3, 9, 3, dtype=torch.float64) * 0.85
    R0 = R0 - R0.mean(dim=1, keepdim=True)
    Et = torch.randn(3, dtype=torch.float64)
    Ft = torch.randn_like(R0)

    Ra = R0.clone().requires_grad_(True)
    Er, Fr = m_ref(Ra, create_graph=True)
    ((Er - Et).pow(2).mean() + 10.0 * (Fr - Ft).pow(2).mean()).backward()

    Rb = R0.clone().requires_grad_(True)
    Ef, Ff = m_fast(Rb, create_graph=True)
    ((Ef - Et).pow(2).mean() + 10.0 * (Ff - Ft).pow(2).mean()).backward()

    torch.testing.assert_close(Ef, Er, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(Ff, Fr, atol=1e-12, rtol=1e-12)
    for (n, pf), (_, pr) in zip(m_fast.named_parameters(), m_ref.named_parameters()):
        if pr.grad is not None:
            torch.testing.assert_close(pf.grad, pr.grad, atol=1e-11, rtol=1e-11, msg=f"grad mismatch on {n}")


@pytest.mark.parametrize("readout,chiral", [
    ("edge", False),
    ("edge", True),
    ("undirected_edge", False),
    ("undirected_edge", True),
])
def test_brauer_alg_full_physical_and_group_invariants(readout: str, chiral: bool) -> None:
    torch.manual_seed(23)
    z_types = torch.tensor([6, 6, 8, 1, 1, 1, 1, 1, 1], dtype=torch.long)
    model = BrauerAlgMD17EnergyForce(
        z_types, c_s=8, c_v=4, c_m=3, n_hops=1, readout=readout, chiral=chiral, hidden=16, impl="fast"
    ).double().eval()
    R = torch.randn(3, 9, 3, dtype=torch.float64) * 0.9
    R = R - R.mean(dim=1, keepdim=True)
    E0, F0 = model(R, create_graph=False)

    # Translation T(3)
    t = torch.randn(3, 1, 3, dtype=torch.float64) * 10.0
    Et, Ft = model(R + t, create_graph=False)
    torch.testing.assert_close(Et, E0, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(Ft, F0, atol=1e-12, rtol=1e-12)

    # Same-species permutation S_N (swap C and permute H)
    perm = torch.tensor([1, 0, 2, 5, 3, 8, 4, 7, 6], dtype=torch.long)
    assert torch.equal(z_types[perm], z_types)
    Ep, Fp = model(R[:, perm, :], create_graph=False)
    torch.testing.assert_close(Ep, E0, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(Fp, F0[:, perm, :], atol=1e-12, rtol=1e-12)

    # Noether conservation: total linear force = 0 and total torque = 0
    assert F0.sum(dim=1).abs().max().item() < 1e-12
    assert torch.linalg.cross(R, F0, dim=-1).sum(dim=1).abs().max().item() < 1e-12

    # Central finite-difference check: F == -dE/dR
    eps = 1e-6
    for i in (0, 2, 5):
        for a in range(3):
            Rp = R.clone(); Rp[:, i, a] += eps
            Rm = R.clone(); Rm[:, i, a] -= eps
            fd = -(model.energy(Rp) - model.energy(Rm)) / (2 * eps)
            torch.testing.assert_close(fd, F0[:, i, a], atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("cutoff_type", ["cosine", "polynomial"])
@pytest.mark.parametrize("n_hops,readout,chiral", [
    (1, "node", False),
    (1, "edge", False),
    (1, "undirected_edge", False),
    (2, "undirected_edge", False),
    (1, "edge", True),
    (1, "undirected_edge", True),
])
def test_neighbor_list_matches_all_pairs_and_invariants(
    cutoff_type: str, n_hops: int, readout: str, chiral: bool
) -> None:
    torch.manual_seed(41)
    z_types = torch.tensor([6, 6, 8, 1, 1, 1, 1, 1, 1], dtype=torch.long)
    # Tight cutoff drops real pairs so we test active pruning, not just full-graph parity
    rcut = 1.65
    m_all = BrauerAlgMD17EnergyForce(
        z_types, c_s=8, c_v=4, c_m=3, rcut=rcut, cutoff_type=cutoff_type,
        n_hops=n_hops, readout=readout, chiral=chiral, hidden=16, impl="fast", neighbor_list=False
    ).double()
    with torch.no_grad():
        for alg in m_all.alg_layers:
            alg.linear.bias_weight.normal_(0.0, 0.2)
    m_nl = BrauerAlgMD17EnergyForce(
        z_types, c_s=8, c_v=4, c_m=3, rcut=rcut, cutoff_type=cutoff_type,
        n_hops=n_hops, readout=readout, chiral=chiral, hidden=16, impl="fast", neighbor_list=True
    ).double()
    m_nl.load_state_dict(m_all.state_dict())

    R0 = torch.randn(3, 9, 3, dtype=torch.float64) * 1.15
    R0 = R0 - R0.mean(dim=1, keepdim=True)
    stats = m_nl.neighbor_stats(R0)
    assert 0.0 < stats["density"] < 0.85, f"Expected active pruning, got {stats}"

    Et = torch.randn(3, dtype=torch.float64)
    Ft = torch.randn_like(R0)

    Ra = R0.clone().requires_grad_(True)
    Ea, Fa = m_all(Ra, create_graph=True)
    ((Ea - Et).pow(2).mean() + 10.0 * (Fa - Ft).pow(2).mean()).backward()

    Rb = R0.clone().requires_grad_(True)
    Eb, Fb = m_nl(Rb, create_graph=True)
    ((Eb - Et).pow(2).mean() + 10.0 * (Fb - Ft).pow(2).mean()).backward()

    torch.testing.assert_close(Eb, Ea, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(Fb, Fa, atol=1e-12, rtol=1e-12)
    for (n, pb), (_, pa) in zip(m_nl.named_parameters(), m_all.named_parameters()):
        if pa.grad is not None:
            torch.testing.assert_close(pb.grad, pa.grad, atol=1e-11, rtol=1e-11, msg=f"grad mismatch on {n}")

    # Full invariants under active pruning
    m_nl.eval()
    E0, F0 = m_nl(R0, create_graph=False)
    g_so = sample_group_element("SO", 3, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    E_so, F_so = m_nl(torch.einsum("ij,bnj->bni", g_so, R0), create_graph=False)
    torch.testing.assert_close(E_so, E0, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(F_so, torch.einsum("ij,bnj->bni", g_so, F0), atol=1e-11, rtol=1e-11)

    t = torch.randn(3, 1, 3, dtype=torch.float64) * 5.0
    Et0, Ft0 = m_nl(R0 + t, create_graph=False)
    torch.testing.assert_close(Et0, E0, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(Ft0, F0, atol=1e-12, rtol=1e-12)

    perm = torch.tensor([1, 0, 2, 5, 3, 8, 4, 7, 6], dtype=torch.long)
    Ep, Fp = m_nl(R0[:, perm, :], create_graph=False)
    torch.testing.assert_close(Ep, E0, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(Fp, F0[:, perm, :], atol=1e-12, rtol=1e-12)

    assert F0.sum(dim=1).abs().max().item() < 1e-12
    assert torch.linalg.cross(R0, F0, dim=-1).sum(dim=1).abs().max().item() < 1e-12


@pytest.mark.parametrize("cutoff_type", ["cosine", "polynomial"])
def test_neighbor_list_cutoff_continuity_and_empty_graph(cutoff_type: str) -> None:
    torch.manual_seed(53)
    z_types = torch.tensor([6, 8, 1], dtype=torch.long)
    rcut = 2.0
    m = BrauerAlgMD17EnergyForce(
        z_types, c_s=8, c_v=4, c_m=3, rcut=rcut, cutoff_type=cutoff_type,
        n_hops=1, readout="undirected_edge", hidden=16, impl="fast", neighbor_list=True
    ).double().eval()

    # Empty neighbor list (all pairs well beyond rcut)
    R_far = torch.tensor([[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]]], dtype=torch.float64)
    E_far, F_far = m(R_far, create_graph=False)
    assert torch.isfinite(E_far).all() and torch.isfinite(F_far).all()
    assert F_far.abs().max().item() < 1e-14

    # Isolated dimer crossing r = rcut isolates the cutoff edge cleanly (r > rcut has F = dF = 0)
    z_dim = torch.tensor([6, 8], dtype=torch.long)
    md = BrauerAlgMD17EnergyForce(
        z_dim, c_s=8, c_v=4, c_m=3, rcut=rcut, cutoff_type=cutoff_type,
        n_hops=1, readout="undirected_edge", hidden=16, impl="fast", neighbor_list=True
    ).double().eval()
    delta = 1e-5
    Es, Fs, dFs = [], [], []
    for r in (rcut - delta, rcut + delta):
        R = torch.tensor([[[0.0, 0.0, 0.0], [r, 0.0, 0.0]]], dtype=torch.float64, requires_grad=True)
        E, F = md(R, create_graph=True)
        if F.requires_grad:
            g = torch.autograd.grad(F[0, 1, 0], R, retain_graph=False)[0]
            dF = g[0, 1, 0].item()
        else:
            dF = 0.0
        Es.append(E.item())
        Fs.append(F[0, 1, 0].item())
        dFs.append(dF)

    assert abs(Es[0] - Es[1]) < 1e-9
    assert abs(Fs[0] - Fs[1]) < 1e-5
    if cutoff_type == "polynomial":
        # C^2 quintic envelope ensures Hessian / dF/dr is continuous across rcut too!
        assert abs(dFs[0] - dFs[1]) < 1e-4
    else:
        # C^1 cosine envelope has continuous E and F, but non-zero second-derivative jump at rcut
        assert abs(dFs[0] - dFs[1]) > 1e-4
