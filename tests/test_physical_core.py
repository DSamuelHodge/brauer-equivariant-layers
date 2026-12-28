"""Tests for promoted shared physical core, trainer, and audit primitives (PR #21)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(_ROOT / "examples"))

from bench_molecular_o3 import BrauerAlgMD17EnergyForce
from bench_stage3_validation import CUDAGraphForceTrainer as Stage3Trainer
from brauer_equivariant import (
    BrauerCartesianInteraction,
    BrauerInvariantReadout,
    CUDAGraphForceTrainer,
    apply_cutoff,
    energy_force_stress,
    energy_force_torque,
    measure_single_step_memory,
    periodic_radius_graph,
    sample_group_element,
    so3_exp,
    so3_hat,
    so3_vee,
)


def _pair_energy_pbc(R: torch.Tensor, cell: torch.Tensor, rcut: float = 4.2) -> torch.Tensor:
    b_idx, _src, _dst, rij = periodic_radius_graph(R, cell, rcut)
    if b_idx.numel() == 0:
        return (R * 0.0).sum() + (cell * 0.0).sum()
    r = torch.sqrt((rij * rij).sum(dim=-1) + 1e-18)
    env = apply_cutoff(r, rcut, "polynomial")
    e_pair = 0.5 * env * ((1.8 / r) ** 6 - (1.8 / r) ** 3)
    out = torch.zeros(R.shape[0], dtype=R.dtype, device=R.device)
    out.index_add_(0, b_idx, e_pair)
    return out


def test_periodic_radius_graph_triclinic_gl3z_and_wrapping() -> None:
    torch.manual_seed(7)
    # Skewed triclinic cell
    cell = torch.tensor(
        [[[4.0, 0.3, -0.2], [1.1, 3.8, 0.4], [-0.5, 0.9, 4.1]]],
        dtype=torch.float64,
    )
    frac = torch.rand((1, 4, 3), dtype=torch.float64)
    R = torch.matmul(frac, cell)
    rcut = 3.2  # > d_min / 2

    e0 = _pair_energy_pbc(R, cell, rcut)

    # Arbitrary periodic wrapping f_i -> f_i + n_i
    n_int = torch.tensor([[[2, -3, 1], [-1, 4, -2], [0, -1, 3], [3, 0, -1]]], dtype=torch.float64)
    R_wrap = R + torch.matmul(n_int, cell)
    e_wrap = _pair_energy_pbc(R_wrap, cell, rcut)
    assert torch.allclose(e_wrap, e0, atol=1e-12)

    # Unimodular GL_3(Z) lattice-basis change
    U = torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    e_gl = _pair_energy_pbc(R, torch.matmul(U, cell), rcut)
    assert torch.allclose(e_gl, e0, atol=1e-12)

    # Empty neighborhood returns finite zero grads w.r.t. both R and cell
    big_cell = torch.eye(3, dtype=torch.float64).unsqueeze(0) * 50.0
    R_iso = torch.tensor([[[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]]], dtype=torch.float64)
    E_e, F_e, S_e = energy_force_stress(lambda r, c: _pair_energy_pbc(r, c, 2.5), R_iso, big_cell)
    assert float(E_e.detach().abs().max()) == 0.0
    assert float(F_e.detach().abs().max()) == 0.0
    assert float(S_e.detach().abs().max()) == 0.0


def test_energy_force_stress_symmetry_and_fd_parity() -> None:
    torch.manual_seed(11)
    cell = torch.tensor(
        [[[4.5, 0.25, 0.0], [0.6, 4.2, 0.15], [-0.2, 0.35, 4.4]]],
        dtype=torch.float64,
    )
    frac = torch.rand((1, 5, 3), dtype=torch.float64)
    R = torch.matmul(frac, cell)
    fn = lambda r, c: _pair_energy_pbc(r, c, 3.6)

    _E, F, S = energy_force_stress(fn, R, cell, create_graph=False)
    f_scale = max(1.0, float(F.abs().max().item()))
    assert float(F.sum(dim=1).abs().max()) / f_scale < 1e-14
    assert float((S - S.transpose(-1, -2)).abs().max()) < 1e-13

    eps = 1e-6
    vol = torch.det(cell).abs().item()
    eye = torch.eye(3, dtype=torch.float64).unsqueeze(0)
    for a in range(3):
        for c in range(a, 3):
            dp = torch.zeros_like(cell)
            dp[:, a, c] = 0.5 * eps if a != c else eps
            dp[:, c, a] = 0.5 * eps if a != c else eps
            Ep = fn(R @ (eye + dp), cell @ (eye + dp))
            Em = fn(R @ (eye - dp), cell @ (eye - dp))
            fd = ((Ep - Em) / (2.0 * eps * vol)).item()
            assert abs(fd - S[0, a, c].item()) < 1e-7


def test_so3_exp_and_energy_force_torque_lie_fd() -> None:
    # Stability across zero, tiny, moderate, and pi angles
    for ang in (0.0, 1e-10, 1e-5, 0.7, torch.pi):
        axis = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
        axis = axis / torch.linalg.norm(axis)
        w = (axis * ang).clone().requires_grad_(True)
        R = so3_exp(w)
        assert torch.allclose(R.T @ R, torch.eye(3, dtype=torch.float64), atol=1e-13)
        assert abs(torch.det(R).item() - 1.0) < 1e-13
        R.sum().backward()
        assert torch.isfinite(w.grad).all()
        assert torch.allclose(so3_vee(so3_hat(axis)), axis, atol=1e-14)

    # Lie-group central FD check for torque on SE(3)-invariant dipole coupling
    torch.manual_seed(17)
    p = torch.randn((2, 3, 3), dtype=torch.float64)
    gen = torch.Generator().manual_seed(19)
    R_body = torch.stack(
        [
            torch.stack([sample_group_element("SO", 3, generator=gen, dtype=torch.float64) for _ in range(3)])
            for _ in range(2)
        ]
    )

    def _u(pi: torch.Tensor, Ri: torch.Tensor) -> torch.Tensor:
        d = Ri[..., :, 0]  # body x-axis in world frame
        diff = pi.unsqueeze(2) - pi.unsqueeze(1)
        dist_sq = (diff * diff).sum(dim=-1) + 0.5
        dot = torch.matmul(d, d.transpose(-1, -2))
        return -(dot / dist_sq).sum(dim=(-2, -1)) * 0.5

    _U, F, tau = energy_force_torque(_u, p, R_body)
    assert float(F.detach().sum(dim=1).abs().max()) < 1e-12
    tau_sp = torch.matmul(R_body, tau.unsqueeze(-1)).squeeze(-1)
    assert float((torch.linalg.cross(p, F, dim=-1) + tau_sp).detach().sum(dim=1).abs().max()) < 1e-12

    eps = 1e-6
    eye3 = torch.eye(3, dtype=torch.float64)
    for i in range(3):
        for a in range(3):
            Rp = R_body.clone()
            Rm = R_body.clone()
            Rp[:, i] = R_body[:, i] @ so3_exp(eye3[a] * eps)
            Rm[:, i] = R_body[:, i] @ so3_exp(-eye3[a] * eps)
            fd = -(_u(p, Rp) - _u(p, Rm)) / (2.0 * eps)
            assert torch.allclose(fd, tau[:, i, a], atol=1e-7)


def test_shared_interaction_readout_o3_and_chiral_axial() -> None:
    torch.manual_seed(29)
    inter = BrauerCartesianInteraction(c_s=8, c_v=4, c_m=3, c_w=2, n_rbf=8, rcut=5.0, n_hops=1).to(torch.float64)
    read_o3 = BrauerInvariantReadout(
        node_inv_dim=inter.node_inv_dim, c_s=8, c_v=4, c_m=3, c_w=2, n_rbf=8, readout="undirected_edge", chiral=False
    ).to(torch.float64)
    read_so3 = BrauerInvariantReadout(
        node_inv_dim=inter.node_inv_dim, c_s=8, c_v=4, c_m=3, c_w=2, n_rbf=8, readout="undirected_edge", chiral=True
    ).to(torch.float64)

    z = torch.tensor([6, 14, 29, 6], dtype=torch.long)  # tests num_species=119 (Si=14, Cu=29)
    R = torch.randn((2, 4, 3), dtype=torch.float64)
    w_ax = torch.randn((2, 4, 2, 3), dtype=torch.float64)
    b_idx = torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.long)
    src = torch.tensor([0, 1, 1, 2, 0, 3], dtype=torch.long)
    dst = torch.tensor([1, 0, 2, 1, 3, 0], dtype=torch.long)

    def _run(Ri: torch.Tensor, wi: torch.Tensor, readout: BrauerInvariantReadout) -> torch.Tensor:
        rij = Ri[b_idx, dst] - Ri[b_idx, src]
        r_len = torch.linalg.norm(rij, dim=-1, keepdim=True)
        u = rij / r_len
        env = apply_cutoff(r_len, 5.0, "polynomial")
        out = inter(z, b_idx, src, dst, r_len, u, env, batch_size=2, n_nodes=4, init_axial=wi)
        s, v, x, xv, w, n_inv, rbf_e, u6_e = out
        return readout(s, v, x, xv, w, n_inv, b_idx, src, dst, u, u6_e, env, rbf_e)

    gen = torch.Generator().manual_seed(31)
    g_so = sample_group_element("SO", 3, generator=gen, dtype=torch.float64)
    g_ref = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64))
    g_o3 = g_ref @ g_so

    e0_o3 = _run(R, w_ax, read_o3)
    # Axial vector transforms as w -> det(g) g w
    e_o3 = _run(torch.einsum("ij,bnj->bni", g_o3, R), -torch.einsum("ij,bncj->bnci", g_o3, w_ax), read_o3)
    assert torch.allclose(e_o3, e0_o3, atol=1e-12)

    e0_so = _run(R, w_ax, read_so3)
    e_so = _run(torch.einsum("ij,bnj->bni", g_so, R), torch.einsum("ij,bncj->bnci", g_so, w_ax), read_so3)
    e_imp = _run(torch.einsum("ij,bnj->bni", g_o3, R), -torch.einsum("ij,bncj->bnci", g_o3, w_ax), read_so3)
    assert torch.allclose(e_so, e0_so, atol=1e-12)
    assert (e_imp - e0_so).abs().max().item() > 1e-6


def test_extraction_preserves_molecular_v1_contract() -> None:
    # Exact same promoted class re-exported by bench_stage3_validation
    assert Stage3Trainer is CUDAGraphForceTrainer

    cfg_path = _ROOT / "benchmarks" / "molecular_v1" / "config.json"
    cfg_sha = hashlib.sha256(cfg_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert cfg_sha == "5555b841673530542aaa6ef1d0eb668c266fd21c5590c78fef2da5b9b90d3ee3"

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    spec = cfg["models"]["brauer_alg_1h_undir_poly_asinh"]
    z = torch.tensor([6, 6, 8, 1, 1, 1, 1, 1, 1], dtype=torch.long)
    model = BrauerAlgMD17EnergyForce(z, **spec["kwargs"])
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 10240

    # Smoke check measure_single_step_memory + promoted trainer parity on CPU
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = CUDAGraphForceTrainer(model, opt, use_cuda_graph=False)
    R = torch.randn(2, 9, 3)
    Et = torch.randn(2)
    Ft = torch.randn(2, 9, 3)
    loss_val, gn = trainer.step(R, Et, Ft)
    assert loss_val > 0.0 and gn >= 0.0 and trainer.n_eager_steps == 1

    saved_mb, alloc_mb = measure_single_step_memory(
        lambda m: (m.energy(R) - Et).pow(2).mean(),
        lambda: BrauerAlgMD17EnergyForce(z, **spec["kwargs"]),
        torch.device("cpu"),
    )
    assert saved_mb > 0.0 and alloc_mb == 0.0
