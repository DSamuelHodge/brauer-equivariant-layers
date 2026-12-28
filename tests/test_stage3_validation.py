"""Unit tests for Stage 3 validation utilities: partial-batch parity, checkpoint/restart, and partial isolation."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(_ROOT / "examples"))

from bench_molecular_o3 import BrauerAlgMD17EnergyForce
from bench_stage3_validation import CUDAGraphForceTrainer


def test_trainer_partial_batch_and_checkpoint_restart_parity() -> None:
    torch.manual_seed(12)
    z = torch.tensor([6, 6, 8, 1, 1, 1, 1, 1, 1], dtype=torch.long)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Full run with partial final batch (40 = 2*16 + 8)
    m_full = BrauerAlgMD17EnergyForce(z, c_s=8, c_v=4, c_m=3, hidden=16, readout="undirected_edge", cutoff_type="polynomial").to(device)
    m_ref = BrauerAlgMD17EnergyForce(z, c_s=8, c_v=4, c_m=3, hidden=16, readout="undirected_edge", cutoff_type="polynomial").to(device)
    m_ref.load_state_dict(m_full.state_dict())

    opt_f = torch.optim.Adam(m_full.parameters(), lr=1e-3)
    opt_r = torch.optim.Adam(m_ref.parameters(), lr=1e-3)
    tr_f = CUDAGraphForceTrainer(m_full, opt_f, use_cuda_graph=True)
    tr_r = CUDAGraphForceTrainer(m_ref, opt_r, use_cuda_graph=False)

    R = torch.randn(40, 9, 3, device=device) * 0.8
    Et = torch.randn(40, device=device)
    Ft = torch.randn_like(R)

    for i in range(0, 40, 16):
        sl = slice(i, min(40, i + 16))
        is_p = (sl.stop - sl.start) != 16
        tr_f.step(R[sl], Et[sl], Ft[sl], is_partial=is_p)
        tr_r.step(R[sl], Et[sl], Ft[sl], is_partial=is_p)

    for pf, pr in zip(m_full.parameters(), m_ref.parameters()):
        torch.testing.assert_close(pf, pr, atol=1e-5, rtol=1e-5)

    # Checkpoint & restart parity
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as fp:
        ckpt_path = fp.name
    torch.save({"model": m_full.state_dict(), "opt": opt_f.state_dict()}, ckpt_path)

    tr_f.step(R[:16], Et[:16], Ft[:16])

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    Path(ckpt_path).unlink(missing_ok=True)
    m_res = BrauerAlgMD17EnergyForce(z, c_s=8, c_v=4, c_m=3, hidden=16, readout="undirected_edge", cutoff_type="polynomial").to(device)
    m_res.load_state_dict(ckpt["model"])
    opt_res = torch.optim.Adam(m_res.parameters(), lr=1e-3)
    opt_res.load_state_dict(ckpt["opt"])
    tr_res = CUDAGraphForceTrainer(m_res, opt_res, use_cuda_graph=True)
    tr_res.step(R[:16], Et[:16], Ft[:16])

    for pf, pr in zip(m_full.parameters(), m_res.parameters()):
        torch.testing.assert_close(pf, pr, atol=1e-5, rtol=1e-5)

    # Verify in-place zero_grad(set_to_none=False) keeps .grad tensor storage addresses alive
    grad_ptrs_before = [p.grad.data_ptr() for p in m_res.parameters() if p.grad is not None]
    assert len(grad_ptrs_before) > 0
    opt_res.zero_grad(set_to_none=False)
    grad_ptrs_after = [p.grad.data_ptr() for p in m_res.parameters() if p.grad is not None]
    assert grad_ptrs_before == grad_ptrs_after

    # On CUDA, verify persistent capture stream eliminates AccumulateGrad stream-mismatch warnings
    if device.type == "cuda":
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tr_res.step(R[:8], Et[:8], Ft[:8], is_partial=True)
            tr_res.step(R[:16], Et[:16], Ft[:16], is_partial=False)
        mismatch = [w for w in caught if "AccumulateGrad node's stream" in str(w.message)]
        assert not mismatch, f"Unexpected AccumulateGrad stream mismatch warnings: {mismatch}"


def test_neighbor_list_partial_isolation_matches_all_pairs() -> None:
    torch.manual_seed(7)
    z = torch.tensor([6, 8, 1, 1], dtype=torch.long)
    m_nl = BrauerAlgMD17EnergyForce(
        z, c_s=8, c_v=4, c_m=3, rcut=2.0, cutoff_type="polynomial",
        readout="undirected_edge", hidden=16, neighbor_list=True
    ).double().eval()
    m_all = BrauerAlgMD17EnergyForce(
        z, c_s=8, c_v=4, c_m=3, rcut=2.0, cutoff_type="polynomial",
        readout="undirected_edge", hidden=16, neighbor_list=False
    ).double().eval()
    m_all.load_state_dict(m_nl.state_dict())

    # Atoms 0-1 bonded (r=1.2 < 2.0), atoms 2-3 completely isolated (r > 10)
    R = torch.tensor([[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [12.0, 0.0, 0.0], [0.0, 15.0, 0.0]]], dtype=torch.float64)
    E_nl, F_nl = m_nl(R, create_graph=False)
    E_all, F_all = m_all(R, create_graph=False)
    torch.testing.assert_close(E_nl, E_all, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(F_nl, F_all, atol=1e-12, rtol=1e-12)
    assert F_nl[0, 2:].abs().max().item() < 1e-14
