"""Exact-parity & performance benchmark for BrauerAlgMD17EnergyForce v2 vs reference.

Reports separately:
  - float64 & float32 parity (energy, force, and second-order parameter gradients)
  - Full physical & group invariants (SO(3), O(3)/chiral, T(3), S_N, sum F = 0,
    sum r x F = 0, central-FD F = -dE/dR) for BrauerAlg and (when installed) e3nn
  - Warmed fwd / F-grad / bwd / total latency on CPU or CUDA (with synchronize())
  - Peak allocated CUDA MB, peak reserved CUDA MB, and autograd saved-tensor MB
    (kept strictly separate!)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(_ROOT / "examples"))

from bench_molecular_o3 import (
    HAS_E3NN,
    BrauerAlgMD17EnergyForce,
    get_device,
    sample_group_element,
)

if HAS_E3NN:
    from bench_molecular_o3 import E3NNCompactMD17EnergyForce, E3NNGatedMD17EnergyForce


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _check_parity(z: torch.Tensor, device: torch.device, label: str) -> None:
    print(f"\n[Parity] {label}")
    for dtype in (torch.float64, torch.float32):
        for n_hops, readout, chiral in ((1, "edge", False), (1, "edge", True), (2, "edge", False), (1, "node", False)):
            torch.manual_seed(0)
            m_ref = BrauerAlgMD17EnergyForce(z, n_hops=n_hops, readout=readout, chiral=chiral, impl="reference").to(device=device, dtype=dtype)
            with torch.no_grad():
                for alg in m_ref.alg_layers:
                    alg.linear.bias_weight.normal_(0.0, 0.2)
            m_fast = BrauerAlgMD17EnergyForce(z, n_hops=n_hops, readout=readout, chiral=chiral, impl="fast").to(device=device, dtype=dtype)
            m_fast.load_state_dict(m_ref.state_dict())

            R0 = (torch.randn(8, len(z), 3, device=device, dtype=dtype) * 0.9)
            R0 = R0 - R0.mean(dim=1, keepdim=True)
            Et = torch.randn(8, device=device, dtype=dtype)
            Ft = torch.randn_like(R0)

            Ra = R0.detach().clone().requires_grad_(True)
            Er, Fr = m_ref(Ra, create_graph=True)
            ((Er - Et).pow(2).mean() + 10.0 * (Fr - Ft).pow(2).mean()).backward()

            Rb = R0.detach().clone().requires_grad_(True)
            Ef, Ff = m_fast(Rb, create_graph=True)
            ((Ef - Et).pow(2).mean() + 10.0 * (Ff - Ft).pow(2).mean()).backward()

            e_err = (Ef - Er).abs().max().item()
            f_err = (Ff - Fr).abs().max().item()
            g_err = max(
                (pf.grad - pr.grad).abs().max().item()
                for pf, pr in zip(m_fast.parameters(), m_ref.parameters())
                if pf.grad is not None and pr.grad is not None
            )
            tag = f"{n_hops}h-{readout}{'-ch' if chiral else ''}"
            print(f"  {str(dtype).split('.')[-1]:7s} {tag:12s} | E_err={e_err:.2e} | F_err={f_err:.2e} | pGrad_err={g_err:.2e}")


def _check_invariants_one(model: torch.nn.Module, label: str, z: torch.Tensor, *, chiral: bool = False) -> None:
    model = model.double().eval()
    B, N = 4, len(z)
    gen = torch.Generator().manual_seed(42)
    R = torch.randn(B, N, 3, generator=gen, dtype=torch.float64) * 0.9
    R = R - R.mean(dim=1, keepdim=True)
    E0, F0 = model(R, create_graph=False)

    so_e = so_f = o_e = o_f = 0.0
    ref_mat = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64))
    for s in range(3):
        g = sample_group_element("SO", 3, generator=torch.Generator().manual_seed(100 + s), dtype=torch.float64)
        Eg, Fg = model(torch.einsum("ij,bnj->bni", g, R), create_graph=False)
        so_e = max(so_e, (Eg - E0).abs().max().item())
        so_f = max(so_f, (Fg - torch.einsum("ij,bnj->bni", g, F0)).abs().max().item())
        gi = g @ ref_mat
        Ei, Fi = model(torch.einsum("ij,bnj->bni", gi, R), create_graph=False)
        o_e = max(o_e, (Ei - E0).abs().max().item())
        o_f = max(o_f, (Fi - torch.einsum("ij,bnj->bni", gi, F0)).abs().max().item())

    t = torch.randn(B, 1, 3, generator=gen, dtype=torch.float64) * 12.0
    Et, Ft = model(R + t, create_graph=False)
    tr_e, tr_f = (Et - E0).abs().max().item(), (Ft - F0).abs().max().item()

    perm = torch.tensor([1, 0, 2, 5, 3, 8, 4, 7, 6], dtype=torch.long)
    Ep, Fp = model(R[:, perm, :], create_graph=False)
    p_e, p_f = (Ep - E0).abs().max().item(), (Fp - F0[:, perm, :]).abs().max().item()

    tot_f = F0.sum(dim=1).abs().max().item()
    tot_tq = torch.linalg.cross(R, F0, dim=-1).sum(dim=1).abs().max().item()

    eps = 1e-6
    fd_err = 0.0
    for i in range(N):
        for a in range(3):
            Rp = R.clone(); Rp[:, i, a] += eps
            Rm = R.clone(); Rm[:, i, a] -= eps
            fd = -(model.energy(Rp) - model.energy(Rm)) / (2 * eps)
            fd_err = max(fd_err, (fd - F0[:, i, a]).abs().max().item())

    o_note = " (expected>0)" if chiral else ""
    print(
        f"  {label:24s} | SO3={so_e:.1e}/{so_f:.1e} | O3={o_e:.1e}/{o_f:.1e}{o_note} | "
        f"T3={tr_e:.1e}/{tr_f:.1e} | SN={p_e:.1e}/{p_f:.1e} | "
        f"sumF={tot_f:.1e} | sumTq={tot_tq:.1e} | FD={fd_err:.1e}"
    )


def _bench_one(
    label: str,
    model: BrauerAlgMD17EnergyForce,
    R: torch.Tensor,
    Et: torch.Tensor,
    Ft: torch.Tensor,
    device: torch.device,
    n_warmup: int,
    n_rep: int,
) -> dict:
    for _ in range(n_warmup):
        model.zero_grad(set_to_none=True)
        Rr = R.detach().requires_grad_(True)
        E = model.energy(Rr)
        F = -torch.autograd.grad(E.sum(), Rr, create_graph=True, retain_graph=True)[0]
        ((E - Et).pow(2).mean() + 10.0 * (F - Ft).pow(2).mean()).backward()
    _sync(device)

    # Measure autograd saved-tensor memory separately from peak device memory
    seen: dict[int, int] = {}
    def pack(t: torch.Tensor):
        ptr = t.untyped_storage().data_ptr()
        if ptr not in seen:
            seen[ptr] = t.untyped_storage().nbytes()
        return t

    model.zero_grad(set_to_none=True)
    Rr = R.detach().requires_grad_(True)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        E = model.energy(Rr)
        F = -torch.autograd.grad(E.sum(), Rr, create_graph=True, retain_graph=True)[0]
    ((E - Et).pow(2).mean() + 10.0 * (F - Ft).pow(2).mean()).backward()
    saved_mb = sum(seen.values()) / 1e6
    _sync(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_fwd = t_fg = t_bwd = 0.0
    for _ in range(n_rep):
        model.zero_grad(set_to_none=True)
        Rr = R.detach().requires_grad_(True)
        _sync(device)
        t0 = time.perf_counter()
        E = model.energy(Rr)
        _sync(device)
        t1 = time.perf_counter()
        F = -torch.autograd.grad(E.sum(), Rr, create_graph=True, retain_graph=True)[0]
        _sync(device)
        t2 = time.perf_counter()
        ((E - Et).pow(2).mean() + 10.0 * (F - Ft).pow(2).mean()).backward()
        _sync(device)
        t3 = time.perf_counter()
        t_fwd += t1 - t0
        t_fg += t2 - t1
        t_bwd += t3 - t2

    peak_alloc = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
    peak_res = torch.cuda.max_memory_reserved(device) / 1e6 if device.type == "cuda" else 0.0
    res = {
        "fwd": t_fwd / n_rep * 1000,
        "fg": t_fg / n_rep * 1000,
        "bwd": t_bwd / n_rep * 1000,
        "tot": (t_fwd + t_fg + t_bwd) / n_rep * 1000,
        "saved_mb": saved_mb,
        "peak_alloc_mb": peak_alloc,
        "peak_res_mb": peak_res,
    }
    print(
        f"  {label:20s} | fwd={res['fwd']:6.2f} | Fg={res['fg']:6.2f} | bwd={res['bwd']:6.2f} | "
        f"tot={res['tot']:6.2f}ms | saved={res['saved_mb']:6.2f}MB | "
        f"alloc={res['peak_alloc_mb']:6.2f}MB | res={res['peak_res_mb']:6.2f}MB"
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--skip-invariants", action="store_true")
    args = ap.parse_args()

    device = get_device(prefer_cuda=True)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device={device} ({gpu_name}) | PyTorch={torch.__version__} | HAS_E3NN={HAS_E3NN} | B={args.batch_size}")

    ze = torch.tensor([6, 6, 8, 1, 1, 1, 1, 1, 1], dtype=torch.long, device=device)
    za = torch.tensor([6] * 9 + [8] * 4 + [1] * 8, dtype=torch.long, device=device)

    _check_parity(ze, device, "Ethanol (N=9)")
    _check_parity(za, device, "Aspirin (N=21)")

    if not args.skip_invariants:
        print("\n[Invariants — CPU float64, identical test harness]")
        ze_cpu = ze.cpu()
        torch.manual_seed(0)
        _check_invariants_one(BrauerAlgMD17EnergyForce(ze_cpu, n_hops=1, readout="edge", impl="fast"), "BrauerAlg 1h-edge fast", ze_cpu)
        torch.manual_seed(0)
        _check_invariants_one(BrauerAlgMD17EnergyForce(ze_cpu, n_hops=1, readout="edge", chiral=True, impl="fast"), "BrauerAlg 1h-edge chiral", ze_cpu, chiral=True)
        torch.manual_seed(0)
        _check_invariants_one(BrauerAlgMD17EnergyForce(ze_cpu, n_hops=1, readout="node", impl="fast"), "BrauerAlg 1h-node fast", ze_cpu)
        if HAS_E3NN:
            torch.manual_seed(0)
            _check_invariants_one(E3NNCompactMD17EnergyForce(ze_cpu, hidden_s=12, hidden_v=4), "e3nn compact (0e+1o+2e)", ze_cpu)
            torch.manual_seed(0)
            _check_invariants_one(E3NNGatedMD17EnergyForce(ze_cpu, hidden_s=12, hidden_g=4), "e3nn-Gate (lmax=2,2L)", ze_cpu)

    for mol_name, z, scale in (("Ethanol (N=9, E=72)", ze, 0.8), ("Aspirin (N=21, E=420)", za, 1.2)):
        print(f"\n[Benchmark] {mol_name} | B={args.batch_size}, warmup={args.warmup}, rep={args.repeats}, float32")
        R = torch.randn(args.batch_size, len(z), 3, device=device) * scale
        R = R - R.mean(dim=1, keepdim=True)
        Et = torch.randn(args.batch_size, device=device)
        Ft = torch.randn_like(R)

        torch.manual_seed(0)
        mn = BrauerAlgMD17EnergyForce(z, n_hops=1, readout="node", impl="fast").to(device)
        torch.manual_seed(0)
        mr = BrauerAlgMD17EnergyForce(z, n_hops=1, readout="edge", impl="reference").to(device)
        torch.manual_seed(0)
        mf = BrauerAlgMD17EnergyForce(z, n_hops=1, readout="edge", impl="fast").to(device)
        mf.load_state_dict(mr.state_dict())

        rn = _bench_one("1h-node (fast)", mn, R, Et, Ft, device, args.warmup, args.repeats)
        rr = _bench_one("1h-edge (ref)", mr, R, Et, Ft, device, args.warmup, args.repeats)
        rf = _bench_one("1h-edge (fast v2)", mf, R, Et, Ft, device, args.warmup, args.repeats)
        print(
            f"  --> Speedup={rr['tot']/rf['tot']:.2f}x | saved={((rf['saved_mb']-rr['saved_mb'])/rr['saved_mb']*100):+.1f}%"
            + (f" | peak_alloc={((rf['peak_alloc_mb']-rr['peak_alloc_mb'])/rr['peak_alloc_mb']*100):+.1f}%" if device.type == "cuda" else "")
            + f" | edge/node overhead: {rr['tot']/rn['tot']:.2f}x -> {rf['tot']/rn['tot']:.2f}x"
        )


if __name__ == "__main__":
    main()
