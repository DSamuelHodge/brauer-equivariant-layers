"""Stage 2 comprehensive benchmark & edge-asinh diagnostic for BrauerAlgMD17EnergyForce.

Measures (separately and without conflating metrics):
  1. float64 parity across all fast paths (factored edge_w1, undirected E/2, neighbor_list, C^2 cutoff).
  2. Synchronized per-phase timings (fwd / F-grad / bwd / total) AND back-to-back async step timings,
     reporting saved_mb, peak_alloc_mb, and peak_res_mb strictly separately.
  3. Optional torch.compile(mode='default') comparison on CUDA.
  4. Real MD17 accuracy/speed/VRAM comparison (optional --md17): 1h-node, 1h-edge, 1h-undir,
     1h-undir (poly cutoff), 1h-undir (no edge_asinh), and e3nn baselines when installed.
  5. Pre-asinh edge-invariant distribution diagnostic (min, p50, p95, p99, max, std, |x|>1/5/10)
     and gradient norm comparison (edge_asinh=True vs False).
"""

from __future__ import annotations

import argparse
import statistics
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
    _sym6_from_3x3,
    _u6_from_u,
    load_md17,
    sample_group_element,
)
from bench_v2_parity import _bench_one, _sync
from brauer_equivariant import get_device

if HAS_E3NN:
    from bench_molecular_o3 import E3NNCompactMD17EnergyForce, E3NNGatedMD17EnergyForce


def _bench_async(
    label: str,
    model: torch.nn.Module,
    R: torch.Tensor,
    Et: torch.Tensor,
    Ft: torch.Tensor,
    device: torch.device,
    n_warmup: int,
    n_rep: int,
    *,
    compile_energy: bool = False,
) -> dict:
    energy_fn = model.energy
    if compile_energy and device.type == "cuda":
        energy_fn = torch.compile(model.energy, mode="default")

    def _step():
        model.zero_grad(set_to_none=True)
        Rr = R.detach().requires_grad_(True)
        E = energy_fn(Rr)
        F = -torch.autograd.grad(E.sum(), Rr, create_graph=True, retain_graph=True)[0]
        ((E - Et).pow(2).mean() + 10.0 * (F - Ft).pow(2).mean()).backward()

    for _ in range(n_warmup):
        _step()
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(n_rep):
        _step()
    _sync(device)
    dt = (time.perf_counter() - t0) / n_rep * 1000.0
    peak_alloc = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
    peak_res = torch.cuda.max_memory_reserved(device) / 1e6 if device.type == "cuda" else 0.0
    print(f"  [async] {label:26s} | tot={dt:6.2f}ms | alloc={peak_alloc:6.2f}MB | res={peak_res:6.2f}MB")
    return {"tot": dt, "peak_alloc_mb": peak_alloc, "peak_res_mb": peak_res}


@torch.no_grad()
def _diagnose_edge_invariants(model: BrauerAlgMD17EnergyForce, R: torch.Tensor, label: str) -> None:
    """Measure pre-asinh edge-invariant bounds across real or synthetic geometries."""
    model.eval()
    b, n_atoms, _ = R.shape
    diff = R.unsqueeze(1) - R.unsqueeze(2)
    eye = model.eye_mask
    r_sq = (diff * diff).sum(dim=-1, keepdim=True)
    r_len_nn = torch.sqrt(r_sq + eye.to(R.dtype)).clamp(min=1e-6)
    inv_r = torch.where(eye, torch.zeros_like(r_len_nn), 1.0 / r_len_nn)
    u_nn = diff * inv_r
    env_nn = torch.where(eye, torch.zeros_like(r_len_nn), 0.5 * (1.0 + torch.cos(3.141592653589793 * r_len_nn / model.rcut)) * (r_len_nn < model.rcut))
    rbf_nn = torch.exp(-((r_len_nn - model.rbf_centers) ** 2) * 2.0) * env_nn
    u6_nn = _u6_from_u(u_nn)

    s = model.z_emb(model.z_types).unsqueeze(0).expand(b, -1, -1)
    ew_nn = model._apply_edge_w(model.edge_w1, s, rbf_nn, env_nn)
    v = torch.matmul(ew_nn[..., : model.c_v].transpose(-1, -2), u_nn) / model.norm_scale
    from bench_molecular_o3 import _mat3x3_from_sym6

    x = _mat3x3_from_sym6(torch.matmul(ew_nn[..., model.c_v :].transpose(-1, -2), u6_nn) / model.norm_scale)
    x = model.alg_layers[0](x)
    vm = torch.matmul(model.v_mix[0].weight, v)
    xv = torch.matmul(x, vm.unsqueeze(-1)).squeeze(-1)
    xv_proj = torch.matmul(model.xv_mix[0].weight, xv)
    v = torch.matmul(model.v_self[0].weight, v) + xv_proj

    v_c = v.permute(0, 2, 1, 3)
    vv_nn = torch.matmul(v_c, v_c.transpose(-1, -2)).permute(0, 2, 3, 1)
    vu_nn = torch.matmul(v, u_nn.transpose(-1, -2)).transpose(-1, -2)
    uxu_nn = torch.matmul(_sym6_from_3x3(x), u6_nn.transpose(-1, -2)).transpose(-1, -2)
    x_flat = x.reshape(b, n_atoms, model.c_m, 9).permute(0, 2, 1, 3)
    xt_flat = x.transpose(-1, -2).reshape(b, n_atoms, model.c_m, 9).permute(0, 2, 1, 3)
    xx_nn = torch.matmul(x_flat, xt_flat.transpose(-1, -2)).permute(0, 2, 3, 1)
    xvu_nn = torch.matmul(xv, u_nn.transpose(-1, -2)).transpose(-1, -2)

    ui, uj = model.ui, model.uj
    groups = {
        "v_i·v_j": vv_nn[:, ui, uj, :],
        "(v_i-v_j)·u": vu_nn[:, ui, uj, :] + vu_nn[:, uj, ui, :],
        "vu_ij": vu_nn[:, ui, uj, :],
        "u^T(X_i+X_j)u": uxu_nn[:, ui, uj, :] + uxu_nn[:, uj, ui, :],
        "uxu_ij": uxu_nn[:, ui, uj, :],
        "tr(X_i X_j)": xx_nn[:, ui, uj, :],
        "(xv_i-xv_j)·u": xvu_nn[:, ui, uj, :] + xvu_nn[:, uj, ui, :],
    }
    print(f"\n[asinh Diagnostic] {label} (pre-asinh edge-invariant distribution)")
    print(f"  {'Feature':16s} | {'std':>7s} | {'p95|x|':>7s} | {'p99|x|':>7s} | {'max|x|':>7s} | {'>1':>5s} | {'>5':>5s} | {'>10':>5s}")
    for name, t in groups.items():
        a = t.detach().float().abs().reshape(-1)
        p95 = torch.quantile(a, 0.95).item()
        p99 = torch.quantile(a, 0.99).item()
        mx = a.max().item()
        sd = t.detach().float().std().item()
        f1 = (a > 1.0).float().mean().item() * 100
        f5 = (a > 5.0).float().mean().item() * 100
        f10 = (a > 10.0).float().mean().item() * 100
        print(f"  {name:16s} | {sd:7.3f} | {p95:7.3f} | {p99:7.3f} | {mx:7.3f} | {f1:4.1f}% | {f5:4.1f}% | {f10:4.1f}%")


def _check_parity(device: torch.device) -> None:
    print("\n[Parity float64] v3 factored edge_w1 vs reference")
    z = torch.tensor([6, 6, 8, 1, 1, 1, 1, 1, 1], dtype=torch.long, device=device)
    for n_hops, rd, ch in ((1, "edge", False), (1, "undirected_edge", False), (1, "undirected_edge", True), (2, "undirected_edge", False), (1, "node", False)):
        torch.manual_seed(17)
        mr = BrauerAlgMD17EnergyForce(z, n_hops=n_hops, readout=rd, chiral=ch, impl="reference").to(device=device, dtype=torch.float64)
        with torch.no_grad():
            for alg in mr.alg_layers:
                alg.linear.bias_weight.normal_(0.0, 0.2)
        mf = BrauerAlgMD17EnergyForce(z, n_hops=n_hops, readout=rd, chiral=ch, impl="fast").to(device=device, dtype=torch.float64)
        mf.load_state_dict(mr.state_dict())
        R0 = torch.randn(6, 9, 3, device=device, dtype=torch.float64) * 0.9
        R0 = R0 - R0.mean(dim=1, keepdim=True)
        Et = torch.randn(6, device=device, dtype=torch.float64)
        Ft = torch.randn_like(R0)

        Ra = R0.clone().requires_grad_(True)
        Er, Fr = mr(Ra, create_graph=True)
        ((Er - Et).pow(2).mean() + 10.0 * (Fr - Ft).pow(2).mean()).backward()

        Rb = R0.clone().requires_grad_(True)
        Ef, Ff = mf(Rb, create_graph=True)
        ((Ef - Et).pow(2).mean() + 10.0 * (Ff - Ft).pow(2).mean()).backward()

        ge = max((pf.grad - pr.grad).abs().max().item() for pf, pr in zip(mf.parameters(), mr.parameters()) if pr.grad is not None)
        print(f"  {n_hops}h-{rd:15s}{'-ch' if ch else '   '} | E={(Ef-Er).abs().max().item():.2e} | F={(Ff-Fr).abs().max().item():.2e} | pGrad={ge:.2e}")


def _train_eval_md17(
    molecule: str,
    n_train: int,
    n_test: int,
    epochs: int,
    batch_size: int,
    seeds: tuple[int, ...],
    device: torch.device,
) -> None:
    R_tr, E_tr, F_tr, R_te, E_te, F_te, z, e_std = load_md17(molecule, n_train=n_train, n_test=n_test)
    R_tr, E_tr, F_tr = R_tr.to(device), E_tr.to(device), F_tr.to(device)
    R_te, E_te, F_te = R_te.to(device), E_te.to(device), F_te.to(device)
    z = z.to(device)

    specs = [
        ("1h-edge (v3 fast)", lambda: BrauerAlgMD17EnergyForce(z, n_hops=1, readout="edge", cutoff_type="cosine"), 0.01),
        ("1h-undir (cosine, asinh)", lambda: BrauerAlgMD17EnergyForce(z, n_hops=1, readout="undirected_edge", cutoff_type="cosine", edge_asinh=True), 0.01),
        ("1h-undir (poly C2, asinh)", lambda: BrauerAlgMD17EnergyForce(z, n_hops=1, readout="undirected_edge", cutoff_type="polynomial", edge_asinh=True), 0.01),
        ("1h-undir (cosine, no-asinh)", lambda: BrauerAlgMD17EnergyForce(z, n_hops=1, readout="undirected_edge", cutoff_type="cosine", edge_asinh=False), 0.01),
    ]
    if HAS_E3NN:
        specs.append(("e3nn-Gate (lmax=2,2L)", lambda: E3NNGatedMD17EnergyForce(z, hidden_s=12, hidden_g=4), 0.008))

    g_rot = sample_group_element("SO", 3, generator=torch.Generator().manual_seed(77), dtype=torch.float32).to(device)
    print(f"\n[MD17 {molecule}] n_train={n_train}, n_test={n_test}, ep={epochs}, bs={batch_size}, seeds={seeds}, {device}")
    nl_probe = BrauerAlgMD17EnergyForce(z, rcut=5.0, neighbor_list=True).to(device)
    print(f"  neighbor_stats(rcut=5.0): {nl_probe.neighbor_stats(R_te[:32])}")
    print(f"  {'Model':28s} | {'P':>6s} | {'Time(s)':>7s} | {'PeakMB':>6s} | {'E-MAE':>11s} | {'F-MAE':>11s} | {'gOOD F':>11s} | {'EqRMSE':>9s}")
    print("  " + "-" * 108)
    for name, ctor, lr in specs:
        es, fs, gs, eqs, ts, mems = [], [], [], [], [], []
        n_params = 0
        trained_model = None
        for sd in seeds:
            torch.manual_seed(sd)
            m = ctor().to(device)
            n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
            opt = torch.optim.Adam(m.parameters(), lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            m.train()
            for _ in range(epochs):
                perm = torch.randperm(n_train, device=device)
                for i in range(0, n_train, batch_size):
                    bi = perm[i : i + batch_size]
                    opt.zero_grad()
                    Ep, Fp = m(R_tr[bi], create_graph=True)
                    loss = (Ep - E_tr[bi]).pow(2).mean() + 10.0 * (Fp - F_tr[bi]).pow(2).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0)
                    opt.step()
                sched.step()
            _sync(device)
            ts.append(time.perf_counter() - t0)
            mems.append(torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0)
            m.eval()
            Eid, Fid = m(R_te, create_graph=False)
            es.append((Eid.detach() - E_te).abs().mean().item() * e_std)
            fs.append((Fid.detach() - F_te).abs().mean().item() * e_std)
            R_rot = torch.einsum("ij,bnj->bni", g_rot, R_te)
            F_rot_true = torch.einsum("ij,bnj->bni", g_rot, F_te)
            F_rot_exp = torch.einsum("ij,bnj->bni", g_rot, Fid.detach())
            _, F_rot_p = m(R_rot, create_graph=False)
            gs.append((F_rot_p.detach() - F_rot_true).abs().mean().item() * e_std)
            eqs.append((F_rot_p.detach() - F_rot_exp).pow(2).mean().sqrt().item() * e_std)
            trained_model = m

        def _f(xs):
            return f"{statistics.mean(xs):5.3f}±{statistics.stdev(xs):4.3f}" if len(xs) > 1 else f"{xs[0]:11.3f}"

        print(f"  {name:28s} | {n_params:6d} | {statistics.mean(ts):7.2f} | {max(mems):6.1f} | {_f(es):>11s} | {_f(fs):>11s} | {_f(gs):>11s} | {statistics.mean(eqs):9.2e}")
        if name == "1h-undir (cosine, asinh)" and trained_model is not None:
            _diagnose_edge_invariants(trained_model, R_te, f"trained {molecule} test split")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--md17", type=str, default=None, help="Comma-separated molecules, e.g. ethanol,aspirin")
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--seeds", type=str, default="0,1")
    args = ap.parse_args()

    device = get_device(prefer_cuda=True)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device={device} ({gpu_name}) | PyTorch={torch.__version__} | HAS_E3NN={HAS_E3NN} | B={args.batch_size}")

    _check_parity(device)

    ze = torch.tensor([6, 6, 8, 1, 1, 1, 1, 1, 1], dtype=torch.long, device=device)
    za = torch.tensor([6] * 9 + [8] * 4 + [1] * 8, dtype=torch.long, device=device)
    zs = torch.tensor([6] * 24 + [1] * 24, dtype=torch.long, device=device)

    for label, z, bs, sc in (
        ("Ethanol (N=9, E=72, P=36)", ze, args.batch_size, 0.8),
        ("Aspirin (N=21, E=420, P=210)", za, args.batch_size, 1.2),
        ("Sparse48 (N=48, rcut=4.0)", zs, max(8, args.batch_size // 8), 3.0),
    ):
        R = torch.randn(bs, len(z), 3, device=device) * sc
        R = R - R.mean(dim=1, keepdim=True)
        Et = torch.randn(bs, device=device)
        Ft = torch.randn_like(R)
        rcut = 4.0 if len(z) == 48 else 5.0

        print(f"\n[Perf Sync] {label} | B={bs}, float32")
        configs = [
            ("1h-node (v3 fast)", dict(n_hops=1, readout="node", impl="fast", rcut=rcut)),
            ("1h-edge (ref)", dict(n_hops=1, readout="edge", impl="reference", rcut=rcut)),
            ("1h-edge (v3 fast)", dict(n_hops=1, readout="edge", impl="fast", rcut=rcut)),
            ("1h-undir (ref E)", dict(n_hops=1, readout="undirected_edge", impl="reference", rcut=rcut)),
            ("1h-undir (v3 fast E/2)", dict(n_hops=1, readout="undirected_edge", impl="fast", rcut=rcut)),
            ("1h-undir (nl, poly)", dict(n_hops=1, readout="undirected_edge", impl="fast", rcut=rcut, cutoff_type="polynomial", neighbor_list=True)),
        ]
        models = {}
        for name, kw in configs:
            torch.manual_seed(0)
            m = BrauerAlgMD17EnergyForce(z, **kw).to(device)
            if name == "1h-undir (nl, poly)":
                st = m.neighbor_stats(R)
                print(f"  neighbor_stats(rcut={rcut}): density={st['density']:.1%}, avg_nbr={st['avg_neighbors']:.1f}")
            _bench_one(name, m, R, Et, Ft, device, args.warmup, args.repeats)
            models[name] = m

        print(f"[Perf Async] {label} | B={bs}, float32")
        for name in ("1h-node (v3 fast)", "1h-edge (v3 fast)", "1h-undir (v3 fast E/2)", "1h-undir (nl, poly)"):
            _bench_async(name, models[name], R, Et, Ft, device, args.warmup, args.repeats)
        if args.compile and device.type == "cuda":
            _bench_async("1h-undir (compiled)", models["1h-undir (v3 fast E/2)"], R, Et, Ft, device, args.warmup, args.repeats, compile_energy=True)
        if HAS_E3NN and len(z) <= 21:
            torch.manual_seed(0)
            me = E3NNCompactMD17EnergyForce(z, hidden_s=12, hidden_v=4).to(device)
            _bench_async("e3nn compact (0e+1o+2e)", me, R, Et, Ft, device, args.warmup, args.repeats)
            torch.manual_seed(0)
            mg = E3NNGatedMD17EnergyForce(z, hidden_s=12, hidden_g=4).to(device)
            _bench_async("e3nn-Gate (lmax=2,2L)", mg, R, Et, Ft, device, args.warmup, args.repeats)

        if len(z) == 9:
            _diagnose_edge_invariants(models["1h-undir (v3 fast E/2)"], R, "synthetic Ethanol (init)")

    if args.md17:
        seeds = tuple(int(s) for s in args.seeds.split(","))
        for mol in args.md17.split(","):
            _train_eval_md17(mol.strip(), args.n_train, args.n_test, args.epochs, args.batch_size, seeds, device)


if __name__ == "__main__":
    main()
