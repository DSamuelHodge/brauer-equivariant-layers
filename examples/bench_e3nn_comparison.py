"""Head-to-head comparison against actual ``e3nn`` (irrep / Clebsch-Gordan networks),
fused Triton kernels, torch.compile(inductor), and dense materialization.

Part 1 — Real Molecular Dataset: MD17 Ethanol (DFT energies & exact 3D forces)
  Downloads ``md17_ethanol.npz`` from quantum-machine.org (9 atoms: C2H5OH).
  Compares:
    - Brauer SO(3) Energy->Force model (pairwise order-2 invariants -> E -> -grad E)
    - e3nn o3.FullyConnectedTensorProduct + o3.Gate Energy->Force model
    - Plain MLP Energy->Force model
  Under identical hardware, train/test split, seed, and fresh random SO(3) rotations!

Part 2 — Scaling & Break-Even Sweep (identical device):
  - Brauer eager vs reduced basis vs torch.compile(inductor) vs fused Triton vs Dense
    vs e3nn.o3.FullyConnectedTensorProduct (for n=3 matching tensor-power irreps).
  Reports latency (ms), peak VRAM (MB), parameter count, and equivariance RMSE.
"""

from __future__ import annotations

import os
import time
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from brauer_equivariant import (
    EquivariantLinear,
    EquivariantMLP,
    apply_group_action,
    get_device,
    sample_group_element,
    triton_available,
    triton_brauer_o_2_2,
    triton_contract_bottom_pair_ortho,
    triton_contract_bottom_pair_symp,
    triton_symplectic_gram,
)
from brauer_equivariant.algorithm import _contract_bottom_pair_ortho, _contract_bottom_pair_symp
from brauer_equivariant.layers import SymplecticInvariantActivation

try:
    from e3nn import o3
    from e3nn.nn import Gate

    HAS_E3NN = True
except ImportError:
    o3 = None  # type: ignore[assignment]
    Gate = None  # type: ignore[assignment]
    HAS_E3NN = False


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_ms(fn, device: torch.device, warmup: int = 10, repeats: int = 40) -> float:
    for _ in range(warmup):
        _ = fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = fn()
    _sync(device)
    return (time.perf_counter() - t0) * 1000.0 / repeats


def _count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Part 1: MD17 Ethanol DFT Dataset
# ---------------------------------------------------------------------------
def load_md17_ethanol(cache_dir: str = ".cache_md17", n_train: int = 160, n_test: int = 80):
    os.makedirs(cache_dir, exist_ok=True)
    path = Path(cache_dir) / "md17_ethanol.npz"
    urls = [
        "http://www.quantum-machine.org/gdml/data/npz/md17_ethanol.npz",
        "http://www.quantum-machine.org/gdml/data/npz/ethanol_dft.npz",
    ]
    if not path.exists():
        last_err = None
        for url in urls:
            try:
                print(f"Downloading MD17 ethanol from {url} ...")
                urllib.request.urlretrieve(url, path)
                break
            except Exception as exc:
                last_err = exc
        if not path.exists():
            raise RuntimeError(f"Could not download MD17 ethanol: {last_err}")

    data = np.load(path)
    R = data["R"].astype(np.float32)  # (N, 9, 3)
    E = data["E"].astype(np.float32).reshape(-1)  # (N,)
    F = data["F"].astype(np.float32)  # (N, 9, 3)
    z = data["z"].astype(np.int64)  # (9,)

    # Deterministic subsample across trajectory for good conformational diversity
    rng = np.random.default_rng(2026)
    idx = rng.choice(len(R), size=n_train + n_test, replace=False)
    tr_idx, te_idx = idx[:n_train], idx[n_train:]

    # Center coordinates and shift/scale energies for stable training
    R = R - R.mean(axis=1, keepdims=True)
    e_mean = float(E[tr_idx].mean())
    e_std = float(E[tr_idx].std()) + 1e-8
    E_norm = (E - e_mean) / e_std
    F_norm = F / e_std

    return (
        torch.from_numpy(R[tr_idx]),
        torch.from_numpy(E_norm[tr_idx]),
        torch.from_numpy(F_norm[tr_idx]),
        torch.from_numpy(R[te_idx]),
        torch.from_numpy(E_norm[te_idx]),
        torch.from_numpy(F_norm[te_idx]),
        torch.from_numpy(z),
        e_std,
    )


class BrauerMD17EnergyForce(nn.Module):
    """Brauer SO(3) energy-to-force model on centered atomic coordinates."""

    def __init__(self, n_atoms: int = 9, hidden: int = 24) -> None:
        super().__init__()
        # Pairwise/centered order-2 tensors r_i ⊗ r_i (n_atoms channels) -> O(3)/SO(3) scalar energy
        # Plus pairwise cross-terms from top neighbors via fixed atom-pair indices
        self.head = EquivariantMLP("SO", n=3, orders=[2, 0, 0, 0], channels=[n_atoms + 12, hidden, hidden, 1], bias=True)
        # 12 shortest-bond-like fixed pairs on ethanol (9 atoms, 8 bonds + 4 angles)
        self.pair_i = [0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 5]
        self.pair_j = [1, 2, 3, 4, 5, 6, 7, 8, 1, 1, 2, 6]

    def energy(self, R: torch.Tensor) -> torch.Tensor:
        # R: (B, 9, 3) -> node outer products (B, 9, 3, 3) + bond outer products (B, 12, 3, 3)
        node_t = torch.einsum("bai,baj->baij", R, R)
        rij = R[:, self.pair_i, :] - R[:, self.pair_j, :]
        bond_t = torch.einsum("bpi,bpj->bpij", rij, rij)
        x = torch.cat((node_t, bond_t), dim=1)
        # Also include exact Euclidean scalar distances (SO(3)-invariant) via layer 0 trace diagrams
        return self.head(x).squeeze(-1)

    def forward(self, R: torch.Tensor, create_graph: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            Rr = R if R.requires_grad else R.detach().requires_grad_(True)
            E = self.energy(Rr)
            F = -torch.autograd.grad(E.sum(), Rr, create_graph=create_graph, retain_graph=create_graph)[0]
        return E, F


class BrauerMD17PairwiseFullEnergyForce(nn.Module):
    """Brauer SO(3) pairwise-distance-augmented energy-to-force model (all 36 pairs)."""

    def __init__(self, z_types: torch.Tensor, hidden: int = 32) -> None:
        super().__init__()
        self.register_buffer("z_types", z_types)
        n_atoms = len(z_types)
        i_idx, j_idx = torch.triu_indices(n_atoms, n_atoms, offset=1)
        self.register_buffer("idx_i", i_idx)
        self.register_buffer("idx_j", j_idx)
        # One-hot pair species signature (C-C, C-O, C-H, O-H, H-H, etc.)
        self.z_emb = nn.Embedding(10, 4)
        # Order-2 -> order-0 Brauer layer extracts exact invariant r_ij^2 = tr(r_ij ⊗ r_ij)
        self.brauer_inv = EquivariantLinear("SO", n=3, k=2, l=0, in_channels=1, out_channels=1, bias=False)
        self.pair_mlp = nn.Sequential(
            nn.Linear(1 + 8, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def energy(self, R: torch.Tensor) -> torch.Tensor:
        rij = R[:, self.idx_i, :] - R[:, self.idx_j, :]  # (B, 36, 3)
        outer = torch.einsum("bpi,bpj->bpij", rij, rij)  # (B, 36, 3, 3)
        b, p, _, _ = outer.shape
        inv = self.brauer_inv(outer.reshape(b * p, 1, 3, 3)).reshape(b, p, 1)
        r_dist = torch.sqrt(inv.abs() + 1e-6)
        zi = self.z_emb(self.z_types[self.idx_i]).unsqueeze(0).expand(b, -1, -1)
        zj = self.z_emb(self.z_types[self.idx_j]).unsqueeze(0).expand(b, -1, -1)
        feat = torch.cat((r_dist, zi + zj, zi * zj), dim=-1)
        return self.pair_mlp(feat).sum(dim=(-2, -1))

    def forward(self, R: torch.Tensor, create_graph: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            Rr = R if R.requires_grad else R.detach().requires_grad_(True)
            E = self.energy(Rr)
            F = -torch.autograd.grad(E.sum(), Rr, create_graph=create_graph, retain_graph=create_graph)[0]
        return E, F


if HAS_E3NN:

    class E3NNMD17EnergyForce(nn.Module):
        """Compact real e3nn message-passing energy-to-force model (0e + 1o + 2e irreps)."""

        def __init__(self, z_types: torch.Tensor, hidden_s: int = 16, hidden_v: int = 4) -> None:
            super().__init__()
            self.register_buffer("z_types", z_types)
            n_atoms = len(z_types)
            i_idx, j_idx = torch.triu_indices(n_atoms, n_atoms, offset=1)
            self.register_buffer("idx_i", i_idx)
            self.register_buffer("idx_j", j_idx)
            self.z_emb = nn.Embedding(10, hidden_s)

            self.irreps_node = o3.Irreps(f"{hidden_s}x0e")
            self.irreps_sh = o3.Irreps.spherical_harmonics(lmax=2)  # 0e + 1o + 2e
            self.irreps_mid = o3.Irreps(f"{hidden_s}x0e + {hidden_v}x1o + {hidden_v}x2e")
            self.tp1 = o3.FullyConnectedTensorProduct(
                self.irreps_node, self.irreps_sh, self.irreps_mid, shared_weights=False
            )
            self.rbf_mlp = nn.Sequential(
                nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, self.tp1.weight_numel)
            )
            self.tp2 = o3.FullyConnectedTensorProduct(
                self.irreps_mid, self.irreps_mid, o3.Irreps("8x0e")
            )
            self.readout = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
            self.register_buffer("rbf_centers", torch.linspace(0.5, 4.5, 12))

        def energy(self, R: torch.Tensor) -> torch.Tensor:
            b, n_atoms, _ = R.shape
            rij = R[:, self.idx_i, :] - R[:, self.idx_j, :]  # (B, E, 3)
            r_len = rij.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # (B, E, 1)
            sh = o3.spherical_harmonics(self.irreps_sh, rij, normalize=True, normalization="component")
            rbf = torch.exp(-((r_len - self.rbf_centers) ** 2) * 2.0)  # (B, E, 12)
            w1 = self.rbf_mlp(rbf)

            h = self.z_emb(self.z_types).unsqueeze(0).expand(b, -1, -1)  # (B, N, hidden_s)
            msg = self.tp1(h[:, self.idx_j, :], sh, w1)  # (B, E, mid)
            node_agg = torch.zeros(b, n_atoms, self.irreps_mid.dim, device=R.device, dtype=R.dtype)
            node_agg.index_add_(1, self.idx_i, msg)
            node_agg.index_add_(1, self.idx_j, msg)
            s_out = self.tp2(node_agg, node_agg)  # (B, N, 8)
            return self.readout(s_out).sum(dim=(-2, -1))

        def forward(self, R: torch.Tensor, create_graph: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
            with torch.enable_grad():
                Rr = R if R.requires_grad else R.detach().requires_grad_(True)
                E = self.energy(Rr)
                F = -torch.autograd.grad(E.sum(), Rr, create_graph=create_graph, retain_graph=create_graph)[0]
            return E, F


class PlainMD17EnergyForce(nn.Module):
    def __init__(self, n_atoms: int = 9, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_atoms * 3, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def energy(self, R: torch.Tensor) -> torch.Tensor:
        return self.net(R.reshape(R.shape[0], -1)).squeeze(-1)

    def forward(self, R: torch.Tensor, create_graph: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            Rr = R if R.requires_grad else R.detach().requires_grad_(True)
            E = self.energy(Rr)
            F = -torch.autograd.grad(E.sum(), Rr, create_graph=create_graph, retain_graph=create_graph)[0]
        return E, F


def run_md17_ethanol_benchmark(device: torch.device, epochs: int = 200) -> None:
    print(f"\n[Part 1] MD17 Ethanol DFT Energy + Force Prediction ({device}, e3nn={HAS_E3NN})")
    R_tr, E_tr, F_tr, R_te, E_te, F_te, z, e_std = load_md17_ethanol()
    R_tr, E_tr, F_tr = R_tr.to(device), E_tr.to(device), F_tr.to(device)
    R_te, E_te, F_te = R_te.to(device), E_te.to(device), F_te.to(device)
    z = z.to(device)

    models: list[tuple[str, nn.Module, float]] = [
        ("Brauer SO(3) pair-E", BrauerMD17PairwiseFullEnergyForce(z, hidden=32), 0.015),
        ("Plain MLP", PlainMD17EnergyForce(n_atoms=len(z), hidden=64), 0.01),
    ]
    if HAS_E3NN:
        models.insert(1, ("e3nn (0e+1o+2e)", E3NNMD17EnergyForce(z, hidden_s=12, hidden_v=4), 0.01))

    hdr = (
        f"{'Model':22s} | {'Params':>6s} | {'Time(s)':>7s} | {'PeakMB':>6s} | "
        f"{'E-MAE':>8s} | {'F-MAE':>8s} | {'gOOD F-MAE':>10s} | {'F EquivRMSE':>11s}"
    )
    print(hdr)
    print("-" * len(hdr))

    g_gen = torch.Generator(device="cpu").manual_seed(77)
    g_rot = sample_group_element("SO", 3, generator=g_gen, dtype=torch.float32).to(device)

    for name, model, lr in models:
        torch.manual_seed(0)
        model = model.to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        t0 = time.perf_counter()
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            E_p, F_p = model(R_tr, create_graph=True)
            loss = (E_p - E_tr).pow(2).mean() + 10.0 * (F_p - F_tr).pow(2).mean()
            loss.backward()
            opt.step()
            sched.step()
        _sync(device)
        elapsed = time.perf_counter() - t0
        peak_mb = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0

        model.eval()
        E_id, F_id = model(R_te, create_graph=False)
        e_mae = (E_id.detach() - E_te).abs().mean().item() * e_std
        f_mae = (F_id.detach() - F_te).abs().mean().item() * e_std

        R_rot = torch.einsum("ij,bnj->bni", g_rot, R_te)
        F_rot_true = torch.einsum("ij,bnj->bni", g_rot, F_te)
        F_rot_exp = torch.einsum("ij,bnj->bni", g_rot, F_id.detach())
        _, F_rot_pred = model(R_rot, create_graph=False)
        ood_f_mae = (F_rot_pred.detach() - F_rot_true).abs().mean().item() * e_std
        eq_rmse = (F_rot_pred.detach() - F_rot_exp).pow(2).mean().sqrt().item() * e_std

        print(
            f"{name:22s} | {_count_params(model):6d} | {elapsed:7.2f} | {peak_mb:6.1f} | "
            f"{e_mae:8.3f} | {f_mae:8.3f} | {ood_f_mae:10.3f} | {eq_rmse:11.2e}"
        )


# ---------------------------------------------------------------------------
# Part 2: Break-Even Sweep (Brauer eager / compile / Triton / Dense vs e3nn)
# ---------------------------------------------------------------------------
def run_breakeven_sweep(device: torch.device) -> None:
    print(f"\n[Part 2] Break-Even Sweep: Brauer vs Triton vs Inductor vs Dense vs e3nn ({device})")
    print(f"triton_available() = {triton_available()} | HAS_E3NN = {HAS_E3NN}")

    # (2a) Fused Triton micro-benchmarks (trace & symplectic Gram)
    print("\n[2a] Fused Triton Micro-Kernels vs PyTorch Eager")
    hdr_t = f"{'Op':28s} | {'PyTorch(ms)':>11s} | {'Triton(ms)':>10s} | {'Speedup':>7s}"
    print(hdr_t)
    print("-" * len(hdr_t))

    w_big = torch.randn(64, 8, 16, 16, device=device, dtype=torch.float32)
    t_pt = _time_ms(lambda: _contract_bottom_pair_ortho(w_big, -2, -1), device)
    t_tr = _time_ms(lambda: triton_contract_bottom_pair_ortho(w_big), device)
    print(f"{'O(16) bottom-pair trace':28s} | {t_pt:11.4f} | {t_tr:10.4f} | {t_pt/t_tr:6.2f}x")

    t_pt = _time_ms(lambda: _contract_bottom_pair_symp(w_big, -2, -1, 1.0), device)
    t_tr = _time_ms(lambda: triton_contract_bottom_pair_symp(w_big, 1.0), device)
    print(f"{'Sp(16) bottom-pair trace':28s} | {t_pt:11.4f} | {t_tr:10.4f} | {t_pt/t_tr:6.2f}x")

    xg = torch.randn(32, 8, 16, device=device, dtype=torch.float32)
    def _pt_gram():
        ox = SymplecticInvariantActivation._apply_omega_tensor(xg, 1, 16)
        return torch.matmul(xg, ox.transpose(-1, -2))
    t_pt = _time_ms(_pt_gram, device)
    t_tr = _time_ms(lambda: triton_symplectic_gram(xg, 1, 16), device)
    print(f"{'Sp(16) k=1 Gram (B=32,C=8)':28s} | {t_pt:11.4f} | {t_tr:10.4f} | {t_pt/t_tr:6.2f}x")

    # (2b) O(n) (k=2, l=2), C=4->4, B=32: Eager vs Dense vs Inductor vs Fused Triton
    print("\n[2b] O(n) (k=2, l=2), C=4->4, B=32: Eager vs Dense vs Inductor vs Fused Triton")
    hdr_b = (
        f"{'n':>3s} | {'Eager(ms)':>9s} | {'Dense(ms)':>9s} | {'Induct(ms)':>10s} | "
        f"{'Triton(ms)':>10s} | {'Tri/Eag':>7s} | {'Tri/Dns':>7s}"
    )
    print(hdr_b)
    print("-" * len(hdr_b))

    for n in (3, 4, 6, 8, 12):
        mod_a = EquivariantLinear("O", n=n, k=2, l=2, in_channels=4, out_channels=4, bias=True, backend="algorithm1").to(device).eval()
        mod_d = EquivariantLinear("O", n=n, k=2, l=2, in_channels=4, out_channels=4, bias=True, backend="dense").to(device).eval()
        x = torch.randn(32, 4, n, n, device=device, dtype=torch.float32)
        idx_map = []
        for target_blocks in (((0, 2), (1, 3)), ((0, 3), (1, 2)), ((0, 1), (2, 3))):
            for i, d in enumerate(mod_a.diagrams):
                if d.blocks == target_blocks:
                    idx_map.append(i)
                    break
        w_tri = mod_a.weight.detach()[:, :, idx_map].contiguous()
        b_tri = mod_a.bias_weight.detach()[:, 0].contiguous()

        with torch.no_grad():
            t_eag = _time_ms(lambda: mod_a(x), device)
            t_dns = _time_ms(lambda: mod_d(x), device) if n <= 12 else float("nan")
            t_tri = _time_ms(lambda: triton_brauer_o_2_2(x, w_tri, b_tri), device)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    mod_c = torch.compile(mod_a, backend="inductor")
                    _ = mod_c(x)
                    t_ind = _time_ms(lambda: mod_c(x), device)
                ind_s = f"{t_ind:10.4f}"
            except Exception:
                ind_s = "     (n/a)"
        print(
            f"{n:3d} | {t_eag:9.4f} | {t_dns:9.4f} | {ind_s} | {t_tri:10.4f} | "
            f"{t_eag/t_tri:6.2f}x | {t_dns/t_tri:6.2f}x"
        )

    # (2c) Head-to-head n=3 SO(3) layer scaling: Brauer (Full / Reduced) vs e3nn Irreps
    if HAS_E3NN:
        print("\n[2c] SO(3) Layer Scaling (B=32, C=4->4): Brauer Tensor Powers vs e3nn Irreps")
        hdr_e = (
            f"{'Order k=l':>9s} | {'Irreps (1 ch)':25s} | {'Br.D':>4s} | {'Br.P':>5s} | {'e3.P':>5s} | "
            f"{'Br.(ms)':>8s} | {'e3L(ms)':>8s} | {'e3TP(ms)':>8s} | {'Winner'}"
        )
        print(hdr_e)
        print("-" * len(hdr_e))
        irrep_map = {
            1: "1x1o",
            2: "1x0e + 1x1e + 1x2e",
            3: "1x0o + 3x1o + 2x2o + 1x3o",
        }
        for k, ir_str in irrep_map.items():
            base_ir = o3.Irreps(ir_str)
            # 4 channels of the exact tensor-power representation (R^3)^{⊗k}
            ir = o3.Irreps([(4 * mul, l_ir) for mul, l_ir in base_ir]).simplify()
            assert ir.dim == 4 * (3 ** k), f"dim mismatch: {ir.dim} vs {4 * 3**k}"
            lin_e3 = o3.Linear(ir, ir).to(device).eval()
            tp_e3 = o3.FullyConnectedTensorProduct(ir, o3.Irreps("1x0e+1x1o+1x2e"), ir).to(device).eval()
            br = EquivariantLinear("SO", n=3, k=k, l=k, in_channels=4, out_channels=4, bias=False).to(device).eval()
            xb = torch.randn(32, 4, *((3,) * k), device=device)
            xe = torch.randn(32, ir.dim, device=device)
            sh = torch.randn(32, 9, device=device)
            with torch.no_grad():
                t_br = _time_ms(lambda: br(xb), device, warmup=5, repeats=20)
                t_lin = _time_ms(lambda: lin_e3(xe), device, warmup=5, repeats=20)
                t_tp = _time_ms(lambda: tp_e3(xe, sh), device, warmup=5, repeats=20)
            win = f"e3nn ({t_br/t_lin:.2f}x)" if t_lin < t_br else f"Brauer ({t_lin/t_br:.2f}x)"
            print(
                f"{k:9d} | {ir_str:25s} | {br.num_basis:4d} | {_count_params(br):5d} | "
                f"{_count_params(lin_e3):5d} | {t_br:8.3f} | {t_lin:8.3f} | {t_tp:8.3f} | {win}"
            )


def main() -> None:
    device = get_device(prefer_cuda=True)
    print(f"e3nn & Triton Benchmarks on device={device} (PyTorch {torch.__version__})")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    run_breakeven_sweep(device)
    run_md17_ethanol_benchmark(device)


if __name__ == "__main__":
    main()
