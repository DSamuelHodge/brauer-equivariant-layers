"""Medium-scale symplectic benchmarks comparing Brauer Sp(4) (old gram-gate vs new
Weyl-FFT channel-mix vs HNN) against published symplectic baselines:
  - LA-SympNet & G-SympNet (Jin et al., Neural Networks 2020)
  - SympGNN (pairwise Hamiltonian message-passing GNN)
  - Plain HNN (Greydanus et al., NeurIPS 2019)
  - Plain MLP

Two complementary systems:
  1. Coupled N=8 particle Sp(4)-invariant anharmonic chain (32D phase space, global Sp(4) symmetry).
  2. Canonical 2-mode Henon-Heiles system (classic published SympNets/HNN benchmark; NOT Sp(4)-symmetric).
     Included intentionally to show where SympNets/HNNs outperform global Sp(4) equivariance.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(_ROOT / "examples"))

from baselines.symplectic import (
    GSympNet,
    LASympNet,
    PlainHNN,
    SympGNN,
    jacobian_symplecticity_error,
)
from brauer_equivariant import (
    EquivariantMLP,
    apply_group_action,
    get_device,
    sample_group_element,
    symplectic_form,
)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def rk4_step(rhs_fn, z: torch.Tensor, dt: float) -> torch.Tensor:
    k1 = rhs_fn(z)
    k2 = rhs_fn(z + 0.5 * dt * k1)
    k3 = rhs_fn(z + 0.5 * dt * k2)
    k4 = rhs_fn(z + dt * k3)
    return z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rk4_rollout(rhs_fn, z0: torch.Tensor, dt: float, steps: int) -> torch.Tensor:
    traj = [z0]
    z = z0
    for _ in range(steps):
        z = rk4_step(rhs_fn, z, dt)
        traj.append(z)
    return torch.stack(traj, dim=0)


# ---------------------------------------------------------------------------
# System 1: N=8 coupled Sp(4)-invariant symplectic chain (32D phase space)
# ---------------------------------------------------------------------------
def chain_edges(n_particles: int) -> tuple[tuple[int, int], ...]:
    edges = []
    for i in range(n_particles):
        edges.append((i, (i + 1) % n_particles))
        edges.append((i, (i + 2) % n_particles))
    # Deduplicate undirected pairs (i < j)
    uniq = sorted({(min(a, b), max(a, b)) for a, b in edges if a != b})
    return tuple(uniq)


def sp4_chain_hamiltonian(z: torch.Tensor, omega: torch.Tensor, edges: tuple[tuple[int, int], ...]) -> torch.Tensor:
    h = z.new_zeros(z.shape[:-2])
    for i, j in edges:
        w = torch.einsum("...a,ab,...b->...", z[..., i, :], omega, z[..., j, :])
        h = h + torch.log1p(w * w) + 0.4 * torch.sin(w)
    return h


def sp4_chain_vector_field(z: torch.Tensor, omega: torch.Tensor, edges: tuple[tuple[int, int], ...]) -> torch.Tensor:
    dz = torch.zeros_like(z)
    for i, j in edges:
        zi, zj = z[..., i, :], z[..., j, :]
        w = torch.einsum("...a,ab,...b->...", zi, omega, zj).unsqueeze(-1)
        c = 2.0 * w / (1.0 + w * w) + 0.4 * torch.cos(w)
        # Omega @ (Omega zj) = -zj, Omega @ (-Omega zi) = +zi
        dz[..., i, :] = dz[..., i, :] - c * zj
        dz[..., j, :] = dz[..., j, :] + c * zi
    return dz


class BrauerChainHNN(nn.Module):
    """Brauer Sp(4) HNN operating over all graph edge pairs z_i ⊗ z_j -> scalar H."""

    def __init__(self, omega: torch.Tensor, edges: tuple[tuple[int, int], ...]) -> None:
        super().__init__()
        self.register_buffer("omega", omega)
        self.edges = edges
        self.idx_i = [e[0] for e in edges]
        self.idx_j = [e[1] for e in edges]
        self.energy_net = EquivariantMLP(
            "Sp", n=4, orders=[2, 0, 0, 0], channels=[len(edges), 16, 16, 1], bias=True
        )

    def energy(self, z: torch.Tensor) -> torch.Tensor:
        zi = z[:, self.idx_i, :]
        zj = z[:, self.idx_j, :]
        pairs = torch.einsum("bea,bec->beac", zi, zj)
        return self.energy_net(pairs).squeeze(-1)

    def forward(self, z: torch.Tensor, create_graph: bool | None = None) -> torch.Tensor:
        with torch.enable_grad():
            zr = z if z.requires_grad else z.detach().requires_grad_(True)
            h = self.energy(zr)
            cg = self.training if create_graph is None else create_graph
            grad_z = torch.autograd.grad(
                h.sum(), zr, create_graph=cg, retain_graph=cg
            )[0]
        return torch.einsum("ij,...pj->...pi", self.omega, grad_z)


class PlainChainMLP(nn.Module):
    def __init__(self, n_particles: int, dim: int = 4, hidden: int = 64) -> None:
        super().__init__()
        self.tail = (n_particles, dim)
        total = n_particles * dim
        self.net = nn.Sequential(
            nn.Linear(total, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, total),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z.reshape(z.shape[0], -1)).reshape(z.shape[0], *self.tail)


@dataclass
class SymplecticRow:
    system: str
    model: str
    kind: str
    params: int
    train_s: float
    step_mse: float
    ood_mse: float
    equiv_rmse: float
    symp_err: float
    rollout_mse: float
    energy_drift: float


def run_sp4_chain_benchmark(device: torch.device, n_particles: int = 8) -> list[SymplecticRow]:
    omega = symplectic_form(4, device=device, dtype=torch.float32)
    omega_full = torch.block_diag(*([omega] * n_particles))
    edges = chain_edges(n_particles)
    dt, steps = 0.05, 40

    gen = torch.Generator().manual_seed(2027)
    n_train, n_test = 160, 96
    z_tr = (torch.randn(n_train, n_particles, 4, generator=gen) * 0.7).to(device)
    z_te = (torch.randn(n_test, n_particles, 4, generator=gen) * 0.7).to(device)
    rhs = lambda s: sp4_chain_vector_field(s, omega, edges)
    dz_tr = rhs(z_tr)
    dz_te = rhs(z_te)
    z_next_tr = rk4_step(rhs, z_tr, dt)
    z_next_te = rk4_step(rhs, z_te, dt)

    n_roll = 24
    z0_roll = z_te[:n_roll]
    true_traj = rk4_rollout(rhs, z0_roll, dt=dt, steps=steps)
    h0_true = sp4_chain_hamiltonian(z0_roll, omega, edges)

    g_gen = torch.Generator(device="cpu").manual_seed(909)
    g_list = [sample_group_element("Sp", 4, generator=g_gen, dtype=torch.float32).to(device) for _ in range(6)]
    jac_samples = z_te[:4]

    specs = [
        ("Brauer Sp(4) HNN", "ode", BrauerChainHNN(omega, edges), 0.02, 300),
        ("Brauer Dir (Gram)", "ode", EquivariantMLP("Sp", 4, [1, 1, 1, 1], [n_particles, 8, 8, n_particles], bias=False, sp_activation="gram_gate"), 0.02, 300),
        ("Brauer Dir (FFT-Mix)", "ode", EquivariantMLP("Sp", 4, [1, 1, 1, 1], [n_particles, 8, 8, n_particles], bias=False, sp_activation="channel_mix"), 0.02, 300),
        ("LA-SympNet (Jin'20)", "map", LASympNet(half_dim=n_particles * 2, num_layers=6, num_sublayers=3), 0.015, 400),
        ("G-SympNet (Jin'20)", "map", GSympNet(half_dim=n_particles * 2, num_layers=8, width=32), 0.015, 400),
        ("SympGNN", "ode", SympGNN(node_dim=4, omega=omega, hidden=32, edge_index=edges), 0.015, 300),
        ("Plain HNN (Gryd'19)", "ode", PlainHNN(state_dim=n_particles * 4, omega=omega, hidden=48), 0.015, 300),
        ("Plain MLP", "ode", PlainChainMLP(n_particles, dim=4, hidden=64), 0.015, 300),
    ]

    def _call_jac(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if isinstance(m, (BrauerChainHNN, SympGNN, PlainHNN)):
            return m(x, create_graph=True)
        return m(x)

    loss_fn = nn.MSELoss()
    rows: list[SymplecticRow] = []
    for name, kind, model, lr, epochs in specs:
        torch.manual_seed(0)
        model = model.to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        t0 = time.perf_counter()
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            if kind == "ode":
                loss = loss_fn(model(z_tr), dz_tr)
            else:
                loss = loss_fn(model(z_tr), z_next_tr)
            loss.backward()
            opt.step()
            sched.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0

        model.eval()
        if kind == "ode":
            pred_te = model(z_te).detach()
            step_mse = loss_fn(pred_te, dz_te).item()
            pred_traj = rk4_rollout(lambda x: model(x).detach(), z0_roll, dt=dt, steps=steps)
            ood_mses, eq_errs = [], []
            for g in g_list:
                gz = apply_group_action(g, z_te, k=1)
                gp = model(gz).detach()
                ood_mses.append(loss_fn(gp, apply_group_action(g, dz_te, k=1)).item())
                eq_errs.append((gp - apply_group_action(g, pred_te, k=1)).pow(2).mean().sqrt().item())
        else:
            pred_te = model(z_te).detach()
            # Report apples-to-apples effective velocity MSE: ((z_{t+dt} - z_t) / dt)
            step_mse = loss_fn((pred_te - z_te) / dt, (z_next_te - z_te) / dt).item()
            traj = [z0_roll]
            cur = z0_roll
            for _ in range(steps):
                cur = model(cur).detach()
                traj.append(cur)
            pred_traj = torch.stack(traj, dim=0)
            ood_mses, eq_errs = [], []
            for g in g_list:
                gz = apply_group_action(g, z_te, k=1)
                gp = model(gz).detach()
                ood_mses.append(
                    loss_fn((gp - gz) / dt, (apply_group_action(g, z_next_te, k=1) - gz) / dt).item()
                )
                eq_errs.append((gp - apply_group_action(g, pred_te, k=1)).pow(2).mean().sqrt().item())

        symp_err = jacobian_symplecticity_error(
            (lambda s, m=model: rk4_step(lambda x: _call_jac(m, x), s, dt))
            if kind == "ode"
            else (lambda s, m=model: m(s)),
            jac_samples,
            omega_full,
        )
        roll_mse = loss_fn(pred_traj, true_traj).item()
        h_pred = sp4_chain_hamiltonian(pred_traj, omega, edges)
        e_drift = (h_pred - h0_true.unsqueeze(0)).abs().max(dim=0).values.mean().item()

        rows.append(
            SymplecticRow(
                system=f"Sp(4) N={n_particles} chain",
                model=name,
                kind=kind,
                params=count_params(model),
                train_s=elapsed,
                step_mse=step_mse,
                ood_mse=sum(ood_mses) / len(ood_mses),
                equiv_rmse=sum(eq_errs) / len(eq_errs),
                symp_err=symp_err,
                rollout_mse=roll_mse,
                energy_drift=e_drift,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# System 2: Classic 2-mode Henon-Heiles (NOT Sp(4)-equivariant!)
# ---------------------------------------------------------------------------
def hh_hamiltonian(z: torch.Tensor) -> torch.Tensor:
    # Interleaved (q1, p1, q2, p2)
    q1, p1, q2, p2 = z[..., 0], z[..., 1], z[..., 2], z[..., 3]
    return 0.5 * (q1**2 + p1**2 + q2**2 + p2**2) + (q1**2 * q2 - (q2**3) / 3.0)


def hh_vector_field(z: torch.Tensor) -> torch.Tensor:
    # dq/dt = dH/dp, dp/dt = -dH/dq
    q1, p1, q2, p2 = z[..., 0], z[..., 1], z[..., 2], z[..., 3]
    dq1 = p1
    dp1 = -(q1 + 2.0 * q1 * q2)
    dq2 = p2
    dp2 = -(q2 + q1**2 - q2**2)
    return torch.stack((dq1, dp1, dq2, dp2), dim=-1)


def run_henon_heiles_benchmark(device: torch.device) -> list[SymplecticRow]:
    omega4 = symplectic_form(4, device=device, dtype=torch.float32)
    dt, steps = 0.05, 40
    gen = torch.Generator().manual_seed(2028)
    z_tr = (torch.randn(200, 4, generator=gen) * 0.45).to(device)
    z_te = (torch.randn(100, 4, generator=gen) * 0.45).to(device)
    dz_tr = hh_vector_field(z_tr)
    dz_te = hh_vector_field(z_te)
    z_next_tr = rk4_step(hh_vector_field, z_tr, dt)
    z_next_te = rk4_step(hh_vector_field, z_te, dt)

    z0_roll = z_te[:24]
    true_traj = rk4_rollout(hh_vector_field, z0_roll, dt=dt, steps=steps)
    h0_true = hh_hamiltonian(z0_roll)

    class _HHPlainMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(4, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 4)
            )
        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.net(z)

    class _HHBrauerDir(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = EquivariantMLP("Sp", 4, [1, 1, 1], [1, 8, 1], bias=False, sp_activation="channel_mix")
        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.net(z.unsqueeze(1)).squeeze(1)

    specs = [
        ("LA-SympNet (Jin'20)", "map", LASympNet(half_dim=2, num_layers=6, num_sublayers=3), 0.02, 500),
        ("G-SympNet (Jin'20)", "map", GSympNet(half_dim=2, num_layers=8, width=24), 0.02, 500),
        ("Plain HNN (Gryd'19)", "ode", PlainHNN(state_dim=4, omega=omega4, hidden=48), 0.015, 400),
        ("Plain MLP", "ode", _HHPlainMLP(), 0.015, 400),
        ("Brauer Sp(4) Dir*", "ode", _HHBrauerDir(), 0.02, 400),
    ]

    loss_fn = nn.MSELoss()
    rows: list[SymplecticRow] = []
    for name, kind, model, lr, epochs in specs:
        torch.manual_seed(0)
        model = model.to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t0 = time.perf_counter()
        for _ in range(epochs):
            opt.zero_grad()
            if kind == "ode":
                loss = loss_fn(model(z_tr), dz_tr)
            else:
                loss = loss_fn(model(z_tr), z_next_tr)
            loss.backward()
            opt.step()
            sched.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0

        model.eval()
        if kind == "ode":
            step_mse = loss_fn(model(z_te).detach(), dz_te).item()
            pred_traj = rk4_rollout(lambda x: model(x).detach(), z0_roll, dt=dt, steps=steps)
            s_err = jacobian_symplecticity_error(
                lambda x, m=model: rk4_step(
                    lambda u: m(u, create_graph=True) if isinstance(m, PlainHNN) else m(u), x, dt
                ),
                z_te[:4],
                omega4,
            )
        else:
            pred_te = model(z_te).detach()
            step_mse = loss_fn((pred_te - z_te) / dt, (z_next_te - z_te) / dt).item()
            traj = [z0_roll]
            cur = z0_roll
            for _ in range(steps):
                cur = model(cur).detach()
                traj.append(cur)
            pred_traj = torch.stack(traj, dim=0)
            s_err = jacobian_symplecticity_error(lambda x, m=model: m(x), z_te[:4], omega4)

        roll_mse = loss_fn(pred_traj, true_traj).item()
        e_drift = (hh_hamiltonian(pred_traj) - h0_true.unsqueeze(0)).abs().max(dim=0).values.mean().item()
        rows.append(
            SymplecticRow(
                system="Henon-Heiles (non-Sp4)",
                model=name,
                kind=kind,
                params=count_params(model),
                train_s=elapsed,
                step_mse=step_mse,
                ood_mse=float("nan"),
                equiv_rmse=float("nan"),
                symp_err=s_err,
                rollout_mse=roll_mse,
                energy_drift=e_drift,
            )
        )
    return rows


def print_rows(title: str, rows: list[SymplecticRow]) -> None:
    print(f"\n{title}")
    hdr = (
        f"{'Model':21s} | {'Type':>3s} | {'Params':>6s} | {'Time(s)':>7s} | "
        f"{'Step MSE':>9s} | {'g-OOD MSE':>9s} | {'EquivRMSE':>9s} | "
        f"{'SympErr':>9s} | {'RolloutMSE':>10s} | {'E-Drift':>9s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        ood = f"{r.ood_mse:9.2e}" if r.ood_mse == r.ood_mse else "      n/a"
        eq = f"{r.equiv_rmse:9.2e}" if r.equiv_rmse == r.equiv_rmse else "      n/a"
        print(
            f"{r.model:21s} | {r.kind:>3s} | {r.params:6d} | {r.train_s:7.2f} | "
            f"{r.step_mse:9.2e} | {ood} | {eq} | "
            f"{r.symp_err:9.2e} | {r.rollout_mse:10.2e} | {r.energy_drift:9.2e}"
        )


def main() -> None:
    device = get_device(prefer_cuda=True)
    print(f"Symplectic Comparison Benchmarks on device={device} (PyTorch {torch.__version__})")
    r1 = run_sp4_chain_benchmark(device, n_particles=8)
    print_rows("[1] Sp(4) N=8 Coupled Anharmonic Chain (32D Phase Space, RK4 T=2.0, 40 steps)", r1)
    r2 = run_henon_heiles_benchmark(device)
    print_rows("[2] Canonical 2-Mode Henon-Heiles (Non-Sp(4)-Equivariant Control)", r2)
    print("* On Henon-Heiles, single-channel Sp(4) k=1 is provably linear f(z)=c*z (Prop. 3b).")


if __name__ == "__main__":
    main()
