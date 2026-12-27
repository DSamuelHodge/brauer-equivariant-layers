"""Physics & symmetry benchmarks for Brauer's group equivariant neural networks.

Tasks:
  1. Sp(4) 3-particle coupled symplectic Hamiltonian dynamics:
       H(z_1, z_2, z_3) = log(1 + w_12^2) + sin(w_23) + 0.5 * log(1 + w_13^2)
       where w_ab = z_a^T Omega z_b,  dz_a/dt = Omega * grad_{z_a} H(z).
     Compares:
       - Brauer Sp(4) HNN    (orders=[2, 0, 0, 0] on pairwise z_a ⊗ z_b -> H -> Omega grad H)
       - Brauer Sp(4) Direct (orders=[1, 1, 1, 1], channels=[3, 8, 8, 3] using SymplecticInvariantActivation)
       - Plain HNN           (unconstrained scalar MLP -> Omega grad H)
       - Plain MLP           (unconstrained vector-field MLP)
     Measures ID MSE, g-OOD MSE, equivariance RMSE, RK4 rollout MSE, and true energy drift.

  2. SO(3) chiral force dynamics:
       (a) Saturated cross product:  f(u ⊗ v) = (u × v) / (1 + ||u ⊗ v||_F)
           Compares Brauer SO(3) [2, 1, 1] vs [2, 2, 1] vs Plain MLP.
       (b) Biot-Savart-like Lorentz force:  F(r, v) = (v × r) / (1 + ||r||^2)^{3/2}
           given [r ⊗ r, r ⊗ v] (order-2 tensors, no hand-crafted scalar norms).
           Compares Brauer SO(3) [2, 2, 1] vs Brauer O(3) [2, 2, 1] vs Plain MLP.

Uses CUDA automatically if available, falling back cleanly to CPU.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn as nn

from brauer_equivariant import (
    EquivariantMLP,
    apply_group_action,
    get_device,
    sample_group_element,
    symplectic_form,
)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Sp(4) 3-particle symplectic Hamiltonian system
# ---------------------------------------------------------------------------
def sp4_hamiltonian(z: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """Compute H(z_1, z_2, z_3) for z of shape (..., 3, 4)."""
    z1, z2, z3 = z[..., 0, :], z[..., 1, :], z[..., 2, :]
    w12 = torch.einsum("...i,ij,...j->...", z1, omega, z2)
    w23 = torch.einsum("...i,ij,...j->...", z2, omega, z3)
    w13 = torch.einsum("...i,ij,...j->...", z1, omega, z3)
    return torch.log1p(w12 * w12) + torch.sin(w23) + 0.5 * torch.log1p(w13 * w13)


def sp4_vector_field(z: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """Exact Hamiltonian vector field dz/dt = Omega @ grad_z H(z) for z of shape (..., 3, 4)."""
    z1, z2, z3 = z[..., 0, :], z[..., 1, :], z[..., 2, :]
    w12 = torch.einsum("...i,ij,...j->...", z1, omega, z2).unsqueeze(-1)
    w23 = torch.einsum("...i,ij,...j->...", z2, omega, z3).unsqueeze(-1)
    w13 = torch.einsum("...i,ij,...j->...", z1, omega, z3).unsqueeze(-1)

    c12 = 2.0 * w12 / (1.0 + w12 * w12)
    c23 = torch.cos(w23)
    c13 = w13 / (1.0 + w13 * w13)

    # Since Omega^2 = -I and d(z_a^T Omega z_b)/dz_a = Omega z_b:
    #   Omega @ (Omega z_b) = -z_b,  Omega @ (-Omega z_a) = +z_a.
    dz1 = -c12 * z2 - c13 * z3
    dz2 = c12 * z1 - c23 * z3
    dz3 = c23 * z2 + c13 * z1
    return torch.stack((dz1, dz2, dz3), dim=-2)


def rk4_rollout(
    rhs_fn,
    z0: torch.Tensor,
    dt: float,
    steps: int,
) -> torch.Tensor:
    """Integrate dz/dt = rhs_fn(z) with 4th-order Runge-Kutta. Returns (steps+1, *z0.shape)."""
    traj = [z0]
    z = z0
    for _ in range(steps):
        k1 = rhs_fn(z)
        k2 = rhs_fn(z + 0.5 * dt * k1)
        k3 = rhs_fn(z + 0.5 * dt * k2)
        k4 = rhs_fn(z + dt * k3)
        z = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        traj.append(z)
    return torch.stack(traj, dim=0)


class PlainVectorFieldMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, out_shape: tuple[int, ...]) -> None:
        super().__init__()
        self.out_shape = out_shape
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.reshape(x.shape[0], -1)).reshape(x.shape[0], *self.out_shape)


class HamiltonianNet(nn.Module):
    """Wraps a scalar energy network H_theta(z) and returns dz/dt = Omega @ grad_z H_theta(z)."""

    def __init__(self, energy_net: nn.Module, omega: torch.Tensor, pairwise_order2: bool) -> None:
        super().__init__()
        self.energy_net = energy_net
        self.register_buffer("omega", omega)
        self.pairwise_order2 = pairwise_order2

    def energy(self, z: torch.Tensor) -> torch.Tensor:
        if self.pairwise_order2:
            # Build all 9 pairwise outer products z_a ⊗ z_b as order-2 channels (no pair selection bias)
            pairs = torch.einsum("bpi,bqj->bpqij", z, z).reshape(z.shape[0], 9, 4, 4)
            return self.energy_net(pairs).squeeze(-1)
        return self.energy_net(z.reshape(z.shape[0], -1)).squeeze(-1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            z_req = z if z.requires_grad else z.detach().requires_grad_(True)
            h = self.energy(z_req)
            grad_z = torch.autograd.grad(
                h.sum(), z_req, create_graph=self.training, retain_graph=self.training
            )[0]
        return torch.einsum("ij,...pj->...pi", self.omega, grad_z)


@dataclass
class Sp4Result:
    model_name: str
    params: int
    train_sec: float
    id_mse: float
    ood_group_mse: float
    equiv_err: float
    rollout_mse: float
    energy_drift: float


def run_sp4_hamiltonian(device: torch.device) -> list[Sp4Result]:
    omega = symplectic_form(4, device=device, dtype=torch.float32)
    gen = torch.Generator().manual_seed(2026)

    n_train, n_test = 160, 128
    z_tr = torch.randn(n_train, 3, 4, generator=gen).to(device)
    dz_tr = sp4_vector_field(z_tr, omega)
    z_te = torch.randn(n_test, 3, 4, generator=gen).to(device)
    dz_te = sp4_vector_field(z_te, omega)

    # Reference RK4 trajectories on a subset for rollout & energy drift evaluation
    n_roll, dt, steps = 32, 0.05, 40
    z0_roll = z_te[:n_roll]
    true_traj = rk4_rollout(lambda s: sp4_vector_field(s, omega), z0_roll, dt=dt, steps=steps)
    h0_true = sp4_hamiltonian(z0_roll, omega)

    # Pre-sample 8 fresh Sp(4) elements for g-OOD evaluation
    g_gen = torch.Generator(device="cpu").manual_seed(777)
    g_list = [sample_group_element("Sp", 4, generator=g_gen, dtype=torch.float32).to(device) for _ in range(8)]

    def make_models() -> list[tuple[str, nn.Module, float, int]]:
        torch.manual_seed(0)
        brauer_h_energy = EquivariantMLP("Sp", n=4, orders=[2, 0, 0, 0], channels=[9, 16, 16, 1], bias=True)
        brauer_hnn = HamiltonianNet(brauer_h_energy, omega, pairwise_order2=True)

        torch.manual_seed(1)
        brauer_direct = EquivariantMLP("Sp", n=4, orders=[1, 1, 1, 1], channels=[3, 8, 8, 3], bias=False)

        torch.manual_seed(2)
        plain_h_energy = nn.Sequential(
            nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        plain_hnn = HamiltonianNet(plain_h_energy, omega, pairwise_order2=False)

        torch.manual_seed(3)
        plain_mlp = PlainVectorFieldMLP(in_dim=12, hidden=32, out_dim=12, out_shape=(3, 4))

        return [
            ("Brauer Sp(4) HNN", brauer_hnn, 0.02, 500),
            ("Brauer Sp(4) Dir", brauer_direct, 0.02, 500),
            ("Plain HNN", plain_hnn, 0.015, 500),
            ("Plain MLP", plain_mlp, 0.015, 500),
        ]

    loss_fn = nn.MSELoss()
    results: list[Sp4Result] = []
    for name, model, lr, epochs in make_models():
        model = model.to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        t0 = time.perf_counter()
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            pred = model(z_tr)
            loss = loss_fn(pred, dz_tr)
            loss.backward()
            opt.step()
            sched.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0

        model.eval()
        pred_id = model(z_te).detach()
        id_mse = loss_fn(pred_id, dz_te).item()

        ood_mses, eq_errs = [], []
        for g in g_list:
            gz = apply_group_action(g, z_te, k=1)
            gdz_true = apply_group_action(g, dz_te, k=1)
            gdz_exp = apply_group_action(g, pred_id, k=1)
            gdz_act = model(gz).detach()
            ood_mses.append(loss_fn(gdz_act, gdz_true).item())
            eq_errs.append((gdz_act - gdz_exp).pow(2).mean().sqrt().item())

        pred_traj = rk4_rollout(lambda s: model(s).detach(), z0_roll, dt=dt, steps=steps)
        rollout_mse = loss_fn(pred_traj, true_traj).item()
        h_pred_traj = sp4_hamiltonian(pred_traj, omega)
        energy_drift = (h_pred_traj - h0_true.unsqueeze(0)).abs().max(dim=0).values.mean().item()

        results.append(
            Sp4Result(
                model_name=name,
                params=count_params(model),
                train_sec=elapsed,
                id_mse=id_mse,
                ood_group_mse=sum(ood_mses) / len(ood_mses),
                equiv_err=sum(eq_errs) / len(eq_errs),
                rollout_mse=rollout_mse,
                energy_drift=energy_drift,
            )
        )
    return results


# ---------------------------------------------------------------------------
# SO(3) chiral force benchmarks
# ---------------------------------------------------------------------------
@dataclass
class So3Result:
    task: str
    model_name: str
    params: int
    train_sec: float
    id_mse: float
    ood_group_mse: float
    equiv_err: float


def _train_eval_so3(
    task: str,
    model_name: str,
    model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    device: torch.device,
    lr: float = 0.03,
    epochs: int = 400,
) -> So3Result:
    model = model.to(device)
    params = count_params(model)
    has_active_path = params > 0 and model(x_tr[:1]).requires_grad
    if not has_active_path:
        # e.g. O(3) has zero (2, 1)-diagrams, so the output is identically zero
        zero_mse = (y_te ** 2).mean().item()
        return So3Result(task, model_name, params, 0.0, zero_mse, zero_mse, 0.0)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()

    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(x_tr), y_tr)
        loss.backward()
        opt.step()
        sched.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        pred_id = model(x_te)
        id_mse = loss_fn(pred_id, y_te).item()
        g_gen = torch.Generator(device="cpu").manual_seed(888)
        ood_mses, eq_errs = [], []
        for _ in range(8):
            g = sample_group_element("SO", 3, generator=g_gen, dtype=torch.float32).to(device)
            gx = apply_group_action(g, x_te, k=2)
            gy = apply_group_action(g, y_te, k=1)
            gp_exp = apply_group_action(g, pred_id, k=1)
            gp_act = model(gx)
            ood_mses.append(loss_fn(gp_act, gy).item())
            eq_errs.append((gp_act - gp_exp).pow(2).mean().sqrt().item())

    return So3Result(
        task=task,
        model_name=model_name,
        params=params,
        train_sec=elapsed,
        id_mse=id_mse,
        ood_group_mse=sum(ood_mses) / len(ood_mses),
        equiv_err=sum(eq_errs) / len(eq_errs),
    )


def run_so3_chiral_tasks(device: torch.device) -> list[So3Result]:
    results: list[So3Result] = []
    n_train, n_test = 128, 200

    # (a) Saturated cross product: (u × v) / (1 + ||u ⊗ v||_F)
    def make_sat_cross(num: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator().manual_seed(seed)
        u = torch.randn(num, 3, generator=gen)
        v = torch.randn(num, 3, generator=gen)
        x = torch.einsum("bi,bj->bij", u, v).unsqueeze(1)
        frob = x.pow(2).sum(dim=(-2, -1)).sqrt()
        y = (torch.linalg.cross(u, v) / (1.0 + frob)).unsqueeze(1)
        return x.to(device), y.to(device)

    x_tr, y_tr = make_sat_cross(n_train, 11)
    x_te, y_te = make_sat_cross(n_test, 12)
    for name, mod, lr in [
        ("Brauer [2,1,1]", EquivariantMLP("SO", n=3, orders=[2, 1, 1], channels=[1, 4, 1], bias=False), 0.04),
        ("Brauer [2,2,1]", EquivariantMLP("SO", n=3, orders=[2, 2, 1], channels=[1, 4, 1], bias=False), 0.04),
        ("Plain MLP", PlainVectorFieldMLP(in_dim=9, hidden=48, out_dim=3, out_shape=(1, 3)), 0.015),
    ]:
        torch.manual_seed(42)
        results.append(_train_eval_so3("SO(3) sat. cross", name, mod, x_tr, y_tr, x_te, y_te, device, lr=lr))

    # (b) Biot-Savart-like Lorentz force: (v × r) / (1 + ||r||^2)^{3/2}
    # Inputs are pure order-2 tensors [r ⊗ r, r ⊗ v] (no handcrafted scalar norms).
    def make_biot_savart(num: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator().manual_seed(seed)
        r = torch.randn(num, 3, generator=gen)
        v = torch.randn(num, 3, generator=gen)
        rr = torch.einsum("bi,bj->bij", r, r)
        rv = torch.einsum("bi,bj->bij", r, v)
        x = torch.stack((rr, rv), dim=1)
        r2 = (r * r).sum(dim=-1, keepdim=True)
        y = (torch.linalg.cross(v, r) / (1.0 + r2).pow(1.5)).unsqueeze(1)
        return x.to(device), y.to(device)

    x_tr, y_tr = make_biot_savart(n_train, 21)
    x_te, y_te = make_biot_savart(n_test, 22)
    for name, mod, lr in [
        ("Brauer SO(3) [2,2,1]", EquivariantMLP("SO", n=3, orders=[2, 2, 1], channels=[2, 4, 1], bias=False), 0.04),
        ("Brauer O(3) [2,2,1]*", EquivariantMLP("O", n=3, orders=[2, 2, 1], channels=[2, 4, 1], bias=False), 0.04),
        ("Plain MLP", PlainVectorFieldMLP(in_dim=18, hidden=48, out_dim=3, out_shape=(1, 3)), 0.015),
    ]:
        torch.manual_seed(42)
        results.append(_train_eval_so3("SO(3) Biot-Savart", name, mod, x_tr, y_tr, x_te, y_te, device, lr=lr))

    return results


def print_sp4_table(results: list[Sp4Result]) -> None:
    header = (
        f"{'Model':18s} | {'Params':>6s} | {'Time(s)':>7s} | {'ID MSE':>10s} | "
        f"{'g-OOD MSE':>10s} | {'Equiv RMSE':>10s} | {'Rollout MSE':>11s} | {'Energy Drift':>12s}"
    )
    print("\n[Task 1] Sp(4) 3-Particle Coupled Symplectic Hamiltonian Dynamics (RK4, T=2.0, 40 steps)")
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.model_name:18s} | {r.params:6d} | {r.train_sec:7.2f} | {r.id_mse:10.2e} | "
            f"{r.ood_group_mse:10.2e} | {r.equiv_err:10.2e} | {r.rollout_mse:11.2e} | {r.energy_drift:12.2e}"
        )


def print_so3_table(results: list[So3Result]) -> None:
    header = (
        f"{'Task':18s} | {'Model':20s} | {'Params':>6s} | {'Time(s)':>7s} | "
        f"{'ID MSE':>10s} | {'g-OOD MSE':>10s} | {'Equiv RMSE':>10s}"
    )
    print("\n[Task 2] SO(3) Nonlinear Chiral Force Dynamics (N_train=128)")
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.task:18s} | {r.model_name:20s} | {r.params:6d} | {r.train_sec:7.2f} | "
            f"{r.id_mse:10.2e} | {r.ood_group_mse:10.2e} | {r.equiv_err:10.2e}"
        )
    print("* O(3) has zero (2, 1)-diagrams and outputs 0 identically (cannot model chirality).")


def main() -> None:
    device = get_device(prefer_cuda=True)
    print(f"Running physics benchmarks on device: {device} (PyTorch {torch.__version__})")
    print("=" * 104)
    sp4_results = run_sp4_hamiltonian(device)
    print_sp4_table(sp4_results)
    so3_results = run_so3_chiral_tasks(device)
    print_so3_table(so3_results)


if __name__ == "__main__":
    main()
