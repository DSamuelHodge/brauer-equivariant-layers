"""Crown Benchmarks for Brauer Sp(2m) Layers:
  1. Long-horizon (2,000 steps) Sp(4) N=8 (32D), Sp(4) N=16 (64D), and Sp(6) N=4 (24D)
     Hamiltonian chains with multi-seed mean +/- std reporting and multi-step map loss.
  2. Algebraic k=2 ablation (SymplecticAlgebraicLayer vs linear+Gram on X Omega X target).
  3. Monoidal fusion diagnostics (pre-merge, post-merge, post-reduce, coeff dynamic range).
  4. Fused Sp(2m) Triton kernel benchmarks (triton_brauer_sp_2_2 & k=1 Gram fwd+bwd).

Runs on CUDA (e.g. Google Colab Tesla T4) automatically, falling back cleanly to CPU.
"""

from __future__ import annotations

import statistics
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

from baselines.hybrids import (
    BrauerSympGNN,
    implicit_midpoint_rollout,
    implicit_midpoint_step,
)
from baselines.symplectic import (
    GSympNet,
    LASympNet,
    PlainHNN,
    SympGNN,
    jacobian_symplecticity_error,
)
from brauer_equivariant import (
    EquivariantLinear,
    EquivariantMLP,
    SymplecticAlgebraicLayer,
    SymplecticChannelMixingActivation,
    SymplecticInvariantActivation,
    apply_group_action,
    compile_fused_plan,
    fuse_equivariant_layers,
    get_device,
    sample_group_element,
    symplectic_form,
    triton_available,
    triton_brauer_sp_2_2,
    triton_symplectic_gram,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_ms(fn, device: torch.device, warmup: int = 8, repeats: int = 30) -> float:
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


def _fmt_ms(vals: list[float]) -> str:
    if len(vals) == 1:
        return f"{vals[0]:8.2e}"
    return f"{statistics.mean(vals):8.2e}±{statistics.stdev(vals):7.1e}"


def chain_edges(n_particles: int) -> tuple[tuple[int, int], ...]:
    edges = set()
    for i in range(n_particles):
        edges.add((min(i, (i + 1) % n_particles), max(i, (i + 1) % n_particles)))
    return tuple(sorted(e for e in edges if e[0] != e[1]))


def sp_chain_hamiltonian(z: torch.Tensor, omega: torch.Tensor, edges: tuple[tuple[int, int], ...]) -> torch.Tensor:
    # Symmetric Sp(2m)- & S_N-invariant potential: sum_{(i,j)} log(1 + w_ij^2) + 0.25 * w_ij^2 / (1 + 0.5*w_ij^2)
    h = z.new_zeros(z.shape[:-2])
    for i, j in edges:
        w = torch.einsum("...a,ab,...b->...", z[..., i, :], omega, z[..., j, :])
        w2 = w * w
        h = h + torch.log1p(w2) + 0.25 * (w2 / (1.0 + 0.5 * w2))
    return h


def sp_chain_rhs(z: torch.Tensor, omega: torch.Tensor, edges: tuple[tuple[int, int], ...]) -> torch.Tensor:
    dz = torch.zeros_like(z)
    for i, j in edges:
        zi, zj = z[..., i, :], z[..., j, :]
        w = torch.einsum("...a,ab,...b->...", zi, omega, zj).unsqueeze(-1)
        w2 = w * w
        # dH/dw = 2w/(1+w^2) + 0.5*w/(1+0.5*w^2)^2
        c = 2.0 * w / (1.0 + w2) + 0.5 * w / ((1.0 + 0.5 * w2) ** 2)
        dz[..., i, :] = dz[..., i, :] - c * zj
        dz[..., j, :] = dz[..., j, :] + c * zi
    return dz


def rk4_step(rhs_fn, z: torch.Tensor, dt: float) -> torch.Tensor:
    k1 = rhs_fn(z)
    k2 = rhs_fn(z + 0.5 * dt * k1)
    k3 = rhs_fn(z + 0.5 * dt * k2)
    k4 = rhs_fn(z + dt * k3)
    return z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rk4_rollout(rhs_fn, z0: torch.Tensor, dt: float, steps: int, record_every: int = 1) -> torch.Tensor:
    traj = [z0]
    z = z0
    for s in range(1, steps + 1):
        z = rk4_step(rhs_fn, z, dt)
        if s % record_every == 0:
            traj.append(z)
    return torch.stack(traj, dim=0)


class _BrauerDirSkew(nn.Module):
    def __init__(self, n: int, n_particles: int, hidden: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            EquivariantLinear("Sp", n=n, k=1, l=1, in_channels=n_particles, out_channels=hidden, bias=False),
            SymplecticChannelMixingActivation(k=1, in_channels=hidden, n=n, skew_pack=True, rank=2),
            EquivariantLinear("Sp", n=n, k=1, l=1, in_channels=hidden, out_channels=hidden, bias=False),
            SymplecticChannelMixingActivation(k=1, in_channels=hidden, n=n, skew_pack=True, rank=2),
            EquivariantLinear("Sp", n=n, k=1, l=1, in_channels=hidden, out_channels=n_particles, bias=False),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class _PlainChainMLP(nn.Module):
    def __init__(self, n_particles: int, dim: int, hidden: int = 48) -> None:
        super().__init__()
        self.tail = (n_particles, dim)
        tot = n_particles * dim
        self.net = nn.Sequential(
            nn.Linear(tot, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, tot),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z.reshape(z.shape[0], -1)).reshape(z.shape[0], *self.tail)


def run_long_horizon_suite(
    device: torch.device,
    *,
    n_dim: int = 4,
    n_particles: int = 8,
    horizon_steps: int = 2000,
    dt: float = 0.05,
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 250,
    full_suite: bool = True,
) -> None:
    record_every = max(1, horizon_steps // 100)
    phase_dim = n_dim * n_particles
    print(
        f"\n[1] Long-Horizon Sp({n_dim}) N={n_particles} Chain "
        f"({phase_dim}D phase space, {horizon_steps} steps, T={horizon_steps*dt:.0f}, "
        f"seeds={seeds}, device={device})"
    )
    omega = symplectic_form(n_dim, device=device, dtype=torch.float32)
    omega_full = torch.block_diag(*([omega] * n_particles))
    edges = chain_edges(n_particles)
    rhs_true = lambda s: sp_chain_rhs(s, omega, edges)

    data_gen = torch.Generator().manual_seed(2029)
    n_train, n_test = 160, 48
    z_tr = (torch.randn(n_train, n_particles, n_dim, generator=data_gen) * 0.7).to(device)
    z_te = (torch.randn(n_test, n_particles, n_dim, generator=data_gen) * 0.7).to(device)
    dz_tr = rhs_true(z_tr)
    dz_te = rhs_true(z_te)

    # Multi-step trajectory targets (4 steps) for discrete SympNets!
    k_multi = 4
    z_seq_tr = rk4_rollout(rhs_true, z_tr, dt=dt, steps=k_multi)  # (5, B, N, d)
    z_next_te = rk4_step(rhs_true, z_te, dt)

    # Ground-truth long-horizon rollout (implicit midpoint = exact symplectic reference!)
    z0_roll = z_te[:12]
    true_traj = implicit_midpoint_rollout(
        rhs_true, z0_roll, dt=dt, steps=horizon_steps, max_iters=10, tol=1e-6, record_every=record_every
    )
    h0_true = sp_chain_hamiltonian(z0_roll, omega, edges)

    g_gen = torch.Generator(device="cpu").manual_seed(707)
    g_list = [sample_group_element("Sp", n_dim, generator=g_gen, dtype=torch.float32).to(device) for _ in range(4)]

    def build_specs():
        if not full_suite:
            # Lightweight scaling check (e.g. 64D N=16 or Sp(6) N=4)
            return [
                ("BrauerSympGNN (Mid)", "ode_mid", lambda: BrauerSympGNN(n_dim, omega, edge_index=edges, hidden=24), 0.02),
                ("SympGNN (Mid)", "ode_mid", lambda: SympGNN(n_dim, omega, hidden=24, edge_index=edges), 0.015),
                ("LA-SympNet (Jin'20)", "map", lambda: LASympNet(half_dim=phase_dim // 2, num_layers=6, num_sublayers=2), 0.015),
                ("Plain HNN", "ode_rk4", lambda: PlainHNN(phase_dim, omega, hidden=36), 0.015),
            ]
        return [
            ("BrauerSympGNN (Mid)", "ode_mid", lambda: BrauerSympGNN(n_dim, omega, edge_index=edges, hidden=24), 0.02),
            ("BrauerSympGNN (RK4)", "ode_rk4", lambda: BrauerSympGNN(n_dim, omega, edge_index=edges, hidden=24), 0.02),
            ("Brauer Dir (Gram)", "ode_rk4", lambda: EquivariantMLP("Sp", n_dim, [1, 1, 1], [n_particles, 8, n_particles], bias=False, sp_activation="gram_gate"), 0.02),
            ("Brauer Dir (SkewMix)", "ode_rk4", lambda: _BrauerDirSkew(n_dim, n_particles, hidden=8), 0.02),
            ("LA-SympNet (Jin'20)", "map", lambda: LASympNet(half_dim=phase_dim // 2, num_layers=6, num_sublayers=2), 0.015),
            ("G-SympNet (Jin'20)", "map", lambda: GSympNet(half_dim=phase_dim // 2, num_layers=6, width=24), 0.015),
            ("SympGNN (Mid)", "ode_mid", lambda: SympGNN(n_dim, omega, hidden=24, edge_index=edges), 0.015),
            ("Plain HNN", "ode_rk4", lambda: PlainHNN(phase_dim, omega, hidden=36), 0.015),
            ("Plain MLP", "ode_rk4", lambda: _PlainChainMLP(n_particles, n_dim, hidden=48), 0.015),
        ]

    hdr = (
        f"{'Model':21s} | {'Params':>6s} | {'Time(s)':>7s} | {'Step MSE':>17s} | "
        f"{'g-OOD MSE':>17s} | {'EquivRMSE':>9s} | {'SympErr':>9s} | "
        f"{f'{horizon_steps}s RollMSE':>12s} | {'Max E-Drift':>11s}"
    )
    print(hdr)
    print("-" * len(hdr))

    loss_fn = nn.MSELoss()
    for name, kind, factory, lr in build_specs():
        step_mses, ood_mses, eq_errs, symp_errs, roll_mses, e_drifts, times = [], [], [], [], [], [], []
        params = 0
        for sd in seeds:
            torch.manual_seed(sd)
            model = factory().to(device)
            params = _count_params(model)
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            t0 = time.perf_counter()
            model.train()
            for ep in range(epochs):
                opt.zero_grad()
                if kind == "map":
                    # Curriculum multi-step trajectory loss (1->2->4 steps)
                    cur_k = 1 if ep < epochs // 3 else (2 if ep < 2 * epochs // 3 else k_multi)
                    z_p = z_tr
                    loss = z_p.new_zeros(())
                    for st in range(1, cur_k + 1):
                        z_p = model(z_p)
                        loss = loss + loss_fn(z_p, z_seq_tr[st]) / cur_k
                else:
                    loss = loss_fn(model(z_tr), dz_tr)
                loss.backward()
                opt.step()
                sched.step()
            _sync(device)
            times.append(time.perf_counter() - t0)

            model.eval()
            with torch.enable_grad() if isinstance(model, (BrauerSympGNN, SympGNN, PlainHNN)) else torch.no_grad():
                if kind == "map":
                    pred_te = model(z_te).detach()
                    step_mse = loss_fn((pred_te - z_te) / dt, (z_next_te - z_te) / dt).item()
                    o_list, e_list = [], []
                    for g in g_list:
                        gz = apply_group_action(g, z_te, k=1)
                        gp = model(gz).detach()
                        o_list.append(loss_fn((gp - gz) / dt, (apply_group_action(g, z_next_te, k=1) - gz) / dt).item())
                        e_list.append((gp - apply_group_action(g, pred_te, k=1)).pow(2).mean().sqrt().item())
                    # Rollout
                    traj = [z0_roll]
                    cur = z0_roll
                    for st in range(1, horizon_steps + 1):
                        cur = model(cur).detach()
                        if st % record_every == 0:
                            traj.append(cur)
                    pred_traj = torch.stack(traj, dim=0)
                    s_err = jacobian_symplecticity_error(lambda x, m=model: m(x), z_te[:2], omega_full)
                else:
                    pred_te = model(z_te).detach()
                    step_mse = loss_fn(pred_te, dz_te).item()
                    o_list, e_list = [], []
                    for g in g_list:
                        gz = apply_group_action(g, z_te, k=1)
                        gp = model(gz).detach()
                        o_list.append(loss_fn(gp, apply_group_action(g, dz_te, k=1)).item())
                        e_list.append((gp - apply_group_action(g, pred_te, k=1)).pow(2).mean().sqrt().item())

                    def _rhs_eval(x: torch.Tensor, m=model) -> torch.Tensor:
                        if isinstance(m, (BrauerSympGNN, SympGNN, PlainHNN)):
                            return m(x, create_graph=False).detach()
                        return m(x).detach()

                    if kind == "ode_mid":
                        pred_traj = implicit_midpoint_rollout(
                            _rhs_eval, z0_roll, dt=dt, steps=horizon_steps, max_iters=6, tol=1e-4, record_every=record_every
                        )
                    else:
                        pred_traj = rk4_rollout(_rhs_eval, z0_roll, dt=dt, steps=horizon_steps, record_every=record_every)

                    def _rhs_jac(x: torch.Tensor, m=model) -> torch.Tensor:
                        if isinstance(m, (BrauerSympGNN, SympGNN, PlainHNN)):
                            return m(x, create_graph=True)
                        return m(x)

                    s_err = jacobian_symplecticity_error(
                        lambda x: implicit_midpoint_step(_rhs_jac, x, dt, max_iters=5, tol=1e-4)
                        if kind == "ode_mid"
                        else rk4_step(_rhs_jac, x, dt),
                        z_te[:2],
                        omega_full,
                    )

            step_mses.append(step_mse)
            ood_mses.append(sum(o_list) / len(o_list))
            eq_errs.append(sum(e_list) / len(e_list))
            symp_errs.append(s_err)
            if torch.isfinite(pred_traj).all():
                roll_mses.append(loss_fn(pred_traj, true_traj).item())
                h_pred = sp_chain_hamiltonian(pred_traj, omega, edges)
                e_drifts.append((h_pred - h0_true.unsqueeze(0)).abs().max(dim=0).values.mean().item())
            else:
                roll_mses.append(float("inf"))
                e_drifts.append(float("inf"))

        r_str = f"{statistics.mean(roll_mses):12.2e}" if all(v < 1e30 for v in roll_mses) else "    diverged"
        e_str = f"{statistics.mean(e_drifts):11.2e}" if all(v < 1e30 for v in e_drifts) else "   diverged"
        print(
            f"{name:21s} | {params:6d} | {statistics.mean(times):7.2f} | "
            f"{_fmt_ms(step_mses):>17s} | {_fmt_ms(ood_mses):>17s} | "
            f"{statistics.mean(eq_errs):9.2e} | {statistics.mean(symp_errs):9.2e} | {r_str} | {e_str}"
        )


def run_k2_algebraic_ablation(device: torch.device) -> None:
    print(f"\n[2] Order k=2 Sp(4) Algebraic Generator Ablation: Target = X Omega X / (1 + |tr((X Ω)^2)|^{{1/2}})")
    omega = symplectic_form(4, device=device, dtype=torch.float32)
    gen = torch.Generator().manual_seed(404)

    def _target(x: torch.Tensor) -> torch.Tensor:
        q = x @ omega @ x
        q_om = q @ omega
        inv = torch.sqrt((q_om @ q_om).diagonal(dim1=-2, dim2=-1).sum(dim=-1).abs() + 1e-6).unsqueeze(-1).unsqueeze(-1)
        return q / (1.0 + inv)

    x_tr = (torch.randn(128, 1, 4, 4, generator=gen) * 0.8).to(device)
    x_te = (torch.randn(64, 1, 4, 4, generator=gen) * 0.8).to(device)
    y_tr = _target(x_tr)
    y_te = _target(x_te)
    g_sp = sample_group_element("Sp", 4, generator=torch.Generator().manual_seed(405), dtype=torch.float32).to(device)

    for name, model in [
        ("Gram-gate (k=2,C=1)", nn.Sequential(EquivariantLinear("Sp", 4, 2, 2, 1, 1, bias=False), SymplecticInvariantActivation(2, 1, 4))),
        ("SymplecticAlgebraic", SymplecticAlgebraicLayer(n=4, in_channels=1, out_channels=1, max_trace_order=3, mix_scale=1.0, residual=False)),
    ]:
        torch.manual_seed(0)
        model = model.to(device)
        opt = torch.optim.Adam(model.parameters(), lr=0.03)
        for _ in range(300):
            opt.zero_grad()
            loss = ((model(x_tr) - y_tr) ** 2).mean()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            id_mse = ((model(x_te) - y_te) ** 2).mean().item()
            gx = apply_group_action(g_sp, x_te, 2)
            eq = (model(gx) - apply_group_action(g_sp, model(x_te), 2)).pow(2).mean().sqrt().item()
        print(f"  {name:22s} | params={_count_params(model):3d} | test MSE={id_mse:.3e} | EquivRMSE={eq:.2e}")


def run_fusion_diagnostics() -> None:
    print("\n[3] Monoidal Multi-Layer Fusion Diagnostics (PR #6)")
    print(f"{'Fusion Case':24s} | {'PreMerge':>8s} | {'PostMrg':>7s} | {'PostRed':>7s} | {'DynRange':>9s} | {'Speedup(CPU)':>12s}")
    print("-" * 80)
    for label, grp, n, k, m, l, red in [
        ("O(2) (3->3->3)", "O", 2, 3, 3, 3, "gram_safe_svd"),
        ("Sp(2) (3->3->3) signed", "Sp", 2, 3, 3, 3, "lazy_gram_cholesky"),
        ("Sp(4) (2->2->2) signed", "Sp", 4, 2, 2, 2, False),
        ("O(4) (2->2->2)", "O", 4, 2, 2, 2, False),
    ]:
        sc = (grp == "Sp")
        l1 = EquivariantLinear(grp, n=n, k=k, l=m, in_channels=2, out_channels=4, bias=True, signed_cap=sc)
        l2 = EquivariantLinear(grp, n=n, k=m, l=l, in_channels=4, out_channels=2, bias=True, signed_cap=sc)
        fused, st = fuse_equivariant_layers(l1, l2, reduce_basis=red, return_stats=True)
        x = torch.randn(16, 2, *((n,) * k))
        t_seq = _time_ms(lambda: l2(l1(x)), torch.device("cpu"), warmup=4, repeats=15)
        t_fus = _time_ms(lambda: fused(x), torch.device("cpu"), warmup=4, repeats=15)
        print(
            f"{label:24s} | {st.pre_merge_terms:8d} | {st.post_merge_diagrams:7d} | "
            f"{st.post_reduce_diagrams:7d} | {st.coeff_dynamic_range:9.2e} | {t_seq/t_fus:11.2f}x"
        )


def run_sp_triton_benchmarks(device: torch.device) -> None:
    print(f"\n[4] Sp(2m) Fused Triton Benchmarks ({device}, triton_available={triton_available()})")
    hdr = f"{'n':>3s} | {'Eager(ms)':>9s} | {'Dense(ms)':>9s} | {'TritonSp(ms)':>12s} | {'Tri/Eag':>7s} | {'Tri/Dns':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for n in (4, 6, 8, 12):
        mod_a = EquivariantLinear("Sp", n=n, k=2, l=2, in_channels=4, out_channels=4, bias=True, signed_cap=True).to(device).eval()
        mod_d = EquivariantLinear("Sp", n=n, k=2, l=2, in_channels=4, out_channels=4, bias=True, signed_cap=True, backend="dense").to(device).eval()
        fused_fn = compile_fused_plan(mod_a)
        x = torch.randn(32, 4, n, n, device=device, dtype=torch.float32)
        with torch.no_grad():
            t_eag = _time_ms(lambda: mod_a(x), device)
            t_dns = _time_ms(lambda: mod_d(x), device)
            t_tri = _time_ms(lambda: fused_fn(x), device)
        print(f"{n:3d} | {t_eag:9.4f} | {t_dns:9.4f} | {t_tri:12.4f} | {t_eag/t_tri:6.2f}x | {t_dns/t_tri:6.2f}x")

    # Gram fwd + bwd timing
    xg1 = torch.randn(32, 8, 16, device=device, requires_grad=True)
    xg2 = xg1.detach().clone().requires_grad_(True)
    def _pt_fb():
        xg2.grad = None
        ox = SymplecticInvariantActivation._apply_omega_tensor(xg2, 1, 16)
        torch.matmul(xg2, ox.transpose(-1, -2)).pow(2).sum().backward()
    def _tr_fb():
        xg1.grad = None
        triton_symplectic_gram(xg1, 1, 16).pow(2).sum().backward()
    t_pt = _time_ms(_pt_fb, device, warmup=5, repeats=20)
    t_tr = _time_ms(_tr_fb, device, warmup=5, repeats=20)
    print(f"\nSp(16) k=1 Gram fwd+bwd (B=32,C=8): PyTorch {t_pt:.4f} ms | Triton {t_tr:.4f} ms ({t_pt/t_tr:.2f}x)")


def main() -> None:
    device = get_device(prefer_cuda=True)
    print(f"Crown Sp(2m) Benchmarks on device={device} (PyTorch {torch.__version__})")
    run_fusion_diagnostics()
    run_k2_algebraic_ablation(device)
    run_sp_triton_benchmarks(device)
    run_long_horizon_suite(device, n_dim=4, n_particles=8, horizon_steps=2000, seeds=(0, 1, 2), epochs=250, full_suite=True)
    run_long_horizon_suite(device, n_dim=4, n_particles=16, horizon_steps=1000, seeds=(0, 1), epochs=200, full_suite=False)
    run_long_horizon_suite(device, n_dim=6, n_particles=4, horizon_steps=1000, seeds=(0, 1), epochs=200, full_suite=False)


if __name__ == "__main__":
    main()
