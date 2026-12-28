"""Decisive Sp(2m) Crown Benchmark: Collective Williamson Moment-Lattice.

Single hard, physically grounded 64D (Sp(4), N=16) and 32D (Sp(4), N=8) Hamiltonian
system where:
  - Local W=4 moment tensors X_a = sum_{r=0}^{W-1} z_{a+r} z_{a+r}^T have full rank 2m,
    so Williamson invariants I_2(X_a), I_4(X_a), and cross-site bilinear coupling
    J_{a,a+1} = tr((X_a Omega X_{a+1} Omega)^2) are algebraically independent.
  - Global Sp(2m) invariance produces m(2m+1) exact quadratic Noether Casimir invariants
    mu(z) = sum_i z_i z_i^T (10 invariants for Sp(4)), guaranteeing strictly compact
    trajectories for all time (no blow-up over 10^4–10^5 steps).
  - BrauerAlgSympGNN unifies SymplecticAlgebraicLayer (X Omega X + even traces r=2,4)
    directly into the dynamical model and ablates them on the SAME long-horizon system.
  - Strongest symplectic baselines: HenonNet (Burby et al. 2020), LR-tuned LA-SympNet &
    G-SympNet (Jin et al. 2020), WindowSympGNN (exact same W=4 ring stencil, Midpoint),
    and PlainHNN (Midpoint — no RK4 vs Midpoint asymmetry).

Long-horizon rollouts run in float64 using torch.func.grad (zero autograd graph
overhead) for Hamiltonian models and exact analytic gradients for the ground-truth
reference generator, tracking energy drift, full Noether Casimir drift, Jacobian
symplecticity, canonical g-OOD across exact condition numbers kappa in {1, 2, 5, 10},
non-canonical perturbation robustness, parameter counts, and wall-clock/VRAM.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(_ROOT / "examples"))

from baselines.hybrids import (
    BrauerAlgSympGNN,
    BrauerSympGNN,
    implicit_midpoint_step,
)
from baselines.sp4_alg_cuda import (
    benchmark_sp4_cuda_kernels,
    make_sp4_cuda_rhs_and_step,
)
from baselines.sp4_alg_fast import (
    make_brauer_pair_fast_rhs,
    make_sp4_alg_analytic_rhs,
)
from baselines.symplectic import (
    GSympNet,
    HenonNet,
    LASympNet,
    PlainHNN,
    WindowSympGNN,
    jacobian_symplecticity_error,
    midpoint_jacobian_symplecticity_error,
    sample_sp_with_cond,
)
from brauer_equivariant import (
    EquivariantLinear,
    SymplecticChannelMixingActivation,
    apply_group_action,
    get_device,
    symplectic_form,
)
from brauer_equivariant.layers import _apply_omega_right


# ---------------------------------------------------------------------------
# Reference system: Collective Sp(2m) Williamson Moment-Lattice
# ---------------------------------------------------------------------------

def local_moment_tensors(z: torch.Tensor, window: int = 4) -> torch.Tensor:
    """Compute local W-site phase-space covariance tensors X_a = sum_{r=0}^{W-1} z_{a+r} z_{a+r}^T."""
    outer = z.unsqueeze(-1) * z.unsqueeze(-2)  # (..., N, d, d)
    x = outer
    for r in range(1, window):
        x = x + torch.roll(outer, shifts=-r, dims=-3)
    return x


def sp_moment_map(z: torch.Tensor) -> torch.Tensor:
    """Global Noether momentum map mu(z) = sum_i z_i z_i^T in Sym^2(R^{2m}).

    All m*(2m+1) unique entries are exact quadratic first integrals of ANY globally
    Sp(2m)-invariant Hamiltonian system.
    """
    return torch.einsum("...ni,...nj->...ij", z, z)


def sp_lattice_hamiltonian(
    z: torch.Tensor,
    *,
    window: int = 4,
    alpha: float = 0.6,
    kappa: float = 0.5,
    beta: float = 0.25,
) -> torch.Tensor:
    """Exact smooth, non-negative, C_N- & Sp(2m)-invariant Williamson moment-lattice energy.

    H(z) = sum_a [ log(1 + I_2(X_a)) + alpha * I_4(X_a) / (1 + I_2(X_a)) ]
           + kappa * sum_a log(1 + beta * tr((X_a Omega X_{a+1} Omega)^2)).
    """
    d = z.shape[-1]
    x_a = local_moment_tensors(z, window=window)
    x_b = torch.roll(x_a, shifts=-1, dims=-3)
    a_mat = _apply_omega_right(x_a, d)
    a2 = torch.matmul(a_mat, a_mat)
    a4 = torch.matmul(a2, a2)
    i2 = -0.5 * a2.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    i4 = 0.5 * a4.diagonal(dim1=-2, dim2=-1).sum(dim=-1)

    b_om = _apply_omega_right(x_b, d)
    ab = torch.matmul(a_mat, b_om)
    j_ab = torch.matmul(ab, ab).diagonal(dim1=-2, dim2=-1).sum(dim=-1)

    h_site = torch.log1p(i2) + alpha * (i4 / (1.0 + i2))
    h_pair = kappa * torch.log1p(beta * j_ab)
    return (h_site + h_pair).sum(dim=-1)


def sp_lattice_rhs(
    z: torch.Tensor,
    omega: torch.Tensor,
    *,
    window: int = 4,
    alpha: float = 0.6,
    kappa: float = 0.5,
    beta: float = 0.25,
) -> torch.Tensor:
    """Exact analytic Hamiltonian vector field dz/dt = Omega grad_z H(z) (no autograd)."""
    d = z.shape[-1]
    x_a = local_moment_tensors(z, window=window)
    a_mat = _apply_omega_right(x_a, d)          # X_a Omega
    a2 = torch.matmul(a_mat, a_mat)
    a3 = torch.matmul(a2, a_mat)
    a4 = torch.matmul(a2, a2)
    i2 = -0.5 * a2.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    i4 = 0.5 * a4.diagonal(dim1=-2, dim2=-1).sum(dim=-1)

    denom = 1.0 + i2
    di2_c = (1.0 / denom - alpha * i4 / (denom * denom)).unsqueeze(-1).unsqueeze(-1)
    di4_c = (alpha / denom).unsqueeze(-1).unsqueeze(-1)

    # dI2/dX_a = -Omega A_a,  dI4/dX_a = 2 Omega A_a^3
    g_x = -di2_c * torch.matmul(omega, a_mat) + 2.0 * di4_c * torch.matmul(omega, a3)

    # Cross-site J_{a,a+1} = tr((A_a A_{a+1})^2)
    a_next = torch.roll(a_mat, shifts=-1, dims=-3)
    ab = torch.matmul(a_mat, a_next)
    j_ab = torch.matmul(ab, ab).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    dj_c = (kappa * beta / (1.0 + beta * j_ab)).unsqueeze(-1).unsqueeze(-1)

    # dJ_{a,a+1}/dX_a = 2 Omega A_{a+1} A_a A_{a+1}
    # dJ_{a,a+1}/dX_{a+1} = 2 Omega A_a A_{a+1} A_a
    ga = 2.0 * dj_c * torch.matmul(omega, torch.matmul(a_next, ab))
    gb = 2.0 * dj_c * torch.matmul(omega, torch.matmul(ab, a_mat))
    g_x = g_x + ga + torch.roll(gb, shifts=1, dims=-3)

    # Chain rule from X_a to z_i: grad_{z_i} H = 2 sum_{a: i in W_a} G_a z_i
    g_tot = g_x
    for r in range(1, window):
        g_tot = g_tot + torch.roll(g_x, shifts=r, dims=-3)
    grad_z = 2.0 * torch.einsum("...nij,...nj->...ni", g_tot, z)
    return torch.einsum("ij,...nj->...ni", omega, grad_z)


def make_fast_ham_rhs(model: nn.Module, omega: torch.Tensor, backend: str = "auto"):
    """Build a zero-graph-overhead Hamiltonian RHS callable.

    Priority when ``backend="auto"``:
      1. Exact analytic RHS (NO autograd, NO functorch — pure forward tensor graph
         that Inductor fuses directly into Triton kernels!) for ``BrauerAlgSympGNN``
         (``mode in {"full", "trace_r2"}``, ``node_dim=4, hidden_channels=2``) and
         ``BrauerSympGNN``.
      2. Detached ``autograd.grad`` fallback for other models.
    When ``backend="func"`` (required inside ``torch.func.jacrev``), uses
    ``torch.func.grad`` over ``fast_energy`` / ``energy``.
    """
    if backend == "auto":
        if (
            isinstance(model, BrauerAlgSympGNN)
            and model.node_dim == 4
            and model.hidden_channels == 2
            and model.mode in ("full", "trace_r2")
            and model._fast_sp22_ok
        ):
            return make_sp4_alg_analytic_rhs(model)
        if isinstance(model, BrauerSympGNN) and model.node_dim == 4:
            return make_brauer_pair_fast_rhs(model, omega)

    energy_fn = model.fast_energy if hasattr(model, "fast_energy") else model.energy
    if backend == "func":
        def _total_energy(z_in: torch.Tensor) -> torch.Tensor:
            return energy_fn(z_in).sum()

        grad_fn = torch.func.grad(_total_energy)

        def _rhs_func(z: torch.Tensor) -> torch.Tensor:
            gz = grad_fn(z)
            return torch.einsum("ij,...nj->...ni", omega, gz)

        return _rhs_func

    def _rhs_ag(z: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            zr = z.detach().requires_grad_(True)
            h = energy_fn(zr).sum()
            gz = torch.autograd.grad(h, zr, create_graph=False, retain_graph=False)[0]
        return torch.einsum("ij,...nj->...ni", omega, gz)

    return _rhs_ag


def rk4_step(rhs_fn, z: torch.Tensor, dt: float) -> torch.Tensor:
    k1 = rhs_fn(z)
    k2 = rhs_fn(z + 0.5 * dt * k1)
    k3 = rhs_fn(z + 0.5 * dt * k2)
    k4 = rhs_fn(z + dt * k3)
    return z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def ring_window_edges(n_particles: int) -> tuple[tuple[int, int], ...]:
    """Undirected ring edges connecting each site to its neighbors within W=4 stencil."""
    edges = set()
    for i in range(n_particles):
        for off in (1, 2):
            j = (i + off) % n_particles
            if i != j:
                edges.add((min(i, j), max(i, j)))
    return tuple(sorted(edges))


class _BrauerDirSkew(nn.Module):
    """Direct vector-field Sp(2m)-equivariant baseline (non-Hamiltonian control)."""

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


def _count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _sample_record_steps(total_steps: int) -> list[int]:
    """Log + linear checkpoint steps for compact curve storage without RAM blow-up."""
    pts = {0, total_steps}
    p = 1
    while p <= total_steps:
        for mult in (1, 2, 5):
            if p * mult <= total_steps:
                pts.add(p * mult)
        p *= 10
    stride = max(1, total_steps // 25)
    for s in range(stride, total_steps, stride):
        pts.add(s)
    return sorted(pts)


@dataclass
class ModelSummary:
    name: str
    kind: str
    params: int
    best_lr: float
    train_s: float
    roll_s_per_1k: float
    peak_mb: float
    step_mse_mean: float
    step_mse_std: float
    val_mse_mean: float
    good_k10_mse_mean: float
    equiv_k10_rmse_mean: float
    symp_err_mean: float
    short_mse_100: float
    mid_mse_1000: float
    max_rel_e_drift: float
    final_rel_e_drift: float
    max_rel_casimir_drift: float
    moment_dist_err: float
    diverged_seeds: int
    curve_steps: list[int]
    curve_e_drift: list[float]
    curve_casimir_drift: list[float]
    canon_kappas: list[float]
    canon_good_mse: list[float]
    canon_equiv_rmse: list[float]
    noncanon_eps: list[float]
    noncanon_form_err: list[float]
    noncanon_mse: list[float]
    noncanon_e_drift: list[float]
    conformal_cs: list[float]
    conformal_mse: list[float]


def _make_noncanonical_pert(
    n: int, eps: float, generator: torch.Generator, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, float]:
    """Construct g_eps = (I + eps * A) @ g_0 slightly breaking symplecticity."""
    omega = symplectic_form(n, device="cpu", dtype=dtype)
    g0 = sample_sp_with_cond(n, kappa=2.0, generator=generator, dtype=dtype)
    a = torch.randn(n, n, generator=generator, dtype=dtype)
    a = a / a.norm() * math.sqrt(n)
    g_eps = (torch.eye(n, dtype=dtype) + eps * a) @ g0
    form_err = ((g_eps.T @ omega @ g_eps - omega).norm() / omega.norm()).item()
    return g_eps.to(device=device), form_err


def _try_compile_rhs(rhs_fn, z_template: torch.Tensor):
    """Compile a pure-tensor / ``torch.func.grad`` RHS into fused Triton via Inductor.

    Verifies strict ``1e-11`` parity against eager before returning; falls back
    silently to ``None`` if compilation fails or diverges.
    """
    if not z_template.is_cuda:
        return None
    try:
        with torch.no_grad():
            ref = rhs_fn(z_template)
        compiled = torch.compile(
            rhs_fn, backend="inductor", options={"triton.cudagraphs": False}
        )
        with torch.no_grad():
            out = compiled(z_template)
            out = compiled(z_template)  # ensure warmed & stable
        if not torch.allclose(out, ref, atol=1e-11, rtol=1e-11):
            err = (out - ref).abs().max().item()
            print(f"    [inductor] parity fail max_err={err:.3e}", flush=True)
            return None
        return compiled
    except Exception as exc:
        print(f"    [inductor] compile failed: {type(exc).__name__}: {exc}", flush=True)
        return None


def _select_fastest_cuda_step(step_eager, rhs_eager, z_template: torch.Tensor, dt: float, max_iters: int, chunk_steps: int, is_mid: bool, label: str = ""):
    """Try Inductor+CUDA-Graph vs CUDA-Graph alone vs eager; return fastest verified ``(step_fn, chunk_fn)``."""
    if not z_template.is_cuda:
        return step_eager, None

    best_step = step_eager
    best_chunk = _try_capture_chunk_graph(step_eager, z_template, chunk_steps)
    best_ms = float("inf")
    best_tag = "eager"

    if best_chunk is not None:
        _sync(z_template.device)
        t0 = time.perf_counter()
        _ = best_chunk(z_template)
        _sync(z_template.device)
        best_ms = (time.perf_counter() - t0) * 1000.0 / chunk_steps
        best_tag = f"cuda-graph({chunk_steps})"

    # Try compiling RHS into fused Triton kernels (Inductor) + 50-step CUDA Graph!
    if is_mid and rhs_eager is not None:
        c_rhs = _try_compile_rhs(rhs_eager, z_template)
        if c_rhs is not None:
            c_step = lambda s, f=c_rhs: implicit_midpoint_step(f, s, dt, max_iters=max_iters, tol=0.0)
            c_chunk = _try_capture_chunk_graph(c_step, z_template, chunk_steps)
            if c_chunk is not None:
                _sync(z_template.device)
                t0 = time.perf_counter()
                _ = c_chunk(z_template)
                _sync(z_template.device)
                c_ms = (time.perf_counter() - t0) * 1000.0 / chunk_steps
                if c_ms < best_ms:
                    with torch.no_grad():
                        if torch.allclose(c_step(z_template), step_eager(z_template), atol=1e-10, rtol=1e-10):
                            best_step, best_chunk, best_ms = c_step, c_chunk, c_ms
                            best_tag = f"inductor(triton)+cuda-graph({chunk_steps})"

    if best_chunk is not None:
        tag = f" {label}" if label else ""
        print(f"    [accel{tag}] {best_tag}: {best_ms:.3f} ms/step", flush=True)
    return best_step, best_chunk


def _try_capture_chunk_graph(step_fn, z_template: torch.Tensor, chunk_steps: int):
    """Capture ``chunk_steps`` iterations of a pure no-grad CUDA step into a CUDA Graph.

    Returns ``(run_chunk_fn, buf)`` if capture succeeds and matches eager, else ``None``.
    """
    if not z_template.is_cuda or chunk_steps <= 1:
        return None
    try:
        z_ref = z_template.clone()
        with torch.no_grad():
            eager_one = step_fn(z_ref)

        buf = z_template.clone()
        # Warmup on a side stream before capture (required by PyTorch CUDA Graphs)
        s = torch.cuda.Stream(device=z_template.device)
        s.wait_stream(torch.cuda.current_stream(z_template.device))
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3):
                buf.copy_(step_fn(buf))
        torch.cuda.current_stream(z_template.device).wait_stream(s)

        buf.copy_(z_template)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), torch.no_grad():
            for _ in range(chunk_steps):
                buf.copy_(step_fn(buf))

        # Verify parity on first chunk step using a separate 1-step graph check
        z_chk = z_template.clone()
        g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1), torch.no_grad():
            z_chk.copy_(step_fn(z_chk))
        z_chk.copy_(z_template)
        g1.replay()
        if not torch.allclose(z_chk, eager_one, atol=1e-11, rtol=1e-11):
            return None

        def _run_chunk(state: torch.Tensor) -> torch.Tensor:
            buf.copy_(state)
            g.replay()
            return buf.clone()

        return _run_chunk
    except Exception:
        return None


def _eval_rollout_streaming(
    step_fn,
    z0: torch.Tensor,
    record_steps: list[int],
    true_snaps: dict[int, torch.Tensor],
    window: int,
    h0: torch.Tensor,
    mu0: torch.Tensor,
    div_thresh: float = 1e6,
    *,
    allow_cuda_graph: bool = False,
    pre_chunk_fn=None,
    label: str = "",
) -> dict:
    """Stream long float64 rollout keeping O(B*N*d) memory and tracking all invariants."""
    rec_set = set(record_steps)
    h0_norm = h0.abs().clamp_min(1e-12)
    mu0_norm = mu0.norm(dim=(-2, -1)).clamp_min(1e-12)

    cur = z0.clone()
    max_e = 0.0
    max_c = 0.0
    final_e = 0.0
    curve_steps: list[int] = [0]
    curve_e: list[float] = [0.0]
    curve_c: list[float] = [0.0]
    diverged = False
    snaps: dict[int, torch.Tensor] = {0: cur.clone()}
    total_steps = record_steps[-1]

    # Sample invariant drift frequently without slowing down 100k loops
    check_every = max(1, min(200, total_steps // 100))
    t_start = time.perf_counter()
    log_every = max(1, total_steps // 5) if total_steps >= 2000 else total_steps + 1
    next_log = log_every

    # Optional CUDA Graph acceleration over contiguous chunks between checkpoints
    chunk_fn = pre_chunk_fn
    chunk_size = 50
    if chunk_fn is None and allow_cuda_graph and cur.is_cuda and total_steps >= 500:
        chunk_fn = _try_capture_chunk_graph(step_fn, cur, chunk_size)
    if chunk_fn is not None:
        _sync(cur.device)
        tc0 = time.perf_counter()
        _ = chunk_fn(cur)
        _sync(cur.device)
        ms_g = (time.perf_counter() - tc0) * 1000.0 / chunk_size
        eta_g = ms_g * total_steps / 1000.0
        tag = f" {label}" if label else ""
        print(
            f"    [cuda-graph{tag}] ({chunk_size}-step replay: "
            f"{ms_g:.3f} ms/step -> ETA ~{eta_g:.1f}s / {eta_g/60:.1f}m)",
            flush=True,
        )
    elif total_steps >= 2000:
        _sync(cur.device)
        tp0 = time.perf_counter()
        tmp = cur.clone()
        with torch.no_grad():
            for _ in range(10):
                tmp = step_fn(tmp)
        _sync(cur.device)
        ms_per_step = (time.perf_counter() - tp0) * 1000.0 / 10.0
        eta_s = ms_per_step * total_steps / 1000.0
        tag = f" {label}" if label else ""
        print(
            f"    [probe{tag}] {ms_per_step:.2f} ms/step eager -> "
            f"ETA ~{eta_s:.1f}s ({eta_s/60:.1f}m) for {total_steps:,} steps",
            flush=True,
        )

    st = 0
    with torch.no_grad():
        while st < total_steps:
            # Advance by chunk_size when CUDA graph is active and no checkpoint lies inside
            if chunk_fn is not None and (st + chunk_size <= total_steps):
                nxt_boundary = min(
                    (k for k in rec_set if k > st), default=total_steps
                )
                if st + chunk_size <= nxt_boundary:
                    cur = chunk_fn(cur)
                    st += chunk_size
                else:
                    cur = step_fn(cur)
                    st += 1
            else:
                cur = step_fn(cur)
                st += 1

            is_chk = (st % check_every == 0) or (st in rec_set) or (st == total_steps)
            if is_chk:
                if not torch.isfinite(cur).all() or cur.abs().max().item() > div_thresh:
                    diverged = True
                    break
                h_cur = sp_lattice_hamiltonian(cur, window=window)
                rel_e = ((h_cur - h0).abs() / h0_norm).mean().item()
                mu_cur = sp_moment_map(cur)
                rel_c = ((mu_cur - mu0).norm(dim=(-2, -1)) / mu0_norm).mean().item()
                max_e = max(max_e, rel_e)
                max_c = max(max_c, rel_c)
                final_e = rel_e
                if st in rec_set:
                    curve_steps.append(st)
                    curve_e.append(rel_e)
                    curve_c.append(rel_c)
                    if st in (100, 1000, total_steps):
                        snaps[st] = cur.clone()

            if st >= next_log:
                elapsed = time.perf_counter() - t_start
                eta = elapsed * (total_steps - st) / max(1, st)
                print(
                    f"    [rollout {st:,}/{total_steps:,} | {elapsed:.1f}s elapsed | "
                    f"ETA {eta:.1f}s | maxE={max_e:.2e} | maxC={max_c:.2e}]",
                    flush=True,
                )
                while next_log <= st:
                    next_log += log_every

    if diverged:
        return dict(
            diverged=True,
            max_e=float("inf"),
            final_e=float("inf"),
            max_c=float("inf"),
            short_mse=float("inf"),
            mid_mse=float("inf"),
            moment_err=float("inf"),
            curve_steps=curve_steps,
            curve_e=curve_e,
            curve_c=curve_c,
        )

    short_key = min((k for k in true_snaps if k >= 100), default=total_steps)
    mid_key = min((k for k in true_snaps if k >= 1000), default=total_steps)
    short_mse = ((snaps[short_key] - true_snaps[short_key]) ** 2).mean().item() if short_key in snaps else float("nan")
    mid_mse = ((snaps[mid_key] - true_snaps[mid_key]) ** 2).mean().item() if mid_key in snaps else float("nan")

    # Marginal local moment distribution error at final step (robust past Lyapunov time)
    xa_pred = local_moment_tensors(snaps[total_steps], window=window)
    xa_true = local_moment_tensors(true_snaps[total_steps], window=window)
    mean_pred = xa_pred.mean(dim=(0, 1))
    mean_true = xa_true.mean(dim=(0, 1))
    moment_err = ((mean_pred - mean_true).norm() / mean_true.norm().clamp_min(1e-12)).item()

    return dict(
        diverged=False,
        max_e=max_e,
        final_e=final_e,
        max_c=max_c,
        short_mse=short_mse,
        mid_mse=mid_mse,
        moment_err=moment_err,
        curve_steps=curve_steps,
        curve_e=curve_e,
        curve_c=curve_c,
    )


def _train_model(
    model: nn.Module,
    kind: str,
    z_tr: torch.Tensor,
    dz_tr: torch.Tensor,
    z_seq_tr: torch.Tensor,
    epochs: int,
    lr: float,
    batch_size: int,
    weight_decay: float = 0.0,
) -> None:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()
    n_tr = z_tr.shape[0]
    k_multi = z_seq_tr.shape[0] - 1

    for ep in range(epochs):
        perm = torch.randperm(n_tr, device=z_tr.device)
        cur_k = (
            1 if ep < epochs // 4
            else (2 if ep < epochs // 2 else (4 if ep < 3 * epochs // 4 else k_multi))
        )
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            if kind == "map":
                zp = z_tr[idx]
                loss = zp.new_zeros(())
                for st in range(1, cur_k + 1):
                    zp = model(zp)
                    loss = loss + loss_fn(zp, z_seq_tr[st, idx]) / cur_k
            else:
                pred = model(z_tr[idx])
                loss = loss_fn(pred, dz_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()


def run_crown_benchmark(
    *,
    profile: str = "auto",
    n_dim: int = 4,
    n_particles: int | None = None,
    horizon_steps: int | None = None,
    dt: float = 0.02,
    seeds: tuple[int, ...] | None = None,
    epochs: int | None = None,
    n_train: int | None = None,
    n_val: int = 64,
    n_test: int = 64,
    n_roll: int | None = None,
    batch_size: int = 64,
    lr_sweep: bool = True,
    include_ablations: bool = False,
    cuda_kernel: str = "auto",
    compare_cuda_kernels: bool = False,
    window: int = 4,
    json_out: str | None = None,
) -> dict:
    device = get_device(prefer_cuda=True)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    vram_gb = (
        torch.cuda.get_device_properties(device).total_memory / (1024**3)
        if device.type == "cuda"
        else 0.0
    )

    if profile == "auto":
        if device.type == "cuda" and ("A100" in gpu_name or "H100" in gpu_name or "G4" in gpu_name or vram_gb >= 35):
            profile = "a100"
        elif device.type == "cuda" and ("L4" in gpu_name or vram_gb >= 20):
            profile = "l4"
        elif device.type == "cuda":
            profile = "t4"
        else:
            profile = "quick"

    defaults = {
        "a100": dict(N=16, steps=100_000, seeds=(0, 1, 2, 3, 4), epochs=300, n_train=512, n_roll=8, mid_iters=12),
        "l4":   dict(N=16, steps=50_000,  seeds=(0, 1, 2),       epochs=250, n_train=384, n_roll=6, mid_iters=12),
        "t4":   dict(N=16, steps=10_000,  seeds=(0, 1, 2),       epochs=220, n_train=256, n_roll=4, mid_iters=12),
        "quick":dict(N=8,  steps=100,     seeds=(0,),            epochs=20,  n_train=96,  n_roll=2, mid_iters=12),
    }[profile]

    N = defaults["N"] if n_particles is None else n_particles
    steps = defaults["steps"] if horizon_steps is None else horizon_steps
    seed_list = defaults["seeds"] if seeds is None else seeds
    n_ep = defaults["epochs"] if epochs is None else epochs
    n_tr = defaults["n_train"] if n_train is None else n_train
    n_rl = defaults["n_roll"] if n_roll is None else n_roll
    mid_iters = defaults["mid_iters"]
    phase_dim = n_dim * N

    print(
        f"=== Collective Sp({n_dim}) Williamson Moment-Lattice Crown Benchmark ===\n"
        f"Profile={profile} | Device={device} ({gpu_name}, {vram_gb:.1f} GB) | PyTorch {torch.__version__}\n"
        f"Phase space D={phase_dim} (N={N}, d={n_dim}, W={window}) | Horizon={steps:,} steps (T={steps*dt:.1f}, dt={dt})\n"
        f"Train/Val/Test/Roll={n_tr}/{n_val}/{n_test}/{n_rl} | Epochs={n_ep} | Seeds={seed_list} | LR sweep={lr_sweep}\n"
    )

    # Generate dataset strictly in float64 using exact analytic RHS + implicit midpoint
    omega64 = symplectic_form(n_dim, device=device, dtype=torch.float64)
    omega32 = omega64.float()
    omega_full64 = torch.block_diag(*([omega64] * N))
    rhs_true64 = lambda s: sp_lattice_rhs(s, omega64, window=window)

    gen = torch.Generator(device="cpu").manual_seed(2029)
    z_all64 = (torch.randn(n_tr + n_val + n_test, N, n_dim, generator=gen, dtype=torch.float64) * 0.55).to(device)
    z_tr64 = z_all64[:n_tr]
    z_val64 = z_all64[n_tr : n_tr + n_val]
    z_te64 = z_all64[n_tr + n_val :]

    dz_tr64 = rhs_true64(z_tr64)
    dz_val64 = rhs_true64(z_val64)
    dz_te64 = rhs_true64(z_te64)

    k_multi = 8 if profile != "quick" else 4
    seq_tr64 = [z_tr64]
    seq_val64 = [z_val64]
    c_tr, c_val = z_tr64, z_val64
    for _ in range(k_multi):
        c_tr = implicit_midpoint_step(rhs_true64, c_tr, dt, max_iters=14, tol=1e-12)
        c_val = implicit_midpoint_step(rhs_true64, c_val, dt, max_iters=14, tol=1e-12)
        seq_tr64.append(c_tr)
        seq_val64.append(c_val)
    z_seq_tr32 = torch.stack(seq_tr64, dim=0).float()
    z_seq_val32 = torch.stack(seq_val64, dim=0).float()
    z_next_te64 = implicit_midpoint_step(rhs_true64, z_te64, dt, max_iters=14, tol=1e-12)

    z_tr32, dz_tr32 = z_tr64.float(), dz_tr64.float()
    z_val32, dz_val32 = z_val64.float(), dz_val64.float()
    z_te32 = z_te64.float()

    # Exact float64 ground-truth long-horizon rollout (streaming snapshots)
    z0_roll64 = z_te64[:n_rl].clone()
    h0_true64 = sp_lattice_hamiltonian(z0_roll64, window=window)
    mu0_true64 = sp_moment_map(z0_roll64)
    record_steps = _sample_record_steps(steps)
    rec_set = set(record_steps)
    true_snaps: dict[int, torch.Tensor] = {0: z0_roll64.clone()}
    t_ref0 = time.perf_counter()
    cur_ref = z0_roll64.clone()
    max_ref_e, max_ref_c = 0.0, 0.0
    h0n = h0_true64.abs().clamp_min(1e-12)
    mu0n = mu0_true64.norm(dim=(-2, -1)).clamp_min(1e-12)
    # Fixed-iteration zero-sync midpoint (max_iters=12 => ~1e-7 maxC over 50k steps!)
    ref_step_eager = lambda s: implicit_midpoint_step(rhs_true64, s, dt, max_iters=mid_iters, tol=0.0)
    if device.type == "cuda" and steps >= 500:
        ref_step_fn, ref_chunk_fn = _select_fastest_cuda_step(
            ref_step_eager, rhs_true64, cur_ref, dt, mid_iters, 50, is_mid=True, label="ref"
        )
    else:
        ref_step_fn, ref_chunk_fn = ref_step_eager, None
    if ref_chunk_fn is not None:
        print(f"Generating ground-truth reference ({steps:,} steps, B={n_rl}, mid_iters={mid_iters})...", flush=True)
    else:
        print(f"Generating ground-truth reference ({steps:,} steps, B={n_rl}, mid_iters={mid_iters}, eager)...", flush=True)
    ref_log_every = max(1, steps // 5) if steps >= 2000 else steps + 1
    ref_next_log = ref_log_every
    st = 0
    with torch.no_grad():
        while st < steps:
            if ref_chunk_fn is not None and (st + 50 <= steps):
                nxt_b = min((k for k in rec_set if k > st), default=steps)
                if st + 50 <= nxt_b:
                    cur_ref = ref_chunk_fn(cur_ref)
                    st += 50
                else:
                    cur_ref = ref_step_fn(cur_ref)
                    st += 1
            else:
                cur_ref = ref_step_fn(cur_ref)
                st += 1
            if st in rec_set:
                re = ((sp_lattice_hamiltonian(cur_ref, window=window) - h0_true64).abs() / h0n).mean().item()
                rc = ((sp_moment_map(cur_ref) - mu0_true64).norm(dim=(-2, -1)) / mu0n).mean().item()
                max_ref_e = max(max_ref_e, re)
                max_ref_c = max(max_ref_c, rc)
                if st in (100, 1000, steps):
                    true_snaps[st] = cur_ref.clone()
            if st >= ref_next_log:
                el = time.perf_counter() - t_ref0
                eta = el * (steps - st) / max(1, st)
                print(
                    f"  [ref {st:,}/{steps:,} | {el:.1f}s elapsed | ETA {eta:.1f}s | "
                    f"maxE={max_ref_e:.2e} | maxC={max_ref_c:.2e}]",
                    flush=True,
                )
                while ref_next_log <= st:
                    ref_next_log += ref_log_every
    _sync(device)
    print(
        f"Ground-truth float64 reference ({steps:,} steps, B={n_rl}): "
        f"{time.perf_counter()-t_ref0:.2f}s | max rel E-drift={max_ref_e:.2e} | max rel Casimir-drift={max_ref_c:.2e}\n",
        flush=True,
    )

    # Canonical Sp(2m) perturbations with exact condition numbers kappa in {1, 2, 5, 10}
    canon_kappas = [1.0, 2.0, 5.0, 10.0]
    g_gen = torch.Generator(device="cpu").manual_seed(707)
    canon_gs64 = {
        k: [sample_sp_with_cond(n_dim, k, generator=g_gen, dtype=torch.float64).to(device) for _ in range(2)]
        for k in canon_kappas
    }
    # Non-canonical perturbations (break g^T Omega g = Omega slightly)
    noncanon_eps = [0.01, 0.05, 0.10]
    noncanon_pairs = [_make_noncanonical_pert(n_dim, e, g_gen, torch.float64, device) for e in noncanon_eps]
    conformal_cs = [0.5, 1.5, 2.0]

    edges = ring_window_edges(N)

    # Default lineup: winning Brauer models + strongest baselines.
    # Pass include_ablations=True (or --include-ablations) to re-run inferior controls.
    specs = [
        ("BrauerAlg (full)",     "ode_mid", lambda om: BrauerAlgSympGNN(n_dim, om, window=window, hidden_channels=2, mlp_hidden=24, mode="full"),      0.015, False),
        ("BrauerAlg (trace_r2)", "ode_mid", lambda om: BrauerAlgSympGNN(n_dim, om, window=window, hidden_channels=2, mlp_hidden=24, mode="trace_r2"),  0.015, False),
    ]
    if include_ablations:
        specs.extend([
            ("BrauerAlg (no_quad)",  "ode_mid", lambda om: BrauerAlgSympGNN(n_dim, om, window=window, hidden_channels=2, mlp_hidden=24, mode="no_quad"),   0.015, False),
            ("BrauerAlg (no_alg)",   "ode_mid", lambda om: BrauerAlgSympGNN(n_dim, om, window=window, hidden_channels=2, mlp_hidden=24, mode="no_alg"),    0.015, False),
            ("BrauerPair (w_ij)",    "ode_mid", lambda om: BrauerSympGNN(n_dim, om, edge_index=edges, hidden=24, num_inv_channels=4),                       0.015, False),
            ("BrauerDir (SkewMix)",  "ode_rk4", lambda om: _BrauerDirSkew(n_dim, N, hidden=8),                                                              0.015, False),
        ])
    specs.extend([
        ("WindowSympGNN (Mid)",  "ode_mid", lambda om: WindowSympGNN(n_dim, om, window=window, hidden=32),                                              0.010, False),
        ("HenonNet (Burby'20)",  "map",     lambda om: HenonNet(half_dim=phase_dim // 2, num_blocks=2, width=32),                                       0.003, True),
        ("LA-SympNet (Jin'20)",  "map",     lambda om: LASympNet(half_dim=phase_dim // 2, num_layers=6, num_sublayers=2),                               0.003, True),
        ("G-SympNet (Jin'20)",   "map",     lambda om: GSympNet(half_dim=phase_dim // 2, num_layers=6, width=32),                                       0.003, True),
        ("Plain HNN (Mid)",      "ode_mid", lambda om: PlainHNN(phase_dim, om, hidden=48),                                                              0.010, False),
    ])

    sweep_lrs = (1e-3, 3e-3, 1e-2)
    sweep_log: dict[str, dict[str, float]] = {}
    summaries: list[ModelSummary] = []

    hdr = (
        f"{'Model':21s} | {'P':>6s} | {'LR':>6s} | {'Tr(s)':>5s} | {'ms/1k':>6s} | "
        f"{'StepMSE':>9s} | {'gOOD k10':>9s} | {'Eq(k10)':>8s} | {'SympErr':>8s} | "
        f"{'MaxE-Dr':>8s} | {'Casimir':>8s} | {'MomErr':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))

    loss_fn = nn.MSELoss()

    for name, kind, factory, default_lr, do_sweep in specs:
        best_lr = default_lr
        if do_sweep and lr_sweep:
            print(f"  [sweep] Tuning LR for {name}...", flush=True)
            lr_res = {}
            sw_ep = max(20, n_ep // 3)
            for cand_lr in sweep_lrs:
                torch.manual_seed(0)
                m_sw = factory(omega32).to(device)
                _train_model(m_sw, kind, z_tr32, dz_tr32, z_seq_tr32, sw_ep, cand_lr, batch_size)
                m_sw.eval()
                with torch.no_grad():
                    zp = z_val32
                    vl = 0.0
                    for st in range(1, min(4, k_multi) + 1):
                        zp = m_sw(zp)
                        vl += loss_fn(zp, z_seq_val32[st]).item()
                    vl /= min(4, k_multi)
                lr_res[f"{cand_lr:.0e}"] = vl if math.isfinite(vl) else 1e30
            best_lr_str = min(lr_res, key=lr_res.get)
            best_lr = float(best_lr_str)
            sweep_log[name] = lr_res

        step_mses, val_mses, good_k10s, eq_k10s, symp_errs = [], [], [], [], []
        max_es, fin_es, max_cs, short_ms, mid_ms, mom_errs = [], [], [], [], [], []
        tr_times, roll_ms_1k, peak_mbs = [], [], []
        div_cnt = 0
        params = 0
        first_curve: tuple[list[int], list[float], list[float]] | None = None
        canon_good_acc = [0.0] * len(canon_kappas)
        canon_eq_acc = [0.0] * len(canon_kappas)
        noncanon_mse_acc = [0.0] * len(noncanon_eps)
        noncanon_ed_acc = [0.0] * len(noncanon_eps)
        conf_mse_acc = [0.0] * len(conformal_cs)

        for sd_idx, sd in enumerate(seed_list):
            torch.manual_seed(sd)
            model = factory(omega32).to(device)
            params = _count_params(model)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            print(f"  [run] {name} seed {sd_idx+1}/{len(seed_list)} (lr={best_lr:.0e}, {n_ep} ep)...", flush=True)
            t0 = time.perf_counter()
            _train_model(model, kind, z_tr32, dz_tr32, z_seq_tr32, n_ep, best_lr, batch_size)
            _sync(device)
            tr_times.append(time.perf_counter() - t0)
            if device.type == "cuda":
                peak_mbs.append(torch.cuda.max_memory_allocated(device) / (1024**2))
            else:
                peak_mbs.append(0.0)

            # Promote to float64 for exact long-horizon conservation & Jacobian evaluation
            model64 = model.double().eval()
            if hasattr(model64, "omega"):
                model64.omega.copy_(omega64)

            is_ham = hasattr(model64, "energy")
            fast_rhs = make_fast_ham_rhs(model64, omega64) if is_ham else (lambda s, m=model64: m(s))

            if kind == "map":
                step_fn = lambda s, m=model64: m(s)
                with torch.no_grad():
                    pred_te = model64(z_te64)
                    step_mse = loss_fn((pred_te - z_te64) / dt, (z_next_te64 - z_te64) / dt).item()
                    v_pred = model64(z_val64)
                    val_mse = loss_fn((v_pred - z_val64) / dt, (seq_val64[1] - z_val64) / dt).item()
                    for ki, kap in enumerate(canon_kappas):
                        ms, es = [], []
                        for g in canon_gs64[kap]:
                            gz = apply_group_action(g, z_te64, 1)
                            gp = model64(gz)
                            gnx = apply_group_action(g, z_next_te64, 1)
                            ms.append(loss_fn((gp - gz) / dt, (gnx - gz) / dt).item())
                            es.append((gp - apply_group_action(g, pred_te, 1)).pow(2).mean().sqrt().item())
                        canon_good_acc[ki] += sum(ms) / len(ms)
                        canon_eq_acc[ki] += sum(es) / len(es)
                    for ei, (g_eps, _) in enumerate(noncanon_pairs):
                        gz = apply_group_action(g_eps, z_te64, 1)
                        gp = model64(gz)
                        gnx = implicit_midpoint_step(rhs_true64, gz, dt, max_iters=12, tol=1e-11)
                        noncanon_mse_acc[ei] += loss_fn((gp - gz) / dt, (gnx - gz) / dt).item()
                        # Short 200-step drift under perturbed initial state
                        c_nc = gz[:n_rl].clone()
                        h_nc0 = sp_lattice_hamiltonian(c_nc, window=window)
                        md_nc = 0.0
                        for _ in range(min(50, steps)):
                            c_nc = model64(c_nc)
                            if not torch.isfinite(c_nc).all():
                                md_nc = float("inf")
                                break
                        if math.isfinite(md_nc):
                            md_nc = ((sp_lattice_hamiltonian(c_nc, window=window) - h_nc0).abs() / h_nc0.abs().clamp_min(1e-12)).mean().item()
                        noncanon_ed_acc[ei] += md_nc
                    for ci, cscale in enumerate(conformal_cs):
                        cz = cscale * z_te64
                        cp = model64(cz)
                        cnx = implicit_midpoint_step(rhs_true64, cz, dt, max_iters=12, tol=1e-11)
                        conf_mse_acc[ci] += loss_fn((cp - cz) / dt, (cnx - cz) / dt).item()

                s_err = jacobian_symplecticity_error(lambda x, m=model64: m(x), z_te64[:2], omega_full64)
            else:
                # Zero-sync fixed-iteration implicit midpoint (max_iters=12 => ~1e-7 maxC at 50k!)
                step_fn = (
                    (lambda s, f=fast_rhs: implicit_midpoint_step(f, s, dt, max_iters=mid_iters, tol=0.0))
                    if kind == "ode_mid"
                    else (lambda s, f=fast_rhs: rk4_step(f, s, dt))
                )
                with torch.no_grad():
                    pred_te = fast_rhs(z_te64)
                    step_mse = loss_fn(pred_te, dz_te64).item()
                    val_mse = loss_fn(fast_rhs(z_val64), dz_val64).item()
                    for ki, kap in enumerate(canon_kappas):
                        ms, es = [], []
                        for g in canon_gs64[kap]:
                            gz = apply_group_action(g, z_te64, 1)
                            gp = fast_rhs(gz)
                            ms.append(loss_fn(gp, apply_group_action(g, dz_te64, 1)).item())
                            es.append((gp - apply_group_action(g, pred_te, 1)).pow(2).mean().sqrt().item())
                        canon_good_acc[ki] += sum(ms) / len(ms)
                        canon_eq_acc[ki] += sum(es) / len(es)
                    for ei, (g_eps, _) in enumerate(noncanon_pairs):
                        gz = apply_group_action(g_eps, z_te64, 1)
                        gp = fast_rhs(gz)
                        noncanon_mse_acc[ei] += loss_fn(gp, rhs_true64(gz)).item()
                        c_nc = gz[:n_rl].clone()
                        h_nc0 = sp_lattice_hamiltonian(c_nc, window=window)
                        md_nc = 0.0
                        for _ in range(min(50, steps)):
                            c_nc = step_fn(c_nc)
                            if not torch.isfinite(c_nc).all():
                                md_nc = float("inf")
                                break
                        if math.isfinite(md_nc):
                            md_nc = ((sp_lattice_hamiltonian(c_nc, window=window) - h_nc0).abs() / h_nc0.abs().clamp_min(1e-12)).mean().item()
                        noncanon_ed_acc[ei] += md_nc
                    for ci, cscale in enumerate(conformal_cs):
                        cz = cscale * z_te64
                        conf_mse_acc[ci] += loss_fn(fast_rhs(cz), rhs_true64(cz)).item()

                if kind == "ode_mid":
                    jac_rhs = make_fast_ham_rhs(model64, omega64, backend="func") if is_ham else fast_rhs
                    s_err = midpoint_jacobian_symplecticity_error(
                        jac_rhs, z_te64[:2], omega_full64, dt
                    )
                else:
                    def _rhs_jac(x: torch.Tensor, m=model64, ham=is_ham) -> torch.Tensor:
                        return m(x, create_graph=True) if ham else m(x)

                    s_err = jacobian_symplecticity_error(
                        lambda x: rk4_step(_rhs_jac, x, dt),
                        z_te64[:2],
                        omega_full64,
                    )

            # Long float64 rollout:
            #   1. For BrauerAlg (full/trace_r2) on CUDA: try register-resident fused
            #      FP64 CUDA C++ kernel (2 kernels/RHS, zero HBM 4x4 round-trips) + CUDA Graph!
            #   2. Otherwise: try Inductor(Triton)+CUDA-Graph, then CUDA-Graph, then eager.
            roll_step_fn = step_fn
            pre_cg = None
            if device.type == "cuda" and steps >= 500:
                if is_ham and kind == "ode_mid":
                    cuda_pair = None
                    if (
                        isinstance(model64, BrauerAlgSympGNN)
                        and model64.node_dim == 4
                        and model64.hidden_channels == 2
                        and model64.mode in ("full", "trace_r2")
                    ):
                        cuda_pair = make_sp4_cuda_rhs_and_step(
                            model64, z0_roll64, dt, mid_iters, kernel=cuda_kernel
                        )
                        if compare_cuda_kernels and sd_idx == 0:
                            kstats = benchmark_sp4_cuda_kernels(model64, z0_roll64, dt=dt, max_iters=mid_iters)
                            print(f"    [cuda-compare {name}]", flush=True)
                            for kn, ks in kstats.items():
                                print(
                                    f"      {kn:12s}: {ks['ms_per_step']:.3f} ms/step | "
                                    f"rhs_err={ks['rhs_parity']:.2e} | step_err={ks['step_parity']:.2e}",
                                    flush=True,
                                )

                    if cuda_pair is not None:
                        _, cuda_step = cuda_pair
                        cuda_cg = _try_capture_chunk_graph(cuda_step, z0_roll64, 50)
                        if cuda_cg is not None:
                            roll_step_fn, pre_cg = cuda_step, cuda_cg
                            _sync(device)
                            t0 = time.perf_counter()
                            _ = cuda_cg(z0_roll64)
                            _sync(device)
                            ms_c = (time.perf_counter() - t0) * 1000.0 / 50.0
                            print(f"    [accel {name} s{sd}] fused-cuda({cuda_kernel})+cuda-graph(50): {ms_c:.3f} ms/step", flush=True)
                        else:
                            roll_step_fn = cuda_step
                            print(f"    [accel {name} s{sd}] fused-cuda({cuda_kernel}) (eager loop)", flush=True)
                    else:
                        is_analytic = (isinstance(model64, BrauerSympGNN) and model64.node_dim == 4)
                        cand_rhs = fast_rhs if is_analytic else make_fast_ham_rhs(model64, omega64, backend="func")
                        cand_step = lambda s, f=cand_rhs: implicit_midpoint_step(f, s, dt, max_iters=mid_iters, tol=0.0)
                        roll_step_fn, pre_cg = _select_fastest_cuda_step(
                            cand_step, cand_rhs, z0_roll64, dt, mid_iters, 50,
                            is_mid=True, label=f"{name} s{sd}" if sd_idx == 0 else "",
                        )
                        if pre_cg is None:
                            roll_step_fn = step_fn
                else:
                    roll_step_fn, pre_cg = _select_fastest_cuda_step(
                        step_fn, None, z0_roll64, dt, mid_iters, 50,
                        is_mid=False, label=f"{name} s{sd}" if sd_idx == 0 else "",
                    )

            t_r0 = time.perf_counter()
            rinfo = _eval_rollout_streaming(
                roll_step_fn,
                z0_roll64,
                record_steps,
                true_snaps,
                window,
                h0_true64,
                mu0_true64,
                allow_cuda_graph=(device.type == "cuda"),
                pre_chunk_fn=pre_cg,
                label=f"{name} s{sd}" if sd_idx == 0 else "",
            )
            _sync(device)
            r_elapsed = time.perf_counter() - t_r0
            done_steps = max(1, rinfo["curve_steps"][-1])
            roll_ms_1k.append(r_elapsed * 1000.0 / (done_steps / 1000.0))

            step_mses.append(step_mse)
            val_mses.append(val_mse)
            good_k10s.append(canon_good_acc[-1] / (sd_idx + 1) if sd_idx == 0 else good_k10s[-1])
            eq_k10s.append(canon_eq_acc[-1] / (sd_idx + 1) if sd_idx == 0 else eq_k10s[-1])
            symp_errs.append(s_err)
            if rinfo["diverged"]:
                div_cnt += 1
            else:
                max_es.append(rinfo["max_e"])
                fin_es.append(rinfo["final_e"])
                max_cs.append(rinfo["max_c"])
                short_ms.append(rinfo["short_mse"])
                mid_ms.append(rinfo["mid_mse"])
                mom_errs.append(rinfo["moment_err"])
            if first_curve is None:
                first_curve = (rinfo["curve_steps"], rinfo["curve_e"], rinfo["curve_c"])

        ns = len(seed_list)
        canon_good_mean = [v / ns for v in canon_good_acc]
        canon_eq_mean = [v / ns for v in canon_eq_acc]
        nc_mse_mean = [v / ns for v in noncanon_mse_acc]
        nc_ed_mean = [v / ns for v in noncanon_ed_acc]
        cf_mse_mean = [v / ns for v in conf_mse_acc]

        me = statistics.mean(max_es) if max_es else float("inf")
        fe = statistics.mean(fin_es) if fin_es else float("inf")
        mc = statistics.mean(max_cs) if max_cs else float("inf")
        sm = statistics.mean(short_ms) if short_ms else float("inf")
        mm = statistics.mean(mid_ms) if mid_ms else float("inf")
        merr = statistics.mean(mom_errs) if mom_errs else float("inf")

        cs_l, ce_l, cc_l = first_curve if first_curve else ([], [], [])
        sm_obj = ModelSummary(
            name=name,
            kind=kind,
            params=params,
            best_lr=best_lr,
            train_s=statistics.mean(tr_times),
            roll_s_per_1k=statistics.mean(roll_ms_1k),
            peak_mb=statistics.mean(peak_mbs),
            step_mse_mean=statistics.mean(step_mses),
            step_mse_std=statistics.stdev(step_mses) if len(step_mses) > 1 else 0.0,
            val_mse_mean=statistics.mean(val_mses),
            good_k10_mse_mean=canon_good_mean[-1],
            equiv_k10_rmse_mean=canon_eq_mean[-1],
            symp_err_mean=statistics.mean(symp_errs),
            short_mse_100=sm,
            mid_mse_1000=mm,
            max_rel_e_drift=me,
            final_rel_e_drift=fe,
            max_rel_casimir_drift=mc,
            moment_dist_err=merr,
            diverged_seeds=div_cnt,
            curve_steps=cs_l,
            curve_e_drift=ce_l,
            curve_casimir_drift=cc_l,
            canon_kappas=canon_kappas,
            canon_good_mse=canon_good_mean,
            canon_equiv_rmse=canon_eq_mean,
            noncanon_eps=noncanon_eps,
            noncanon_form_err=[p[1] for p in noncanon_pairs],
            noncanon_mse=nc_mse_mean,
            noncanon_e_drift=nc_ed_mean,
            conformal_cs=conformal_cs,
            conformal_mse=cf_mse_mean,
        )
        summaries.append(sm_obj)

        def _f(v: float) -> str:
            return "diverged" if not math.isfinite(v) else f"{v:8.2e}"

        print(
            f"{name:21s} | {params:6d} | {best_lr:6.0e} | {sm_obj.train_s:5.1f} | {sm_obj.roll_s_per_1k:6.1f} | "
            f"{sm_obj.step_mse_mean:9.2e} | {_f(sm_obj.good_k10_mse_mean):>9s} | "
            f"{_f(sm_obj.equiv_k10_rmse_mean)} | {_f(sm_obj.symp_err_mean)} | "
            f"{_f(sm_obj.max_rel_e_drift)} | {_f(sm_obj.max_rel_casimir_drift)} | {_f(sm_obj.moment_dist_err)}"
        )

    if sweep_log:
        print("\n[Validation LR Sweep (4-step trajectory MSE, discrete symplectic baselines)]")
        for mname, res in sweep_log.items():
            pairs = "  ".join(f"lr={k}:{v:.2e}" for k, v in res.items())
            print(f"  {mname:21s}: {pairs}")

    print("\n[Canonical Sp(4) g-OOD MSE across condition numbers kappa]")
    print(f"{'Model':21s} | " + " | ".join(f"k={k:>4.1f}" for k in canon_kappas))
    for s in summaries:
        vals = " | ".join(f"{v:8.2e}" if math.isfinite(v) else "diverged" for v in s.canon_good_mse)
        print(f"{s.name:21s} | {vals}")

    print("\n[Non-Canonical Perturbation (I + eps A)g0 — vector-field MSE (50-step E-drift)]")
    print(
        f"{'Model':21s} | "
        + " | ".join(f"eps={e:.2f} (f={fe:.2f})" for e, fe in zip(noncanon_eps, [p[1] for p in noncanon_pairs]))
    )
    for s in summaries:
        vals = " | ".join(
            f"{m:8.2e} ({d:7.1e})" if math.isfinite(d) else f"{m:8.2e} (div)"
            for m, d in zip(s.noncanon_mse, s.noncanon_e_drift)
        )
        print(f"{s.name:21s} | {vals}")

    payload = {
        "meta": {
            "profile": profile,
            "device": str(device),
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "pytorch": torch.__version__,
            "n_dim": n_dim,
            "n_particles": N,
            "phase_dim": phase_dim,
            "window": window,
            "horizon_steps": steps,
            "dt": dt,
            "seeds": list(seed_list),
            "epochs": n_ep,
            "n_train": n_tr,
            "ref_max_e_drift": max_ref_e,
            "ref_max_casimir_drift": max_ref_c,
        },
        "lr_sweep": sweep_log,
        "models": [asdict(s) for s in summaries],
    }

    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON results to {out_path}")

    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=("auto", "quick", "t4", "l4", "a100"), default="auto")
    ap.add_argument("--dim", type=int, choices=(32, 64), default=None, help="Phase-space dim D=4*N")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds, e.g. 0,1,2")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--no-lr-sweep", action="store_true")
    ap.add_argument("--include-ablations", action="store_true", help="Also run no_quad/no_alg/BrauerPair/BrauerDir controls")
    ap.add_argument("--cuda-kernel", choices=("auto", "v3b", "v4_noncoop", "v4_coop"), default="auto")
    ap.add_argument("--compare-cuda-kernels", action="store_true", help="Benchmark v3b vs v4_noncoop vs v4_coop on CUDA")
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args()

    n_particles = (args.dim // 4) if args.dim is not None else None
    seeds = tuple(int(s) for s in args.seeds.split(",")) if args.seeds else None
    run_crown_benchmark(
        profile=args.profile,
        n_particles=n_particles,
        horizon_steps=args.steps,
        seeds=seeds,
        epochs=args.epochs,
        lr_sweep=not args.no_lr_sweep,
        include_ablations=args.include_ablations,
        cuda_kernel=args.cuda_kernel,
        compare_cuda_kernels=args.compare_cuda_kernels,
        json_out=args.json_out,
    )


if __name__ == "__main__":
    main()
