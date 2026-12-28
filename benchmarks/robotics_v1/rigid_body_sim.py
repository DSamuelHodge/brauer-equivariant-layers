"""Offline exact coupled asymmetric rigid-body physics & 2,000-step Lie-Poisson rollouts.

Simulates ``N`` asymmetric rigid bodies on ``(R^3 x R^3 x SO(3) x so(3)*)^N`` with:
  - Full SPD (non-diagonal) body-frame inertia tensors ``I_i^b = Q_i diag(I_1, I_2, I_3) Q_i^T``.
  - Smooth ``SE(3)``-invariant pairwise potential coupling positions, body-frame dipoles,
    and world-frame inertia/quadrupole tensors.
  - Optional uniform gravity ``g`` (explicitly breaking ``SE(3)`` to the surviving fixed-``g``
    spatial subgroup ``SO(2)_{g_hat} |x R^3`` for ``(F, tau)`` while shifting ``U`` by
    ``-M g.t`` under vertical translation).
  - Exact ``float64`` ground truth integrated via ``LiePoissonSplittingIntegrator``.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch

from brauer_equivariant import (
    LiePoissonSplittingIntegrator,
    apply_cutoff,
    energy_force_torque,
    sample_group_element,
)


def make_full_spd_inertias(
    n_bodies: int,
    seed: int = 2026,
    *,
    identical: bool = False,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate masses ``(N,)`` and full SPD (non-diagonal) body inertia tensors ``(N, 3, 3)``."""
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed + 11)
    if identical:
        Q0 = sample_group_element("SO", 3, generator=gen, dtype=dtype)
        lam0 = torch.tensor([1.0, 1.7, 2.5], dtype=dtype)
        I0 = Q0 @ torch.diag(lam0) @ Q0.T
        masses = torch.ones(n_bodies, dtype=dtype)
        I_body = I0.unsqueeze(0).expand(n_bodies, 3, 3).clone()
        return masses, I_body

    masses_list = []
    I_list = []
    for _ in range(n_bodies):
        masses_list.append(float(rng.uniform(0.8, 1.6)))
        lam = torch.tensor(sorted(rng.uniform(0.8, 2.6, size=3).tolist()), dtype=dtype)
        Q = sample_group_element("SO", 3, generator=gen, dtype=dtype)
        I_mat = Q @ torch.diag(lam) @ Q.T
        I_list.append(0.5 * (I_mat + I_mat.T))
    return torch.tensor(masses_list, dtype=dtype), torch.stack(I_list, dim=0)


def coupled_rigid_body_energy(
    p: torch.Tensor,
    R_body: torch.Tensor,
    I_body: torch.Tensor,
    *,
    masses: torch.Tensor | None = None,
    gravity: torch.Tensor | None = None,
    rcut: float = 8.0,
) -> torch.Tensor:
    """Smooth ``SE(3)``-invariant pairwise potential coupling positions & body frames.

    Includes:
      - Softened harmonic/repulsive distance potential.
      - Body-axis dipole-dipole alignment coupling ``(d_i . d_j)`` (``d_i = R_i e_1``).
      - Asymmetric quadrupole coupling ``tr(I_i^w I_j^w)`` (``I_i^w = R_i I_i^b R_i^T``).
      - Optional uniform gravity term ``U_g = -sum_i m_i g . p_i``.
    """
    b_size, n_bodies, _ = p.shape
    diff = p.unsqueeze(2) - p.unsqueeze(1)  # (B, N, N, 3)
    eye = torch.eye(n_bodies, dtype=torch.bool, device=p.device).unsqueeze(0)
    r_sq = (diff * diff).sum(dim=-1) + eye.to(p.dtype)
    r = torch.sqrt(r_sq)
    env = torch.where(eye, torch.zeros_like(r), apply_cutoff(r, rcut, "polynomial"))

    # Radial soft well centered near r0 = 2.6
    u_rad = 0.35 * (r - 2.6).pow(2) + 0.15 / (r_sq + 0.6)
    # Frame-dependent dipole alignment (axis 0 of each body frame)
    d = R_body[..., :, 0]  # (B, N, 3)
    dd = torch.matmul(d, d.transpose(-1, -2))  # (B, N, N)
    u_dip = -0.25 * dd / (r_sq + 0.8)
    # Inertia-quadrupole coupling tr(I_i^w I_j^w)
    I_w = torch.matmul(torch.matmul(R_body, I_body), R_body.transpose(-1, -2))
    I_flat = I_w.reshape(b_size, n_bodies, 9)
    u_quad = -0.04 * torch.matmul(I_flat, I_flat.transpose(-1, -2)) / (r_sq + 1.0)

    E = 0.5 * ((u_rad + u_dip + u_quad) * env).sum(dim=(-2, -1))
    if gravity is not None:
        m = masses if masses is not None else torch.ones((b_size, n_bodies), dtype=p.dtype, device=p.device)
        E = E - (m.unsqueeze(-1) * gravity.unsqueeze(1) * p).sum(dim=(-2, -1))
    return E


def rollout_rigid_bodies(
    force_torque_fn: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    masses: torch.Tensor,
    I_body: torch.Tensor,
    p0: torch.Tensor,
    P0: torch.Tensor,
    R0: torch.Tensor,
    pi0: torch.Tensor,
    *,
    n_steps: int = 2000,
    dt: float = 0.01,
    sample_every: int = 20,
) -> dict[str, Any]:
    """Run ``LiePoissonSplittingIntegrator`` and measure exact conservation metrics."""
    integ = LiePoissonSplittingIntegrator(masses, I_body)
    p, P, R, pi = p0.clone(), P0.clone(), R0.clone(), pi0.clone()

    U, F, tau = force_torque_fn(p, R)
    E0 = integ.kinetic_energy(P, pi) + U
    P_tot0 = P.sum(dim=1)
    L_tot0 = (torch.linalg.cross(p, P, dim=-1) + torch.matmul(R, pi.unsqueeze(-1)).squeeze(-1)).sum(dim=1)
    C0 = (pi * pi).sum(dim=-1)  # per-body Casimir ||pi_i||^2
    eye3 = torch.eye(3, dtype=R.dtype, device=R.device)

    max_e_drift = 0.0
    max_p_drift = 0.0
    max_l_drift = 0.0
    max_c_drift = 0.0
    max_so3_err = 0.0
    max_det_err = 0.0

    p_traj = [p.detach().clone()]
    R_traj = [R.detach().clone()]

    for step_idx in range(1, n_steps + 1):
        p, P, R, pi, U, F, tau = integ.step(force_torque_fn, p, P, R, pi, dt, F_cur=F, tau_cur=tau)
        if step_idx % sample_every == 0 or step_idx == n_steps:
            E = integ.kinetic_energy(P, pi) + U
            e_rel = float(((E - E0).abs() / E0.abs().clamp(min=1e-8)).max().item())
            p_d = float((P.sum(dim=1) - P_tot0).abs().max().item())
            L_tot = (torch.linalg.cross(p, P, dim=-1) + torch.matmul(R, pi.unsqueeze(-1)).squeeze(-1)).sum(dim=1)
            l_d = float((L_tot - L_tot0).abs().max().item())
            C = (pi * pi).sum(dim=-1)
            c_d = float(((C - C0).abs() / C0.clamp(min=1e-8)).max().item())
            so3_e = float((torch.matmul(R.transpose(-1, -2), R) - eye3).abs().max().item())
            det_e = float((torch.det(R) - 1.0).abs().max().item())

            max_e_drift = max(max_e_drift, e_rel)
            max_p_drift = max(max_p_drift, p_d)
            max_l_drift = max(max_l_drift, l_d)
            max_c_drift = max(max_c_drift, c_d)
            max_so3_err = max(max_so3_err, so3_e)
            max_det_err = max(max_det_err, det_e)
            p_traj.append(p.detach().clone())
            R_traj.append(R.detach().clone())

    return {
        "max_rel_e_drift": max_e_drift,
        "max_p_drift": max_p_drift,
        "max_l_drift": max_l_drift,
        "max_casimir_drift": max_c_drift,
        "max_so3_orth_err": max_so3_err,
        "max_so3_det_err": max_det_err,
        "p_traj": torch.stack(p_traj, dim=0),
        "R_traj": torch.stack(R_traj, dim=0),
    }


def _sample_states(
    n_samples: int,
    n_bodies: int,
    masses: torch.Tensor,
    I_body: torch.Tensor,
    rng: np.random.Generator,
    gen: torch.Generator,
    *,
    gravity: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    # Arrange bodies around a loose cluster with random positions and proper SO(3) frames
    p_list, R_list = [], []
    for _ in range(n_samples):
        ang = np.linspace(0, 2 * np.pi, n_bodies, endpoint=False) + rng.uniform(-0.15, 0.15, size=n_bodies)
        rad = rng.uniform(2.0, 2.9, size=n_bodies)
        z = rng.uniform(-0.7, 0.7, size=n_bodies)
        p_i = np.stack([rad * np.cos(ang), rad * np.sin(ang), z], axis=-1)
        p_i -= p_i.mean(axis=0, keepdims=True)
        p_list.append(torch.from_numpy(p_i.astype(np.float64)))
        R_list.append(torch.stack([sample_group_element("SO", 3, generator=gen, dtype=torch.float64) for _ in range(n_bodies)]))

    p_all = torch.stack(p_list, dim=0)
    R_all = torch.stack(R_list, dim=0)
    I_all = I_body.unsqueeze(0).expand(n_samples, n_bodies, 3, 3).clone()
    m_all = masses.unsqueeze(0).expand(n_samples, n_bodies).clone()
    g_all = gravity.unsqueeze(0).expand(n_samples, 3).clone() if gravity is not None else None

    def _fn(pi: torch.Tensor, Ri: torch.Tensor) -> torch.Tensor:
        return coupled_rigid_body_energy(pi, Ri, I_all, masses=m_all, gravity=g_all)

    U, F, tau = energy_force_torque(_fn, p_all, R_all, create_graph=False)
    out = {
        "p": p_all.to(out_dtype),
        "R": R_all.to(out_dtype),
        "U": U.detach().to(out_dtype),
        "F": F.detach().to(out_dtype),
        "tau": tau.detach().to(out_dtype),
    }
    return out


def generate_rigid_body_dataset(
    n_bodies: int = 4,
    *,
    n_train: int = 128,
    n_test: int = 40,
    with_gravity: bool = False,
    split_seed: int = 2026,
) -> dict[str, Any]:
    rng = np.random.default_rng(split_seed + 100 * n_bodies)
    gen = torch.Generator().manual_seed(split_seed + 100 * n_bodies)
    masses, I_body = make_full_spd_inertias(n_bodies, seed=split_seed + n_bodies, identical=False)
    gravity = torch.tensor([0.0, 0.0, -0.5], dtype=torch.float64) if with_gravity else None

    tr = _sample_states(n_train, n_bodies, masses, I_body, rng, gen, gravity=gravity)
    te = _sample_states(n_test, n_bodies, masses, I_body, rng, gen, gravity=gravity)

    # Initial condition for 2,000-step Lie-Poisson rollout (strictly float64 — zero float32 round-trip!)
    roll = _sample_states(2, n_bodies, masses, I_body, rng, gen, gravity=gravity, out_dtype=torch.float64)
    P0 = torch.from_numpy(rng.normal(0.0, 0.15, size=(2, n_bodies, 3)).astype(np.float64))
    P0 = P0 - P0.mean(dim=1, keepdim=True)
    pi0 = torch.from_numpy(rng.normal(0.0, 0.25, size=(2, n_bodies, 3)).astype(np.float64))

    u_mean = float(tr["U"].mean().item())
    u_std = float(tr["U"].std().item()) + 1e-8
    return {
        "n_bodies": n_bodies,
        "with_gravity": with_gravity,
        "masses": masses,
        "I_body": I_body,
        "gravity": gravity,
        "u_mean": u_mean,
        "u_std": u_std,
        "train": tr,
        "test": te,
        "rollout_init": {
            "p0": roll["p"],
            "P0": P0,
            "R0": roll["R"],
            "pi0": pi0,
        },
    }
