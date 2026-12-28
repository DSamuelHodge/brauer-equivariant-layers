"""Reusable domain-agnostic Cartesian Brauer physical primitives.

Provides the common algebraic building blocks shared across isolated molecules,
periodic crystals (full triclinic PBC + Cauchy/virial stress), and rigid-body
robotics (proper ``SE(3)`` chirality + Lie-group torques):

- Smooth cutoff envelopes (``cosine`` C^1 and ``polynomial`` C^2 quintic).
- Symmetric 3x3 packing helpers (exact even for non-symmetric ``X``).
- ``BrauerCartesianInteraction``: ``O(3)``/``SO(3)`` tensor-power message passing
  powered by ``OrthogonalAlgebraicLayer`` (zero CG transforms, zero spherical harmonics).
- ``BrauerInvariantReadout``: node + optional ``undirected_edge`` / ``edge`` invariant
  readout with explicit ``chiral`` and ``edge_asinh`` controls.
- ``periodic_radius_graph``: exact reciprocal-lattice Cartesian-sphere PBC neighbor
  finder supporting arbitrary skewed triclinic cells, unimodular ``GL_3(Z)`` basis
  changes, and wrapping-invariant integer shifts (with full autograd through both
  ``R`` and ``cell``).
- ``energy_force_stress``: conservative forces and symmetric Cauchy/virial stress
  via autograd with respect to infinitesimal symmetric strain.
- ``so3_hat``, ``so3_vee``, ``so3_exp``: numerically stable Lie-algebra / Rodrigues
  exponential utilities.
- ``energy_force_torque``: conservative forces and left-trivialized body-frame
  torques on ``SE(3)^N``.
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn

from .layers import OrthogonalAlgebraicLayer


# ---------------------------------------------------------------------------
# Smooth cutoff envelopes & symmetric 3x3 packing
# ---------------------------------------------------------------------------

def cosine_cutoff(r: torch.Tensor, rcut: float) -> torch.Tensor:
    """C^1-continuous cosine envelope (f(rcut) = f'(rcut) = 0)."""
    return torch.where(
        r < rcut,
        0.5 * (1.0 + torch.cos(math.pi * r / rcut)),
        torch.zeros_like(r),
    )


def polynomial_cutoff(r: torch.Tensor, rcut: float) -> torch.Tensor:
    """C^2-continuous quintic smoothstep envelope (f(rcut) = f'(rcut) = f''(rcut) = 0)."""
    x = (r / rcut).clamp(min=0.0, max=1.0)
    x3 = x * x * x
    return torch.where(
        r < rcut,
        1.0 - 10.0 * x3 + 15.0 * x3 * x - 6.0 * x3 * x * x,
        torch.zeros_like(r),
    )


def apply_cutoff(r: torch.Tensor, rcut: float, cutoff_type: str = "polynomial") -> torch.Tensor:
    if cutoff_type == "cosine":
        return cosine_cutoff(r, rcut)
    if cutoff_type == "polynomial":
        return polynomial_cutoff(r, rcut)
    raise ValueError(f"cutoff_type must be 'cosine' or 'polynomial', got {cutoff_type!r}.")


def u6_from_u(u: torch.Tensor) -> torch.Tensor:
    """Upper-triangular quadratic monomials ``(xx, yy, zz, xy, xz, yz)`` of ``u (..., 3)``."""
    return torch.stack(
        (
            u[..., 0] * u[..., 0],
            u[..., 1] * u[..., 1],
            u[..., 2] * u[..., 2],
            u[..., 0] * u[..., 1],
            u[..., 0] * u[..., 2],
            u[..., 1] * u[..., 2],
        ),
        dim=-1,
    )


def sym6_from_3x3(x: torch.Tensor) -> torch.Tensor:
    """Extract 6-vector ``s`` from ``x (..., 3, 3)`` such that ``s . u6 == u^T x u`` for ANY ``x``."""
    return torch.stack(
        (
            x[..., 0, 0],
            x[..., 1, 1],
            x[..., 2, 2],
            x[..., 0, 1] + x[..., 1, 0],
            x[..., 0, 2] + x[..., 2, 0],
            x[..., 1, 2] + x[..., 2, 1],
        ),
        dim=-1,
    )


def mat3x3_from_sym6(s6: torch.Tensor) -> torch.Tensor:
    """Reconstruct symmetric 3x3 matrix from ``(xx, yy, zz, xy, xz, yz)``."""
    xx, yy, zz, xy, xz, yz = s6.unbind(dim=-1)
    r0 = torch.stack((xx, xy, xz), dim=-1)
    r1 = torch.stack((xy, yy, yz), dim=-1)
    r2 = torch.stack((xz, yz, zz), dim=-1)
    return torch.stack((r0, r1, r2), dim=-2)


# ---------------------------------------------------------------------------
# Periodic boundary geometry & Cauchy/virial stress
# ---------------------------------------------------------------------------

def periodic_radius_graph(
    R: torch.Tensor,
    cell: torch.Tensor,
    rcut: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Cartesian-sphere periodic neighbor list for arbitrary triclinic cells.

    Handles:
      - Skewed / triclinic cells ``cell`` of shape ``(B, 3, 3)`` (rows = lattice vectors
        ``a_1, a_2, a_3``).
      - Arbitrary unimodular ``GL_3(Z)`` lattice-basis changes ``cell -> U @ cell``.
      - Arbitrary periodic atom wrapping ``f_i -> f_i + n_i`` (``n_i in Z^3``).
      - Cutoffs larger than half the minimum box width (``rcut > d_min / 2``).
      - Detached integer shift selection with **full autograd** flowing through both
        ``R`` and ``cell`` via ``rij = R[b, dst] + shift_total @ cell[b] - R[b, src]``.

    Args:
        R: Atomic Cartesian positions ``(B, N, 3)``.
        cell: Row-major lattice matrices ``(B, 3, 3)``.
        rcut: Strictly positive real-space cutoff radius.

    Returns:
        ``(b_idx, src, dst, rij)`` where ``b_idx, src, dst`` are 1D ``long`` tensors
        of length ``E_act`` and ``rij = R[b, dst] + shift @ cell[b] - R[b, src]``
        has shape ``(E_act, 3)`` with ``0 < ||rij||_2 < rcut``.
        Self-images ``(src == dst, shift == 0)`` are excluded, while non-zero self
        periodic images ``(src == dst, shift != 0)`` within ``rcut`` ARE included.
    """
    if R.ndim != 3 or R.shape[-1] != 3:
        raise ValueError(f"Expected R with shape (B, N, 3), got {tuple(R.shape)}.")
    if cell.ndim != 3 or cell.shape != (R.shape[0], 3, 3):
        raise ValueError(f"Expected cell with shape ({R.shape[0]}, 3, 3), got {tuple(cell.shape)}.")
    if rcut <= 0.0 or not math.isfinite(rcut):
        raise ValueError(f"rcut must be finite and positive, got {rcut}.")

    b_size, n_atoms, _ = R.shape
    device = R.device
    dtype = R.dtype

    with torch.no_grad():
        Rd = R.detach().to(torch.float64)
        Ld = cell.detach().to(torch.float64)
        dets = torch.det(Ld)
        if torch.any(dets.abs() <= 1e-12):
            raise ValueError(
                f"Degenerate periodic cell detected: min |det(cell)| = {dets.abs().min().item():.3e}."
            )
        inv_L = torch.linalg.inv(Ld)  # (B, 3, 3)

        # Wrap coordinates into fractional [0, 1)^3 solely to bound the integer shift search.
        frac_raw = torch.matmul(Rd, inv_L)  # (B, N, 3)
        n_wrap = torch.floor(frac_raw).to(torch.long)  # (B, N, 3)
        frac_wrap = frac_raw - n_wrap.to(torch.float64)
        R_wrap = torch.matmul(frac_wrap, Ld)  # (B, N, 3)

        # Reciprocal face normals: b_k = (a_{k+1} x a_{k+2}) / det(L).
        # Distance between parallel faces along lattice direction k is h_k = 1 / ||b_k||_2.
        # Any vector with ||r|| < rcut satisfies |r . b_k| < rcut * ||b_k||_2.
        # Since |f_j^wrap - f_i^wrap| < 1, |S_k| <= floor(rcut * ||b_k||_2) + 1 strictly suffices
        # (including numerical boundary safety when f_wrap lies near 0 or 1).
        b_vecs = inv_L.transpose(-1, -2)  # rows are reciprocal lattice vectors b_k
        b_norms = torch.linalg.norm(b_vecs, dim=-1)  # (B, 3)
        max_shifts = torch.floor(rcut * b_norms).to(torch.long) + 1  # (B, 3)

        b_list: list[torch.Tensor] = []
        src_list: list[torch.Tensor] = []
        dst_list: list[torch.Tensor] = []
        shift_list: list[torch.Tensor] = []
        rcut_sq = float(rcut) * float(rcut)

        for bi in range(b_size):
            sx = int(max_shifts[bi, 0].item())
            sy = int(max_shifts[bi, 1].item())
            sz = int(max_shifts[bi, 2].item())
            gx = torch.arange(-sx, sx + 1, device=device, dtype=torch.long)
            gy = torch.arange(-sy, sy + 1, device=device, dtype=torch.long)
            gz = torch.arange(-sz, sz + 1, device=device, dtype=torch.long)
            shifts = torch.stack(torch.meshgrid(gx, gy, gz, indexing="ij"), dim=-1).reshape(-1, 3)  # (M, 3)
            shift_cart = torch.matmul(shifts.to(torch.float64), Ld[bi])  # (M, 3)

            # Pairwise wrapped displacement: (N, N, 3) where base[i, j] = R_wrap[j] - R_wrap[i]
            base = R_wrap[bi].unsqueeze(0) - R_wrap[bi].unsqueeze(1)
            # Filter shifts conservatively by max pairwise span before full expansion if large
            disp_norm = torch.linalg.norm(shift_cart, dim=-1)
            pair_max = torch.linalg.norm(base, dim=-1).max()
            s_keep = disp_norm <= (float(rcut) + float(pair_max.item()) + 1e-9)
            shifts_k = shifts[s_keep]
            shift_cart_k = shift_cart[s_keep]

            if shifts_k.numel() == 0:
                continue

            # Expand over kept shifts: (M_k, N, N, 3) -> mask 0 < r^2 < rcut^2
            # Chunk over shifts to keep temporary memory bounded for large supercells.
            n_shifts = int(shifts_k.shape[0])
            chunk = max(1, 256 // max(1, n_atoms // 8))
            is_zero_shift = (shifts_k == 0).all(dim=-1)
            eye_nn = torch.eye(n_atoms, dtype=torch.bool, device=device)

            for start in range(0, n_shifts, chunk):
                end = min(n_shifts, start + chunk)
                sc = shift_cart_k[start:end]  # (C, 3)
                sh = shifts_k[start:end]  # (C, 3)
                zmask = is_zero_shift[start:end].view(-1, 1, 1) & eye_nn.unsqueeze(0)
                rij_c = base.unsqueeze(0) + sc.view(-1, 1, 1, 3)
                rsq_c = (rij_c * rij_c).sum(dim=-1)
                active = (rsq_c < rcut_sq) & (~zmask)
                if active.any():
                    ms, ii, jj = active.nonzero(as_tuple=True)
                    nw_i = n_wrap[bi, ii]
                    nw_j = n_wrap[bi, jj]
                    # Exact shift relative to unwrapped R: R_j + (S + n_i - n_j) L - R_i == R_j^w + S L - R_i^w
                    shift_tot = sh[ms] + nw_i - nw_j
                    b_list.append(torch.full_like(ii, bi))
                    src_list.append(ii)
                    dst_list.append(jj)
                    shift_list.append(shift_tot)

    if not b_list:
        empty_l = torch.empty(0, dtype=torch.long, device=device)
        empty_r = torch.empty((0, 3), dtype=dtype, device=device)
        return empty_l, empty_l, empty_l, empty_r

    b_idx = torch.cat(b_list, dim=0)
    src = torch.cat(src_list, dim=0)
    dst = torch.cat(dst_list, dim=0)
    shifts_all = torch.cat(shift_list, dim=0).to(dtype=dtype)

    # Full autograd flows through R and cell here (detached integer shift_all only).
    shift_vec = torch.matmul(shifts_all.unsqueeze(1), cell[b_idx]).squeeze(1)
    rij = R[b_idx, dst] + shift_vec - R[b_idx, src]
    return b_idx, src, dst, rij


def energy_force_stress(
    energy_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    R: torch.Tensor,
    cell: torch.Tensor,
    *,
    create_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute scalar energy, conservative forces ``F = -dE/dR``, and symmetric Cauchy stress.

    Uses infinitesimal symmetric strain ``eps_sym = 0.5 * (eps + eps^T)``:
        ``R(eps) = R (I + eps_sym)``, ``cell(eps) = cell (I + eps_sym)``,
        ``stress = (1 / |det(cell)|) * dE / deps |_{eps=0}``.

    Note on sign convention: ``stress`` is the derivative of total energy density
    with respect to engineering strain (positive stress means energy increases under
    expansion; equivalently ``P = -(1/3) tr(stress)`` for hydrostatic pressure).
    """
    b_size = R.shape[0]
    eye = torch.eye(3, dtype=R.dtype, device=R.device).unsqueeze(0).expand(b_size, 3, 3)

    Rr = R.detach().requires_grad_(True)
    eps = torch.zeros((b_size, 3, 3), dtype=R.dtype, device=R.device, requires_grad=True)
    eps_sym = 0.5 * (eps + eps.transpose(-1, -2))
    deform = eye + eps_sym

    R_def = torch.matmul(Rr, deform)
    cell_def = torch.matmul(cell.detach(), deform)
    E = energy_fn(R_def, cell_def)

    g_R, g_eps = torch.autograd.grad(
        E.sum(),
        (Rr, eps),
        create_graph=create_graph,
        retain_graph=create_graph,
        allow_unused=True,
    )
    F = torch.zeros_like(Rr) if g_R is None else -g_R
    vol = torch.det(cell.detach()).abs().clamp(min=1e-18)
    stress = torch.zeros_like(eps) if g_eps is None else g_eps / vol.view(b_size, 1, 1)
    return E, F, stress


# ---------------------------------------------------------------------------
# Lie-group SO(3) utilities & rigid-body torques
# ---------------------------------------------------------------------------

def so3_hat(omega: torch.Tensor) -> torch.Tensor:
    """Skew-symmetric matrix map ``hat: R^3 -> so(3)`` such that ``hat(w) v = w x v``."""
    wx, wy, wz = omega.unbind(dim=-1)
    z = torch.zeros_like(wx)
    r0 = torch.stack((z, -wz, wy), dim=-1)
    r1 = torch.stack((wz, z, -wx), dim=-1)
    r2 = torch.stack((-wy, wx, z), dim=-1)
    return torch.stack((r0, r1, r2), dim=-2)


def so3_vee(W: torch.Tensor) -> torch.Tensor:
    """Inverse map ``vee: so(3) -> R^3`` (projects input via skew part ``0.5 * (W - W^T)``)."""
    sk = 0.5 * (W - W.transpose(-1, -2))
    return torch.stack((sk[..., 2, 1], sk[..., 0, 2], sk[..., 1, 0]), dim=-1)


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """Numerically stable Rodrigues exponential map ``exp: R^3 -> SO(3)``.

    Uses a 4th-order Taylor expansion when ``||omega||_2 < 1e-4`` to prevent
    ``0/0`` cancellation and preserve full ``float64`` precision and autograd smoothness.
    """
    theta_sq = (omega * omega).sum(dim=-1, keepdim=True)
    # Safe sqrt for smooth zero-angle gradient
    theta = torch.sqrt(theta_sq + 1e-32)
    small = theta_sq < 1e-8

    # Taylor coefficients for sin(t)/t and (1 - cos(t))/t^2
    a_taylor = 1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0
    b_taylor = 0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0

    a_exact = torch.sin(theta) / theta
    b_exact = (1.0 - torch.cos(theta)) / theta_sq.clamp(min=1e-32)

    a = torch.where(small, a_taylor, a_exact).unsqueeze(-1)
    b = torch.where(small, b_taylor, b_exact).unsqueeze(-1)

    K = so3_hat(omega)
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device).expand_as(K)
    return eye + a * K + b * torch.matmul(K, K)


def energy_force_torque(
    energy_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    p: torch.Tensor,
    R_body: torch.Tensor,
    *,
    create_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute potential energy ``U``, forces ``F = -dU/dp``, and left-trivialized body torques.

    For a rigid body with orientation ``R_i in SO(3)``, left-trivialized body-frame
    torque satisfies ``d/deps U(p, R_i exp(eps hat(e_a)))|_{eps=0} = -tau_{i,a}``:
        ``tau_i = -vee(M_i - M_i^T)``,  ``M_i = R_i^T (dU/dR_i)``.

    Equivalently, since ``tr(M^T hat(e_a)) = M_{jk} - M_{kj} = 2 * skew(M)_{jk}``,
    the factor of 2 is exact (not a convention choice). The corresponding spatial torque
    is ``R_i tau_i``, so for an ``SE(3)``-invariant potential
    ``sum_i (p_i x F_i + R_i tau_i) = 0`` identically.
    """
    pr = p.detach().requires_grad_(True)
    Rr = R_body.detach().requires_grad_(True)
    U = energy_fn(pr, Rr)

    g_p, g_R = torch.autograd.grad(
        U.sum(),
        (pr, Rr),
        create_graph=create_graph,
        retain_graph=create_graph,
        allow_unused=True,
    )
    F = torch.zeros_like(pr) if g_p is None else -g_p
    if g_R is None:
        tau = torch.zeros_like(pr)
    else:
        M = torch.matmul(Rr.transpose(-1, -2), g_R)
        tau = -so3_vee(M - M.transpose(-1, -2))
    return U, F, tau


# ---------------------------------------------------------------------------
# Reusable Cartesian Brauer interaction & readout modules
# ---------------------------------------------------------------------------

class BrauerCartesianInteraction(nn.Module):
    """Domain-agnostic ``O(3)`` / ``SO(3)`` Cartesian tensor-power interaction block.

    Evolves per-node features directly in the defining Cartesian representation:
      - Scalars ``s_i in R^{C_s}``
      - Rank-1 polar vectors ``v_i in R^{C_v x 3}`` (``v -> g v``)
      - Optional rank-1 axial vectors ``w_i in R^{C_w x 3}`` (``w -> det(g) g w``)
      - Rank-2 tensors ``X_i in R^{C_m x 3 x 3}`` (``X -> g X g^T``)

    Edge messages use only relative distance ``r_ij``, unit direction ``u_ij``, and
    smooth envelope ``env_ij`` — making the exact same algebraic block reusable for
    molecules, periodic crystals (with cell shifts), and multi-rigid-body scenes.
    """

    def __init__(
        self,
        *,
        num_species: int = 119,
        c_s: int = 16,
        c_v: int = 6,
        c_m: int = 4,
        c_w: int = 0,
        n_rbf: int = 12,
        rcut: float = 5.0,
        max_trace_order: int = 3,
        n_hops: int = 1,
        hidden: int = 32,
        norm_scale: float = 4.0,
    ) -> None:
        super().__init__()
        self.num_species = int(num_species)
        self.c_s = int(c_s)
        self.c_v = int(c_v)
        self.c_m = int(c_m)
        self.c_w = int(c_w)
        self.n_rbf = int(n_rbf)
        self.rcut = float(rcut)
        self.max_trace_order = int(max_trace_order)
        self.n_hops = int(n_hops)
        self.hidden = int(hidden)
        self.norm_scale = float(norm_scale)

        self.register_buffer("rbf_centers", torch.linspace(0.5, max(1.0, rcut - 0.5), n_rbf))
        self.rbf_gamma = float(2.0 * (n_rbf / max(1.0, rcut)) ** 2 / max(1.0, 2.88))

        self.z_emb = nn.Embedding(self.num_species, self.c_s)
        self.edge_w1 = nn.Sequential(
            nn.Linear(2 * self.c_s + self.n_rbf, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.c_v + self.c_m),
        )
        self.hop_w = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * self.c_s + self.n_rbf, self.hidden),
                    nn.SiLU(),
                    nn.Linear(self.hidden, self.c_v + self.c_m),
                )
                for _ in range(max(0, self.n_hops - 1))
            ]
        )
        self.alg_layers = nn.ModuleList(
            [
                OrthogonalAlgebraicLayer(
                    n=3,
                    in_channels=self.c_m,
                    out_channels=self.c_m,
                    max_trace_order=self.max_trace_order,
                    residual=True,
                )
                for _ in range(self.n_hops)
            ]
        )
        self.v_mix = nn.ModuleList([nn.Linear(self.c_v, self.c_m, bias=False) for _ in range(self.n_hops)])
        self.v_self = nn.ModuleList([nn.Linear(self.c_v, self.c_v, bias=False) for _ in range(self.n_hops)])
        self.xv_mix = nn.ModuleList([nn.Linear(self.c_m, self.c_v, bias=False) for _ in range(self.n_hops)])

        if self.c_w > 0:
            self.w_self = nn.ModuleList([nn.Linear(self.c_w, self.c_w, bias=False) for _ in range(self.n_hops)])
            self.w_mix = nn.ModuleList([nn.Linear(self.c_w, self.c_m, bias=False) for _ in range(self.n_hops)])
            self.xw_mix = nn.ModuleList([nn.Linear(self.c_m, self.c_w, bias=False) for _ in range(self.n_hops)])
        else:
            self.w_self = nn.ModuleList()
            self.w_mix = nn.ModuleList()
            self.xw_mix = nn.ModuleList()

        self.node_inv_dim = (
            self.c_s
            + self.c_m * self.max_trace_order
            + self.c_v
            + self.c_m
            + (self.c_w + self.c_m if self.c_w > 0 else 0)
        )
        self.node_update = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.node_inv_dim, self.hidden),
                    nn.SiLU(),
                    nn.Linear(self.hidden, self.c_s),
                )
                for _ in range(self.n_hops)
            ]
        )

    def rbf(self, r_len: torch.Tensor, env: torch.Tensor) -> torch.Tensor:
        centers = self.rbf_centers.to(dtype=r_len.dtype, device=r_len.device)
        return torch.exp(-((r_len - centers) ** 2) * self.rbf_gamma) * env

    def _node_invariants(
        self,
        s: torch.Tensor,
        v: torch.Tensor,
        x: torch.Tensor,
        xv: torch.Tensor,
        w: torch.Tensor | None,
        xw: torch.Tensor | None,
        alg: OrthogonalAlgebraicLayer,
    ) -> torch.Tensor:
        tr = alg._trace_invariants(x)  # (B, N, c_m * max_trace_order)
        v_sq = torch.asinh((v * v).sum(dim=-1))
        xv_sq = torch.asinh((xv * xv).sum(dim=-1))
        parts = [s, tr, v_sq, xv_sq]
        if self.c_w > 0 and w is not None and xw is not None:
            parts.append(torch.asinh((w * w).sum(dim=-1)))
            parts.append(torch.asinh((xw * xw).sum(dim=-1)))
        return torch.cat(parts, dim=-1)

    def forward(
        self,
        z_types: torch.Tensor,
        b_idx: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        r_len: torch.Tensor,
        u: torch.Tensor,
        env: torch.Tensor,
        *,
        batch_size: int,
        n_nodes: int,
        init_v: torch.Tensor | None = None,
        init_x: torch.Tensor | None = None,
        init_axial: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run sparse edge-message Brauer interaction.

        Returns:
            ``(s, v, x, xv, w, final_n_inv, rbf_e, u6_e)``
        """
        dtype = u.dtype
        device = u.device
        s = self.z_emb(z_types)
        if s.ndim == 2:
            s = s.unsqueeze(0).expand(batch_size, -1, -1)

        n_active = int(b_idx.numel())
        u6 = u6_from_u(u)
        rbf_e = self.rbf(r_len, env)
        dst_flat = b_idx * n_nodes + src  # aggregate messages into source atom/body i

        v = init_v if init_v is not None else torch.zeros((batch_size, n_nodes, self.c_v, 3), dtype=dtype, device=device)
        x = init_x if init_x is not None else torch.zeros((batch_size, n_nodes, self.c_m, 3, 3), dtype=dtype, device=device)
        w = init_axial if self.c_w > 0 else None
        if self.c_w > 0 and w is None:
            w = torch.zeros((batch_size, n_nodes, self.c_w, 3), dtype=dtype, device=device)

        if n_active > 0:
            e_in = torch.cat((s[b_idx, src, :], s[b_idx, dst, :], rbf_e), dim=-1)
            ew = self.edge_w1(e_in) * env
            wv = ew[:, : self.c_v]
            wm = ew[:, self.c_v :]
            v_flat = torch.zeros((batch_size * n_nodes, self.c_v, 3), dtype=dtype, device=device)
            x6_flat = torch.zeros((batch_size * n_nodes, self.c_m, 6), dtype=dtype, device=device)
            v_flat.index_add_(0, dst_flat, wv.unsqueeze(-1) * u.unsqueeze(-2))
            x6_flat.index_add_(0, dst_flat, wm.unsqueeze(-1) * u6.unsqueeze(-2))
            v = v + v_flat.view(batch_size, n_nodes, self.c_v, 3) / self.norm_scale
            x = x + mat3x3_from_sym6(x6_flat.view(batch_size, n_nodes, self.c_m, 6) / self.norm_scale)

        xv: torch.Tensor | None = None
        last_n_inv: torch.Tensor | None = None
        for hop in range(self.n_hops):
            if hop > 0 and n_active > 0:
                e_in_h = torch.cat((s[b_idx, src, :], s[b_idx, dst, :], rbf_e), dim=-1)
                ew_h = self.hop_w[hop - 1](e_in_h) * env
                wv_h = ew_h[:, : self.c_v]
                wm_h = ew_h[:, self.c_v :]
                v_add = torch.zeros((batch_size * n_nodes, self.c_v, 3), dtype=dtype, device=device)
                x6_add = torch.zeros((batch_size * n_nodes, self.c_m, 6), dtype=dtype, device=device)
                v_add.index_add_(0, dst_flat, wv_h.unsqueeze(-1) * u.unsqueeze(-2))
                x6_add.index_add_(0, dst_flat, wm_h.unsqueeze(-1) * u6.unsqueeze(-2))
                v = v + v_add.view(batch_size, n_nodes, self.c_v, 3) / self.norm_scale
                x = x + mat3x3_from_sym6(x6_add.view(batch_size, n_nodes, self.c_m, 6) / self.norm_scale)

            x = self.alg_layers[hop](x)
            vm = torch.matmul(self.v_mix[hop].weight, v)
            xv = torch.matmul(x, vm.unsqueeze(-1)).squeeze(-1)
            xv_proj = torch.matmul(self.xv_mix[hop].weight, xv)
            v = torch.matmul(self.v_self[hop].weight, v) + xv_proj

            xw: torch.Tensor | None = None
            if self.c_w > 0 and w is not None:
                wm_ax = torch.matmul(self.w_mix[hop].weight, w)
                xw = torch.matmul(x, wm_ax.unsqueeze(-1)).squeeze(-1)
                xw_proj = torch.matmul(self.xw_mix[hop].weight, xw)
                w = torch.matmul(self.w_self[hop].weight, w) + xw_proj

            n_inv = self._node_invariants(s, v, x, xv, w, xw, self.alg_layers[hop])
            s = s + self.node_update[hop](n_inv)
            last_n_inv = n_inv

        assert xv is not None and last_n_inv is not None
        final_n_inv = torch.cat((s, last_n_inv[..., s.shape[-1] :]), dim=-1)
        return s, v, x, xv, w, final_n_inv, rbf_e, u6


class BrauerInvariantReadout(nn.Module):
    """Domain-agnostic scalar energy readout over Cartesian Brauer node & pair invariants.

    Supports ``O(3)`` invariants (``chiral=False``) and proper ``SO(3)`` pseudoscalar
    invariants (``chiral=True``), plus optional axial-vector channels (``c_w > 0``).
    In ``undirected_edge`` mode, all pairwise invariants are strictly symmetric under
    exchanging ``(i, j)`` with ``u_{ji} = -u_{ij}``.
    """

    def __init__(
        self,
        *,
        node_inv_dim: int,
        c_s: int,
        c_v: int,
        c_m: int,
        c_w: int = 0,
        n_rbf: int = 12,
        readout: str = "undirected_edge",
        chiral: bool = False,
        edge_asinh: bool = True,
        hidden: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if readout not in ("node", "edge", "undirected_edge"):
            raise ValueError(f"readout must be 'node', 'edge', or 'undirected_edge', got {readout!r}.")
        self.c_s = int(c_s)
        self.c_v = int(c_v)
        self.c_m = int(c_m)
        self.c_w = int(c_w)
        self.readout = readout
        self.chiral = bool(chiral)
        self.edge_asinh = bool(edge_asinh)

        drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.node_out = nn.Sequential(
            nn.Linear(node_inv_dim, hidden),
            nn.SiLU(),
            drop,
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

        if self.readout in ("edge", "undirected_edge"):
            # Polar/matrix pair invariants: vv, vu_sum/pair, uxu_sum/pair, xx, xvu_sum/pair
            edge_inv_dim = n_rbf + 2 * self.c_s + 3 * self.c_v + 4 * self.c_m
            if self.chiral and self.c_v >= 2:
                edge_inv_dim += 1  # (v_0 x v_1) . u
            if self.c_w > 0:
                edge_inv_dim += self.c_w  # w_i . w_j (true O(3) scalar)
                if self.chiral:
                    edge_inv_dim += self.c_w  # (w_i - w_j) . u (pseudoscalar, SO(3) invariant)
            self.edge_out: nn.Sequential | None = nn.Sequential(
                nn.Linear(edge_inv_dim, hidden),
                nn.SiLU(),
                drop,
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 1),
            )
        else:
            self.edge_out = None

    def forward(
        self,
        s: torch.Tensor,
        v: torch.Tensor,
        x: torch.Tensor,
        xv: torch.Tensor,
        w: torch.Tensor | None,
        final_n_inv: torch.Tensor,
        b_idx: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        u: torch.Tensor,
        u6: torch.Tensor,
        env: torch.Tensor,
        rbf_e: torch.Tensor,
    ) -> torch.Tensor:
        e_node = self.node_out(final_n_inv).sum(dim=(-2, -1))
        if self.edge_out is None or int(b_idx.numel()) == 0:
            return e_node

        b_size = s.shape[0]
        x_sym6 = sym6_from_3x3(x)

        if self.readout == "undirected_edge":
            # For periodic crystals, a self-image (src == dst) may appear with opposite
            # shifts +S and -S; we halve its weight so total energy counts each unordered
            # bond symmetrically while keeping exact pair symmetry for src != dst.
            um = src <= dst
            if not bool(um.any()):
                return e_node
            ub, ui, uj = b_idx[um], src[um], dst[um]
            pair_w = torch.where((ui == uj).unsqueeze(-1), env[um] * 0.5, env[um])
            u_u = u[um]
            u6_u = u6[um]
            rbf_u = rbf_e[um]
            ue_u = u_u.unsqueeze(-2)
            u6e = u6_u.unsqueeze(-2)

            vi, vj = v[ub, ui], v[ub, uj]
            xi, xj = x[ub, ui], x[ub, uj]
            xsi, xsj = x_sym6[ub, ui], x_sym6[ub, uj]
            xvi, xvj = xv[ub, ui], xv[ub, uj]

            vv = (vi * vj).sum(dim=-1)
            vu_ij = (vi * ue_u).sum(dim=-1)
            vu_ji = -(vj * ue_u).sum(dim=-1)
            uxu_ij = (xsi * u6e).sum(dim=-1)
            uxu_ji = (xsj * u6e).sum(dim=-1)
            xx = (xi * xj.transpose(-1, -2)).sum(dim=(-2, -1))
            xvu_sum = ((xvi - xvj) * ue_u).sum(dim=-1)

            lin_parts: list[torch.Tensor] = [vv, vu_ij + vu_ji, uxu_ij + uxu_ji, xx, xvu_sum]
            if self.chiral and self.c_v >= 2:
                ci = torch.linalg.cross(vi[:, 0, :], vi[:, 1, :], dim=-1)
                cj = torch.linalg.cross(vj[:, 0, :], vj[:, 1, :], dim=-1)
                lin_parts.append(((ci - cj) * u_u).sum(dim=-1, keepdim=True))
            if self.c_w > 0 and w is not None:
                wi, wj = w[ub, ui], w[ub, uj]
                lin_parts.append((wi * wj).sum(dim=-1))  # true scalar
                if self.chiral:
                    lin_parts.append(((wi - wj) * ue_u).sum(dim=-1))  # SO(3) pseudoscalar

            n_lin = sum(t.shape[-1] for t in lin_parts)
            cat_all = torch.cat((*lin_parts, vu_ij, vu_ji, uxu_ij, uxu_ji), dim=-1)
            a_all = torch.asinh(cat_all) if self.edge_asinh else cat_all
            cv, cm = self.c_v, self.c_m
            a_lin = a_all[:, :n_lin]
            a_vu_ij = a_all[:, n_lin : n_lin + cv]
            a_vu_ji = a_all[:, n_lin + cv : n_lin + 2 * cv]
            a_uxu_ij = a_all[:, n_lin + 2 * cv : n_lin + 2 * cv + cm]
            a_uxu_ji = a_all[:, n_lin + 2 * cv + cm :]

            si, sj = s[ub, ui], s[ub, uj]
            e_feat = torch.cat(
                (rbf_u, si + sj, si * sj, a_lin, a_vu_ij * a_vu_ji, a_uxu_ij * a_uxu_ji),
                dim=-1,
            )
            e_val = (self.edge_out(e_feat) * pair_w).squeeze(-1)
            e_edge = torch.zeros(b_size, dtype=e_node.dtype, device=e_node.device)
            e_edge.index_add_(0, ub, e_val)
            return e_node + e_edge

        vi, vj = v[b_idx, src], v[b_idx, dst]
        xi, xj = x[b_idx, src], x[b_idx, dst]
        xsi, xsj = x_sym6[b_idx, src], x_sym6[b_idx, dst]
        xvi = xv[b_idx, src]
        ue = u.unsqueeze(-2)
        u6e = u6.unsqueeze(-2)
        inv_parts: list[torch.Tensor] = [
            (vi * vj).sum(dim=-1),
            (vi * ue).sum(dim=-1),
            (vj * ue).sum(dim=-1),
            (xsi * u6e).sum(dim=-1),
            (xsj * u6e).sum(dim=-1),
            (xi * xj.transpose(-1, -2)).sum(dim=(-2, -1)),
            (xvi * ue).sum(dim=-1),
        ]
        if self.chiral and self.c_v >= 2:
            triple = (torch.linalg.cross(vi[:, 0, :], vi[:, 1, :], dim=-1) * u).sum(dim=-1, keepdim=True)
            inv_parts.append(triple)
        if self.c_w > 0 and w is not None:
            wi, wj = w[b_idx, src], w[b_idx, dst]
            inv_parts.append((wi * wj).sum(dim=-1))
            if self.chiral:
                inv_parts.append((wi * ue).sum(dim=-1))

        raw_inv = torch.cat(inv_parts, dim=-1)
        inv_feat = torch.asinh(raw_inv) if self.edge_asinh else raw_inv
        e_feat = torch.cat((rbf_e, s[b_idx, src], s[b_idx, dst], inv_feat), dim=-1)
        e_val = (self.edge_out(e_feat) * env).squeeze(-1)
        e_edge = torch.zeros(b_size, dtype=e_node.dtype, device=e_node.device)
        e_edge.index_add_(0, b_idx, e_val)
        return e_node + e_edge


class BrauerPeriodicCrystalPotential(nn.Module):
    """Exact ``O(3)`` (or chiral ``SO(3)``) periodic crystal potential with Cauchy stress.

    Composes the shared ``BrauerCartesianInteraction`` and ``BrauerInvariantReadout``
    over ``periodic_radius_graph`` (arbitrary triclinic cells, unimodular ``GL_3(Z)``
    invariance, arbitrary periodic wrapping) and differentiates via
    ``energy_force_stress`` to yield conservative forces ``F = -dE/dR`` and symmetric
    Cauchy/virial stress ``sigma = (1 / |det(cell)|) dE/deps |_{eps=0}``.
    """

    def __init__(
        self,
        z_types: torch.Tensor,
        *,
        num_species: int = 119,
        c_s: int = 16,
        c_v: int = 6,
        c_m: int = 4,
        n_rbf: int = 12,
        rcut: float = 4.2,
        cutoff_type: str = "polynomial",
        max_trace_order: int = 3,
        n_hops: int = 1,
        readout: str = "undirected_edge",
        chiral: bool = False,
        hidden: int = 32,
        dropout: float = 0.0,
        edge_asinh: bool = True,
    ) -> None:
        super().__init__()
        self.register_buffer("z_types", z_types.long(), persistent=False)
        self.rcut = float(rcut)
        self.cutoff_type = cutoff_type
        self.chiral = bool(chiral)
        self.readout_mode = readout
        self.interaction = BrauerCartesianInteraction(
            num_species=num_species,
            c_s=c_s,
            c_v=c_v,
            c_m=c_m,
            c_w=0,
            n_rbf=n_rbf,
            rcut=rcut,
            max_trace_order=max_trace_order,
            n_hops=n_hops,
            hidden=hidden,
        )
        self.readout = BrauerInvariantReadout(
            node_inv_dim=self.interaction.node_inv_dim,
            c_s=c_s,
            c_v=c_v,
            c_m=c_m,
            c_w=0,
            n_rbf=n_rbf,
            readout=readout,
            chiral=chiral,
            edge_asinh=edge_asinh,
            hidden=hidden,
            dropout=dropout,
        )

    def energy(self, R: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
        b_size, n_atoms, _ = R.shape
        b_idx, src, dst, rij = periodic_radius_graph(R, cell, self.rcut)
        if int(b_idx.numel()) == 0:
            r_empty = torch.empty((0, 1), dtype=R.dtype, device=R.device)
            u_empty = torch.empty((0, 3), dtype=R.dtype, device=R.device)
            env_empty = torch.empty((0, 1), dtype=R.dtype, device=R.device)
            s, v, x, xv, w, n_inv, rbf_e, u6_e = self.interaction(
                self.z_types, b_idx, src, dst, r_empty, u_empty, env_empty,
                batch_size=b_size, n_nodes=n_atoms,
            )
            e = self.readout(s, v, x, xv, w, n_inv, b_idx, src, dst, u_empty, u6_e, env_empty, rbf_e)
            return e + (R * 0.0).sum() + (cell * 0.0).sum()

        r_len = torch.sqrt((rij * rij).sum(dim=-1, keepdim=True) + 1e-18)
        u = rij / r_len
        env = apply_cutoff(r_len, self.rcut, self.cutoff_type)
        s, v, x, xv, w, n_inv, rbf_e, u6_e = self.interaction(
            self.z_types, b_idx, src, dst, r_len, u, env,
            batch_size=b_size, n_nodes=n_atoms,
        )
        return self.readout(s, v, x, xv, w, n_inv, b_idx, src, dst, u, u6_e, env, rbf_e)

    def forward(
        self,
        R: torch.Tensor,
        cell: torch.Tensor,
        *,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return energy_force_stress(self.energy, R, cell, create_graph=create_graph)


class BrauerRigidBodyPotential(nn.Module):
    """Exact ``SE(3)`` (chiral ``SO(3)``) multi-rigid-body potential on ``(R^3 x SO(3))^N``.

    Composes the shared ``BrauerCartesianInteraction`` and ``BrauerInvariantReadout``
    by feeding native geometric tensor objects directly (zero ad-hoc rotation encodings):
      - Body-frame axes (columns of ``R_i in SO(3)``) as rank-1 polar vectors ``v_i``.
      - World-frame full SPD inertia tensors ``I_i^w = R_i I_i^b R_i^T`` as rank-2 tensors ``X_i``.
      - Optional uniform gravity vector ``g`` as a rank-1 polar channel.

    Note on surviving spatial subgroup under fixed uniform gravity ``g``:
      The learned potential depends only on relative body displacements ``p_j - p_i``,
      orientations ``R_i``, inertia tensors ``I_i^w``, and ``g``. Therefore ``(F, tau)``
      are equivariant under ``SO(2)_{g_hat} |x R^3`` (all 3D translations plus rotations
      about ``g_hat``) — NOT merely ``SO(2)`` — and under joint ``SE(3)`` when
      ``(p, R_body, g)`` transform simultaneously.
    """

    def __init__(
        self,
        body_types: torch.Tensor | None = None,
        *,
        num_species: int = 8,
        c_s: int = 12,
        c_v: int = 4,
        c_m: int = 3,
        n_rbf: int = 10,
        rcut: float = 8.0,
        cutoff_type: str = "polynomial",
        max_trace_order: int = 3,
        n_hops: int = 1,
        readout: str = "undirected_edge",
        chiral: bool = True,
        hidden: int = 32,
        dropout: float = 0.0,
        edge_asinh: bool = True,
        with_gravity: bool = False,
    ) -> None:
        super().__init__()
        if c_v < 3 + (1 if with_gravity else 0):
            raise ValueError(f"c_v must be >= {3 + (1 if with_gravity else 0)} to hold 3 body axes (+ optional gravity).")
        if c_m < 1:
            raise ValueError("c_m must be >= 1 to hold world-frame inertia tensor I_i^w.")
        self.rcut = float(rcut)
        self.cutoff_type = cutoff_type
        self.chiral = bool(chiral)
        self.with_gravity = bool(with_gravity)
        self.c_v = int(c_v)
        self.c_m = int(c_m)
        if body_types is None:
            body_types = torch.zeros(1, dtype=torch.long)
        self.register_buffer("body_types", body_types.long(), persistent=False)

        self.interaction = BrauerCartesianInteraction(
            num_species=num_species,
            c_s=c_s,
            c_v=c_v,
            c_m=c_m,
            c_w=0,
            n_rbf=n_rbf,
            rcut=rcut,
            max_trace_order=max_trace_order,
            n_hops=n_hops,
            hidden=hidden,
        )
        self.readout = BrauerInvariantReadout(
            node_inv_dim=self.interaction.node_inv_dim,
            c_s=c_s,
            c_v=c_v,
            c_m=c_m,
            c_w=0,
            n_rbf=n_rbf,
            readout=readout,
            chiral=chiral,
            edge_asinh=edge_asinh,
            hidden=hidden,
            dropout=dropout,
        )

    def energy(
        self,
        p: torch.Tensor,
        R_body: torch.Tensor,
        I_body: torch.Tensor,
        *,
        gravity: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b_size, n_bodies, _ = p.shape
        dtype, device = p.dtype, p.device
        bt = self.body_types
        if bt.shape[0] != n_bodies:
            bt = torch.zeros(n_bodies, dtype=torch.long, device=device)

        # Native body-frame axes (columns of R_body) as rank-1 polar features
        init_v = torch.zeros((b_size, n_bodies, self.c_v, 3), dtype=dtype, device=device)
        init_v[:, :, :3, :] = R_body.transpose(-1, -2)
        if self.with_gravity:
            if gravity is None:
                raise ValueError("gravity tensor must be provided when with_gravity=True.")
            init_v[:, :, 3, :] = gravity.unsqueeze(1).expand(b_size, n_bodies, 3)

        # World-frame full SPD inertia tensor I^w = R I^b R^T as native rank-2 tensor
        I_world = torch.matmul(torch.matmul(R_body, I_body), R_body.transpose(-1, -2))
        init_x = torch.zeros((b_size, n_bodies, self.c_m, 3, 3), dtype=dtype, device=device)
        init_x[:, :, 0, :, :] = I_world

        # All-pairs directed graph (excluding self) within cutoff rcut
        diff = p.unsqueeze(1) - p.unsqueeze(2)  # (B, N, N, 3): diff[:, i, j] = p_j - p_i
        with torch.no_grad():
            eye = torch.eye(n_bodies, dtype=torch.bool, device=device).unsqueeze(0)
            dist = torch.linalg.norm(diff.detach(), dim=-1)
            active = (dist < self.rcut) & (~eye)
            b_idx, src, dst = active.nonzero(as_tuple=True)

        if int(b_idx.numel()) == 0:
            r_empty = torch.empty((0, 1), dtype=dtype, device=device)
            u_empty = torch.empty((0, 3), dtype=dtype, device=device)
            env_empty = torch.empty((0, 1), dtype=dtype, device=device)
            s, v, x, xv, w, n_inv, rbf_e, u6_e = self.interaction(
                bt, b_idx, src, dst, r_empty, u_empty, env_empty,
                batch_size=b_size, n_nodes=n_bodies, init_v=init_v, init_x=init_x,
            )
            e = self.readout(s, v, x, xv, w, n_inv, b_idx, src, dst, u_empty, u6_e, env_empty, rbf_e)
            return e + (p * 0.0).sum() + (R_body * 0.0).sum()

        rij = p[b_idx, dst] - p[b_idx, src]
        r_len = torch.sqrt((rij * rij).sum(dim=-1, keepdim=True) + 1e-18)
        u = rij / r_len
        env = apply_cutoff(r_len, self.rcut, self.cutoff_type)
        s, v, x, xv, w, n_inv, rbf_e, u6_e = self.interaction(
            bt, b_idx, src, dst, r_len, u, env,
            batch_size=b_size, n_nodes=n_bodies, init_v=init_v, init_x=init_x,
        )
        return self.readout(s, v, x, xv, w, n_inv, b_idx, src, dst, u, u6_e, env, rbf_e)

    def forward(
        self,
        p: torch.Tensor,
        R_body: torch.Tensor,
        I_body: torch.Tensor,
        *,
        gravity: torch.Tensor | None = None,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        def _fn(pi: torch.Tensor, Ri: torch.Tensor) -> torch.Tensor:
            return self.energy(pi, Ri, I_body, gravity=gravity)

        return energy_force_torque(_fn, p, R_body, create_graph=create_graph)


class LiePoissonSplittingIntegrator:
    """Symmetric 2nd-order Lie-Poisson splitting integrator on ``(R^3 x R^3 x SO(3) x so(3)*)^N``.

    Supports arbitrary full SPD body inertia tensors ``I_i^b = Q_i diag(I_1, I_2, I_3) Q_i^T``
    via eigendecomposition into each body's principal frame. Each free-rotor elementary step
    updates ``R~ <- R~ exp(theta_k e_k)`` and ``pi~ <- exp(-theta_k e_k) pi~``, preserving:
      - ``R_i in SO(3)`` (``||R_i^T R_i - I||_F ~ 1e-14``, ``det(R_i) = 1``) at every step,
      - Body Casimir invariants ``||pi_i||_2^2`` to machine precision during **free rotation**
        (when ``tau_i = 0``; under nonzero coupling torques bodies exchange angular momentum
        while conserving total spatial angular momentum ``sum_i (p_i x P_i + R_i pi_i)``),
      - Spatial angular momentum during free rotation identically,
      - Time-reversibility and bounded energy drift over multi-thousand-step rollouts.
    """

    def __init__(self, masses: torch.Tensor, I_body: torch.Tensor) -> None:
        # masses: (B, N), I_body: (B, N, 3, 3) full SPD
        self.masses = masses
        self.I_body = I_body
        evals, evecs = torch.linalg.eigh(0.5 * (I_body + I_body.transpose(-1, -2)))
        if torch.any(evals <= 0.0):
            raise ValueError("All inertia tensors must be strictly positive definite (SPD).")
        # Ensure proper rotation Q in SO(3) (det(Q) = +1)
        det = torch.det(evecs)
        sign = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det)).unsqueeze(-1)
        evecs_so = evecs.clone()
        evecs_so[..., :, 0] = evecs_so[..., :, 0] * sign
        self.I_prin = evals          # (B, N, 3)
        self.Q = evecs_so            # (B, N, 3, 3) in SO(3)

    @staticmethod
    def _rot_axis(axis: int, theta: torch.Tensor) -> torch.Tensor:
        """Exact elementary rotation matrix ``exp(theta hat(e_axis))``."""
        c = torch.cos(theta)
        s = torch.sin(theta)
        z = torch.zeros_like(theta)
        o = torch.ones_like(theta)
        if axis == 0:
            r0 = torch.stack((o, z, z), dim=-1)
            r1 = torch.stack((z, c, -s), dim=-1)
            r2 = torch.stack((z, s, c), dim=-1)
        elif axis == 1:
            r0 = torch.stack((c, z, s), dim=-1)
            r1 = torch.stack((z, o, z), dim=-1)
            r2 = torch.stack((-s, z, c), dim=-1)
        else:
            r0 = torch.stack((c, -s, z), dim=-1)
            r1 = torch.stack((s, c, z), dim=-1)
            r2 = torch.stack((z, z, o), dim=-1)
        return torch.stack((r0, r1, r2), dim=-2)

    def _free_rotor_substep(
        self,
        R_prin: torch.Tensor,
        pi_prin: torch.Tensor,
        axis: int,
        h: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        theta = h * pi_prin[..., axis] / self.I_prin[..., axis]
        S = self._rot_axis(axis, theta)
        R_new = torch.matmul(R_prin, S)
        pi_new = torch.matmul(S.transpose(-1, -2), pi_prin.unsqueeze(-1)).squeeze(-1)
        return R_new, pi_new

    def free_rotor_step(
        self,
        R_body: torch.Tensor,
        pi_body: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Symmetric 2nd-order McLachlan/Leimkuhler-Reich free asymmetric top step."""
        R_prin = torch.matmul(R_body, self.Q)
        pi_prin = torch.matmul(self.Q.transpose(-1, -2), pi_body.unsqueeze(-1)).squeeze(-1)
        for axis, h in ((0, 0.5 * dt), (1, 0.5 * dt), (2, dt), (1, 0.5 * dt), (0, 0.5 * dt)):
            R_prin, pi_prin = self._free_rotor_substep(R_prin, pi_prin, axis, h)
        R_out = torch.matmul(R_prin, self.Q.transpose(-1, -2))
        pi_out = torch.matmul(self.Q, pi_prin.unsqueeze(-1)).squeeze(-1)
        return R_out, pi_out

    def kinetic_energy(self, P: torch.Tensor, pi_body: torch.Tensor) -> torch.Tensor:
        t_lin = 0.5 * ((P * P).sum(dim=-1) / self.masses).sum(dim=-1)
        pi_prin = torch.matmul(self.Q.transpose(-1, -2), pi_body.unsqueeze(-1)).squeeze(-1)
        t_rot = 0.5 * ((pi_prin * pi_prin) / self.I_prin).sum(dim=(-2, -1))
        return t_lin + t_rot

    def step(
        self,
        force_torque_fn: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        p: torch.Tensor,
        P: torch.Tensor,
        R_body: torch.Tensor,
        pi_body: torch.Tensor,
        dt: float,
        *,
        F_cur: torch.Tensor | None = None,
        tau_cur: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if F_cur is None or tau_cur is None:
            _U0, F_cur, tau_cur = force_torque_fn(p, R_body)
        P_half = P + 0.5 * dt * F_cur
        pi_half = pi_body + 0.5 * dt * tau_cur

        p_new = p + 0.5 * dt * (P_half / self.masses.unsqueeze(-1))
        R_new, pi_rot = self.free_rotor_step(R_body, pi_half, dt)
        p_new = p_new + 0.5 * dt * (P_half / self.masses.unsqueeze(-1))

        U_new, F_new, tau_new = force_torque_fn(p_new, R_new)
        P_new = P_half + 0.5 * dt * F_new
        pi_new = pi_rot + 0.5 * dt * tau_new
        return p_new, P_new, R_new, pi_new, U_new, F_new, tau_new


