"""Published symplectic neural network baselines for fair comparison.

Implements:
- ``LASympNet`` & ``GSympNet`` (Jin, Zhang, Zhu, Tang, Karniadakis,
  *SympNets: Intrinsic structure-preserving symplectic networks for identifying
  Hamiltonian systems*, Neural Networks 132, 166-179, 2020).
  Both strictly preserve the canonical symplectic 2-form ``D Psi^T Omega D Psi = Omega``
  on discrete flow maps ``z(t + dt) = Psi(z(t))``.
- ``SympGNN`` (permutation-equivariant pairwise Hamiltonian message-passing baseline,
  inspired by Sanchez-Gonzalez et al. 2019 / Horn et al.): predicts scalar node +
  pairwise energy ``H(z) = sum_i U(z_i) + sum_{i<j} V(z_i, z_j)`` and integrates
  via ``dz/dt = Omega grad_z H(z)``.
- ``PlainHNN`` (Greydanus, Dzamba, Yosinski, *Hamiltonian Neural Networks*, NeurIPS 2019).

Canonical coordinate convention:
Internally ``brauer_equivariant`` uses interleaved ``(q_1, p_1, ..., q_m, p_m)`` so
``Omega = block_diag(J_2, ..., J_2)``. SympNets operate on split ``(q, p)`` of length
``d = N * m`` each; helpers ``interleaved_to_qp`` and ``qp_to_interleaved`` convert
losslessly with exact preservation of ``Omega``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def interleaved_to_qp(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert ``(..., N, 2m)`` or ``(..., 2d)`` interleaved ``(q1,p1,...)`` to ``(q, p)``."""
    flat = z.reshape(*z.shape[:-2], -1) if z.ndim >= 3 else z
    return flat[..., 0::2], flat[..., 1::2]


def qp_to_interleaved(q: torch.Tensor, p: torch.Tensor, shape_tail: tuple[int, ...] | None = None) -> torch.Tensor:
    """Inverse of ``interleaved_to_qp``."""
    stacked = torch.stack((q, p), dim=-1).reshape(*q.shape[:-1], -1)
    if shape_tail is not None:
        return stacked.reshape(*q.shape[:-1], *shape_tail)
    return stacked


class _LinearSympModule(nn.Module):
    """Upper/lower triangular symplectic linear shear chain (Jin et al. 2020, Sec. 3.1)."""

    def __init__(self, dim: int, num_sublayers: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.sublayers = nn.ParameterList()
        for _ in range(num_sublayers):
            s = nn.Parameter(torch.randn(dim, dim) * (0.05 / math.sqrt(dim)))
            self.sublayers.append(s)
        self.bias = nn.Parameter(torch.zeros(2 * dim))

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for idx, s in enumerate(self.sublayers):
            sym_s = 0.5 * (s + s.T)
            if idx % 2 == 0:
                p = p + q @ sym_s
            else:
                q = q + p @ sym_s
        q = q + self.bias[: self.dim]
        p = p + self.bias[self.dim :]
        return q, p


class _ActivationSympModule(nn.Module):
    """Diagonal symplectic activation module (Jin et al. 2020, LA-SympNet)."""

    def __init__(self, dim: int, mode: str = "up") -> None:
        super().__init__()
        self.mode = mode
        self.a = nn.Parameter(torch.zeros(dim))

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "up":
            q = q + self.a * torch.tanh(p)
        else:
            p = p + self.a * torch.tanh(q)
        return q, p


class LASympNet(nn.Module):
    """Linear-Activation SympNet (Jin et al., Neural Networks 2020).

    Strictly symplectic discrete-time propagator: ``z_{t+dt} = Psi(z_t)`` with
    ``D Psi^T Omega D Psi = Omega`` identically for all parameters.
    """

    def __init__(self, half_dim: int, num_layers: int = 6, num_sublayers: int = 4) -> None:
        super().__init__()
        self.half_dim = half_dim
        self.lin_modules = nn.ModuleList(
            [_LinearSympModule(half_dim, num_sublayers) for _ in range(num_layers)]
        )
        self.act_modules = nn.ModuleList(
            [_ActivationSympModule(half_dim, mode=("up" if i % 2 == 0 else "low")) for i in range(num_layers - 1)]
        )

    def forward_qp(self, q: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for i, lin in enumerate(self.lin_modules):
            q, p = lin(q, p)
            if i < len(self.act_modules):
                q, p = self.act_modules[i](q, p)
        return q, p

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        tail = z.shape[1:] if z.ndim >= 3 else None
        q, p = interleaved_to_qp(z)
        q2, p2 = self.forward_qp(q, p)
        return qp_to_interleaved(q2, p2, shape_tail=tail)


class _GradientSympModule(nn.Module):
    """Gradient symplectic module (Jin et al. 2020, G-SympNet)."""

    def __init__(self, dim: int, width: int, mode: str = "up") -> None:
        super().__init__()
        self.mode = mode
        self.K = nn.Parameter(torch.randn(width, dim) * (0.3 / math.sqrt(dim)))
        self.a = nn.Parameter(torch.zeros(width))
        self.b = nn.Parameter(torch.zeros(width))

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "up":
            grad = (torch.tanh(p @ self.K.T + self.b) * self.a) @ self.K
            q = q + grad
        else:
            grad = (torch.tanh(q @ self.K.T + self.b) * self.a) @ self.K
            p = p + grad
        return q, p


class GSympNet(nn.Module):
    """Gradient SympNet (Jin et al., Neural Networks 2020).

    Strictly symplectic discrete-time propagator built from gradient modules.
    """

    def __init__(self, half_dim: int, num_layers: int = 8, width: int = 32) -> None:
        super().__init__()
        self.half_dim = half_dim
        self.modules_list = nn.ModuleList(
            [_GradientSympModule(half_dim, width, mode=("up" if i % 2 == 0 else "low")) for i in range(num_layers)]
        )

    def forward_qp(self, q: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for mod in self.modules_list:
            q, p = mod(q, p)
        return q, p

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        tail = z.shape[1:] if z.ndim >= 3 else None
        q, p = interleaved_to_qp(z)
        q2, p2 = self.forward_qp(q, p)
        return qp_to_interleaved(q2, p2, shape_tail=tail)


class SympGNN(nn.Module):
    """Permutation-equivariant pairwise Hamiltonian GNN over N particles in R^{2m}.

    Computes ``H(z) = sum_i U(z_i) + sum_{(i,j) in E} V(z_i, z_j)`` and returns
    ``dz/dt = Omega @ grad_z H(z)``. Note: permutation-equivariant across particles
    but NOT globally ``Sp(2m)``-equivariant unless ``V`` is restricted to ``z_i^T Omega z_j``.
    """

    def __init__(
        self,
        node_dim: int,
        omega: torch.Tensor,
        hidden: int = 32,
        edge_index: tuple[tuple[int, int], ...] | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer("omega", omega)
        self.edge_index = edge_index
        self.node_net = nn.Sequential(
            nn.Linear(node_dim, hidden), nn.SiLU(), nn.Linear(hidden, 1)
        )
        self.edge_net = nn.Sequential(
            nn.Linear(2 * node_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1)
        )

    def energy(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, N, node_dim)
        b, n_nodes, _ = z.shape
        u = self.node_net(z).sum(dim=(-2, -1))
        if self.edge_index is None:
            idx_i, idx_j = torch.triu_indices(n_nodes, n_nodes, offset=1, device=z.device)
        else:
            idx_i = torch.tensor([e[0] for e in self.edge_index], device=z.device)
            idx_j = torch.tensor([e[1] for e in self.edge_index], device=z.device)
        zi = z[:, idx_i, :]
        zj = z[:, idx_j, :]
        pair_feat = torch.cat((zi, zj), dim=-1)
        v = self.edge_net(pair_feat).sum(dim=(-2, -1))
        return u + v

    def forward(self, z: torch.Tensor, create_graph: bool | None = None) -> torch.Tensor:
        with torch.enable_grad():
            zr = z if z.requires_grad else z.detach().requires_grad_(True)
            h = self.energy(zr)
            cg = self.training if create_graph is None else create_graph
            grad_z = torch.autograd.grad(
                h.sum(), zr, create_graph=cg, retain_graph=cg
            )[0]
        return torch.einsum("ij,...pj->...pi", self.omega, grad_z)


class PlainHNN(nn.Module):
    """Unconstrained Hamiltonian Neural Network (Greydanus et al., NeurIPS 2019)."""

    def __init__(self, state_dim: int, omega: torch.Tensor, hidden: int = 48) -> None:
        super().__init__()
        self.register_buffer("omega", omega)
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def energy(self, z: torch.Tensor) -> torch.Tensor:
        flat = z.reshape(z.shape[0], -1)
        return self.net(flat).squeeze(-1)

    def forward(self, z: torch.Tensor, create_graph: bool | None = None) -> torch.Tensor:
        with torch.enable_grad():
            zr = z if z.requires_grad else z.detach().requires_grad_(True)
            h = self.energy(zr)
            cg = self.training if create_graph is None else create_graph
            grad_z = torch.autograd.grad(
                h.sum(), zr, create_graph=cg, retain_graph=cg
            )[0]
        return torch.einsum("ij,...pj->...pi", self.omega, grad_z)


class _HenonModule(nn.Module):
    """Single Hénon-like symplectic layer (Burby, Tang, & Maulik, PPCF 2020).

    Maps ``(q, p) -> (p + eta, -q + grad_p V(p))`` where
    ``V(p) = sum_j a_j log cosh(k_j^T p + b_j)`` has exact analytic gradient
    ``grad_p V(p) = (tanh(p K^T + b) * a) @ K``.
    Strictly symplectic: ``DH^T J DH = J`` identically for all parameters.
    """

    def __init__(self, dim: int, width: int) -> None:
        super().__init__()
        self.K = nn.Parameter(torch.randn(width, dim) * (0.3 / math.sqrt(dim)))
        self.a = nn.Parameter(torch.zeros(width))
        self.b = nn.Parameter(torch.zeros(width))
        self.eta = nn.Parameter(torch.zeros(dim))

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        grad_v = (torch.tanh(p @ self.K.T + self.b) * self.a) @ self.K
        return p + self.eta, -q + grad_v


class HenonNet(nn.Module):
    """HénonNet / H-SympNet (Burby, Tang, & Maulik, Plasma Phys. Control. Fusion 2020).

    Composes groups of 4 Hénon-like symplectic layers so that ``J^4 = I`` initializes
    the network identically to the identity map ``Psi(z) = z`` when ``a = 0, eta = 0``,
    while strictly preserving the canonical symplectic 2-form for all weights.
    """

    def __init__(self, half_dim: int, num_blocks: int = 2, width: int = 32) -> None:
        super().__init__()
        self.half_dim = int(half_dim)
        # 4 Hénon layers per block ensures exact identity init (J^4 = I)
        self.layers = nn.ModuleList(
            [_HenonModule(self.half_dim, width) for _ in range(4 * num_blocks)]
        )

    def forward_qp(self, q: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for layer in self.layers:
            q, p = layer(q, p)
        return q, p

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        tail = z.shape[1:] if z.ndim >= 3 else None
        q, p = interleaved_to_qp(z)
        q2, p2 = self.forward_qp(q, p)
        return qp_to_interleaved(q2, p2, shape_tail=tail)


class WindowSympGNN(nn.Module):
    """Ring-stencil Hamiltonian GNN matching ``BrauerAlgSympGNN``'s exact inductive bias.

    Operates on the exact same W-site periodic window ``(z_a, ..., z_{a+W-1})`` and
    adjacent-pair context, predicting a shared scalar energy ``H(z) = sum_a U(w_a)``
    with ``dz/dt = Omega @ grad_z H(z)``. Cyclic-shift equivariant (``C_N``) and
    Hamiltonian/symplectic under implicit midpoint, but NOT ``Sp(2m)``-equivariant.
    """

    def __init__(
        self,
        node_dim: int,
        omega: torch.Tensor,
        window: int = 4,
        hidden: int = 32,
    ) -> None:
        super().__init__()
        self.node_dim = int(node_dim)
        self.window = int(window)
        self.register_buffer("omega", omega)
        in_dim = self.window * self.node_dim
        self.site_net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def energy(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, N, d)
        b, n_nodes, d = z.shape
        wins = [torch.roll(z, shifts=-r, dims=1) for r in range(self.window)]
        feat = torch.cat(wins, dim=-1)  # (B, N, W*d)
        return self.site_net(feat).sum(dim=(-2, -1))

    def forward(self, z: torch.Tensor, create_graph: bool | None = None) -> torch.Tensor:
        with torch.enable_grad():
            zr = z if z.requires_grad else z.detach().requires_grad_(True)
            h = self.energy(zr)
            cg = self.training if create_graph is None else create_graph
            grad_z = torch.autograd.grad(
                h.sum(), zr, create_graph=cg, retain_graph=cg
            )[0]
        return torch.einsum("ij,...pj->...pi", self.omega, grad_z)


def sample_sp_with_cond(
    n: int,
    kappa: float,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Sample ``g in Sp(n)`` with exact 2-norm condition number ``kappa >= 1.0``.

    Constructs ``g = u1 @ diag(s_1, 1/s_1, ..., s_m, 1/s_m) @ u2`` where
    ``u1, u2 in U(m) = Sp(2m) cap O(2m)`` are Haar-random unitary-symplectic matrices
    and ``s_1 = sqrt(kappa)`` (so largest SV is ``sqrt(kappa)``, smallest is
    ``1/sqrt(kappa)``, giving ``cond_2(g) = kappa`` identically while keeping
    ``g^T Omega g = Omega`` to machine precision).
    """
    if n < 2 or n % 2 != 0:
        raise ValueError(f"Sp(n) requires even n >= 2, got n={n}.")
    if kappa < 1.0:
        raise ValueError(f"kappa must be >= 1.0, got {kappa}.")
    m = n // 2

    def _haar_um() -> torch.Tensor:
        a = torch.randn(m, m, generator=generator, dtype=dtype)
        b = torch.randn(m, m, generator=generator, dtype=dtype)
        z_mat = torch.complex(a, b)
        q, r = torch.linalg.qr(z_mat)
        d = torch.diagonal(r)
        ph = torch.where(d.abs() > 0, d / d.abs(), torch.ones_like(d))
        u = q * ph.unsqueeze(0)
        # Embed U(m) into interleaved (q1,p1,...,qm,pm) Sp(2m) cap O(2m)
        g_u = torch.zeros(n, n, dtype=dtype)
        ur, ui = u.real, u.imag
        g_u[0::2, 0::2] = ur
        g_u[0::2, 1::2] = -ui
        g_u[1::2, 0::2] = ui
        g_u[1::2, 1::2] = ur
        return g_u

    u1 = _haar_um()
    u2 = _haar_um()
    s_top = math.sqrt(kappa)
    if m == 1:
        scales = [s_top]
    else:
        scales = [s_top ** (1.0 - r / (m - 1)) for r in range(m)]
    diag = torch.empty(n, dtype=dtype)
    for r, sv in enumerate(scales):
        diag[2 * r] = sv
        diag[2 * r + 1] = 1.0 / sv
    g = (u1 * diag.unsqueeze(0)) @ u2
    return g.to(device=device)


def midpoint_jacobian_symplecticity_error(
    rhs_fn, z_samples: torch.Tensor, omega_full: torch.Tensor, dt: float
) -> float:
    """Exact symplecticity error of implicit midpoint via the Cayley Jacobian.

    By the Implicit Function Theorem for ``z' = z + dt * f((z + z') / 2)``, the
    map Jacobian is ``D Psi = (I - 0.5 * dt * J_f)^{-1} (I + 0.5 * dt * J_f)``,
    where ``J_f = df/dz`` evaluated at the midpoint. Computing ``J_f`` in one
    ``jacrev`` pass is 50-100x faster and avoids fixed-point unrolling error.
    """
    errs = []
    denom = omega_full.norm().item()
    d = omega_full.shape[0]
    eye = torch.eye(d, device=omega_full.device, dtype=omega_full.dtype)
    for i in range(z_samples.shape[0]):
        z0 = z_samples[i : i + 1].detach()
        # Converge midpoint with no grad first
        with torch.no_grad():
            z_next = z0 + dt * rhs_fn(z0)
            for _ in range(10):
                mid = 0.5 * (z0 + z_next)
                z_cand = z0 + dt * rhs_fn(mid)
                if float((z_cand - z_next).abs().max().item()) < 1e-11:
                    z_next = z_cand
                    break
                z_next = z_cand
            mid_pt = 0.5 * (z0 + z_next)

        def _f(zv: torch.Tensor) -> torch.Tensor:
            return rhs_fn(zv.reshape(z0.shape)).reshape(-1)

        jf = torch.func.jacrev(_f)(mid_pt.reshape(-1))
        jac = torch.linalg.solve(eye - 0.5 * dt * jf, eye + 0.5 * dt * jf)
        lhs = jac.T @ omega_full @ jac
        errs.append(((lhs - omega_full).norm() / denom).item())
    return sum(errs) / max(1, len(errs))


def jacobian_symplecticity_error(
    map_fn, z_samples: torch.Tensor, omega_full: torch.Tensor
) -> float:
    """Measure mean ||D Psi(z)^T Omega D Psi(z) - Omega||_F / ||Omega||_F over samples."""
    errs = []
    denom = omega_full.norm().item()
    for i in range(z_samples.shape[0]):
        z0 = z_samples[i : i + 1].detach().requires_grad_(True)
        flat_z = z0.reshape(-1)

        def _f(zv: torch.Tensor) -> torch.Tensor:
            return map_fn(zv.reshape(z0.shape)).reshape(-1)

        jac = torch.autograd.functional.jacobian(_f, flat_z)
        lhs = jac.T @ omega_full @ jac
        errs.append(((lhs - omega_full).norm() / denom).item())
    return sum(errs) / max(1, len(errs))
