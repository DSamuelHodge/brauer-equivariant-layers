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

    def forward(self, z: torch.Tensor, create_graph: bool | None = None) -> torch.Tensor:
        with torch.enable_grad():
            zr = z if z.requires_grad else z.detach().requires_grad_(True)
            flat = zr.reshape(zr.shape[0], -1)
            h = self.net(flat).squeeze(-1)
            cg = self.training if create_graph is None else create_graph
            grad_z = torch.autograd.grad(
                h.sum(), zr, create_graph=cg, retain_graph=cg
            )[0]
        return torch.einsum("ij,...pj->...pi", self.omega, grad_z)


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
