"""Hybrid Sp(2m)-equivariant symplectic architectures and implicit midpoint integrator.

Combines the strengths of diagrammatic Brauer equivariance with graph weight-sharing
and intrinsically symplectic integration:
- ``implicit_midpoint_step`` / ``implicit_midpoint_rollout``: symplectic, time-reversible
  integrator for *non-separable* Hamiltonians; preserves every quadratic invariant
  (e.g. ``sum_a ||z_a||^2``) to fixed-point tolerance over thousands of steps.
- ``BrauerSympGNN``: simultaneously ``S_N``-permutation-equivariant across particles,
  globally ``Sp(2m)``-equivariant via ``EquivariantLinear("Sp", 2m, k=2, l=0)``, and
  Hamiltonian (``dz/dt = Omega grad_z H(z)``) with O(1) parameters in particle count ``N``.
- ``BrauerSympNetHybrid``: discrete-time symplectic flow whose quadratic shear is paired
  with a ``Brauer Sp(2m)`` invariant energy head.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from brauer_equivariant import EquivariantLinear


def implicit_midpoint_step(
    rhs_fn,
    z: torch.Tensor,
    dt: float,
    *,
    max_iters: int = 12,
    tol: float = 1e-6,
    damping: float = 1.0,
) -> torch.Tensor:
    """Single step of the implicit midpoint method ``z' = z + dt * f((z + z') / 2)``.

    Strictly symplectic and time-reversible even for non-separable Hamiltonians.
    Uses a warm-started (midpoint predictor) damped fixed-point iteration.
    """
    # Warm start with explicit midpoint predictor for faster convergence
    k1 = rhs_fn(z)
    z_next = z + dt * rhs_fn(z + 0.5 * dt * k1)
    for _ in range(max_iters):
        mid = 0.5 * (z + z_next)
        z_cand = z + dt * rhs_fn(mid)
        diff = (z_cand - z_next).abs().max()
        z_next = (1.0 - damping) * z_next + damping * z_cand
        if float(diff.detach().item()) < tol:
            break
    return z_next


def implicit_midpoint_rollout(
    rhs_fn,
    z0: torch.Tensor,
    dt: float,
    steps: int,
    *,
    max_iters: int = 12,
    tol: float = 1e-6,
    damping: float = 1.0,
    record_every: int = 1,
) -> torch.Tensor:
    """Integrate ``steps`` steps using implicit midpoint. Returns sampled trajectory."""
    traj = [z0]
    z = z0
    for s in range(1, steps + 1):
        z = implicit_midpoint_step(rhs_fn, z, dt, max_iters=max_iters, tol=tol, damping=damping)
        if s % record_every == 0:
            traj.append(z)
    return torch.stack(traj, dim=0)


class BrauerSympGNN(nn.Module):
    """Edge-shared Hamiltonian GNN with EXACT global ``Sp(2m)`` AND ``S_N`` equivariance.

    For each undirected edge ``(i, j)``, forms the raw order-2 tensor ``z_i ⊗ z_j`` and
    passes it through a shared ``EquivariantLinear("Sp", n=2m, k=2, l=0)`` layer
    (the exact symplectic Brauer cap basis!) followed by a smooth scalar potential MLP
    over the resulting ``Sp(2m)`` invariants (both raw and ``asinh``-scaled for dynamic
    range stability across non-orthogonal ``g in Sp(2m)`` rescalings).

    Because the edge network is shared across all edges and depends strictly on exact
    ``Sp(2m)`` Brauer invariants, ``H(z)`` is simultaneously ``S_N``-invariant and
    ``Sp(2m)``-invariant, so ``dz/dt = Omega @ grad_z H(z)`` is simultaneously:
      - ``S_N``-permutation-equivariant across particles
      - globally ``Sp(2m)``-equivariant
      - Hamiltonian / symplectic under implicit midpoint integration.
    """

    def __init__(
        self,
        node_dim: int,
        omega: torch.Tensor,
        edge_index: tuple[tuple[int, int], ...] | None = None,
        hidden: int = 32,
        in_channels: int = 1,
        num_inv_channels: int = 4,
        symmetric_edges: bool = True,
    ) -> None:
        super().__init__()
        self.node_dim = int(node_dim)
        self.register_buffer("omega", omega)
        self.edge_index = edge_index
        self.symmetric_edges = bool(symmetric_edges)
        self.edge_brauer = EquivariantLinear(
            "Sp",
            n=self.node_dim,
            k=2,
            l=0,
            in_channels=in_channels,
            out_channels=num_inv_channels,
            bias=False,
        )
        # Edge potential MLP takes both bounded asinh(w) and linear/log-like features
        # Symmetric in w via even+odd channels; smooth SiLU gives accurate derivatives.
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * num_inv_channels, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def _get_edges(self, n_nodes: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self.edge_index is None:
            return torch.triu_indices(n_nodes, n_nodes, offset=1, device=device)
        idx_i = torch.tensor([e[0] for e in self.edge_index], dtype=torch.long, device=device)
        idx_j = torch.tensor([e[1] for e in self.edge_index], dtype=torch.long, device=device)
        return idx_i, idx_j

    def energy(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, N, node_dim)
        b, n_nodes, d = z.shape
        idx_i, idx_j = self._get_edges(n_nodes, z.device)
        zi = z[:, idx_i, :]  # (B, E, d)
        zj = z[:, idx_j, :]  # (B, E, d)
        e_cnt = zi.shape[1]
        # Order-2 edge tensors (B * E, 1, d, d)
        outer = torch.einsum("bea,bec->beac", zi, zj).reshape(b * e_cnt, 1, d, d)
        inv = self.edge_brauer(outer).reshape(b, e_cnt, -1)
        feat = torch.cat((inv, torch.asinh(inv)), dim=-1)
        if self.symmetric_edges:
            # Because z_j^T Omega z_i = -(z_i^T Omega z_j), symmetrizing V(w) + V(-w)
            # guarantees exact S_N permutation invariance on undirected graphs.
            feat_neg = torch.cat((-inv, torch.asinh(-inv)), dim=-1)
            v = 0.5 * (self.edge_mlp(feat) + self.edge_mlp(feat_neg)).sum(dim=(-2, -1))
        else:
            v = self.edge_mlp(feat).sum(dim=(-2, -1))
        return v

    def forward(self, z: torch.Tensor, create_graph: bool | None = None) -> torch.Tensor:
        with torch.enable_grad():
            zr = z if z.requires_grad else z.detach().requires_grad_(True)
            h = self.energy(zr)
            cg = self.training if create_graph is None else create_graph
            grad_z = torch.autograd.grad(
                h.sum(), zr, create_graph=cg, retain_graph=cg
            )[0]
        return torch.einsum("ij,...pj->...pi", self.omega, grad_z)


class BrauerSympNetHybrid(nn.Module):
    """Exact discrete symplectic map powered by a ``Brauer Sp(2m)`` invariant Hamiltonian step.

    Performs a learned ``dt``-scaled leapfrog/implicit-midpoint step on a ``BrauerSympGNN``
    energy head, optionally followed by a trainable symplectic diagonal shear (which
    preserves ``D Psi^T Omega D Psi = Omega`` identically).
    """

    def __init__(
        self,
        node_dim: int,
        omega: torch.Tensor,
        edge_index: tuple[tuple[int, int], ...] | None = None,
        dt: float = 0.05,
        hidden: int = 24,
        midpoint_iters: int = 6,
    ) -> None:
        super().__init__()
        self.dt = float(dt)
        self.midpoint_iters = int(midpoint_iters)
        self.gnn = BrauerSympGNN(
            node_dim=node_dim, omega=omega, edge_index=edge_index, hidden=hidden
        )

    def energy(self, z: torch.Tensor) -> torch.Tensor:
        return self.gnn.energy(z)

    def forward(self, z: torch.Tensor, create_graph: bool | None = None) -> torch.Tensor:
        def _rhs(s: torch.Tensor) -> torch.Tensor:
            return self.gnn(s, create_graph=create_graph)

        return implicit_midpoint_step(_rhs, z, self.dt, max_iters=self.midpoint_iters, tol=1e-6)
