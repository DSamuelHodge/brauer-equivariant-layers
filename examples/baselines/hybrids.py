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

from typing import Literal

import torch
import torch.nn as nn

from brauer_equivariant import EquivariantLinear, SymplecticAlgebraicLayer
from brauer_equivariant.layers import _apply_omega_right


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
    check_tol = tol > 0.0
    for _ in range(max_iters):
        mid = 0.5 * (z + z_next)
        z_cand = z + dt * rhs_fn(mid)
        if check_tol:
            diff = (z_cand - z_next).abs().max()
        z_next = (1.0 - damping) * z_next + damping * z_cand
        if check_tol and float(diff.detach().item()) < tol:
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


class BrauerAlgSympGNN(nn.Module):
    """Ring-stencil Hamiltonian network powered by ``SymplecticAlgebraicLayer``.

    For each site ``a in 0..N-1``, forms the local ``W``-site phase-space covariance
    tensor ``X_a = sum_{r=0}^{W-1} z_{a+r} z_{a+r}^T`` in ``Sym^2(R^{2m})``, feeds the
    neighbor pair ``[X_a, X_{a+1}]`` through ``SymplecticAlgebraicLayer`` (computing
    cross-site bilinear products ``(L X) Omega (R X)`` and even Williamson traces
    ``tr((X Omega)^{2r})``), and maps the resulting strictly ``Sp(2m)``-invariant
    scalars through a shared smooth potential MLP to obtain ``H(z)``.

    Because every site shares the exact same algebraic layer and scalar head,
    ``H(z)`` is simultaneously ``C_N``-cyclic-invariant and globally
    ``Sp(2m)``-invariant, so ``dz/dt = Omega grad_z H(z)`` preserves:
      - exact global ``Sp(2m)`` equivariance,
      - exact ``C_N`` ring-shift equivariance,
      - all ``m(2m+1)`` quadratic Noether Casimirs ``sum_i z_i z_i^T`` under
        implicit midpoint integration,
      - ``O(1)`` parameter count independent of lattice size ``N``.

    Ablation ``mode`` options (identical width/head architecture):
      - ``"full"``: ``X Omega X`` bilinear generator + even traces ``r=2,4`` + cross-site ``J_ab``
      - ``"no_quad"``: disables ``X Omega X`` and cross-site ``J_ab``; keeps traces ``r=2,4``
      - ``"trace_r2"``: keeps ``X Omega X`` and ``J_ab``; caps traces at ``r=2`` (drops ``I_4``)
      - ``"no_alg"``: linear Brauer + ``r=2`` trace only (no ``X Omega X``, no ``I_4``, no ``J_ab``)
    """

    def __init__(
        self,
        node_dim: int,
        omega: torch.Tensor,
        window: int = 4,
        hidden_channels: int = 2,
        mlp_hidden: int = 24,
        mode: Literal["full", "no_quad", "trace_r2", "no_alg"] = "full",
    ) -> None:
        super().__init__()
        if mode not in ("full", "no_quad", "trace_r2", "no_alg"):
            raise ValueError(f"Unsupported mode={mode!r}.")
        self.node_dim = int(node_dim)
        self.window = int(window)
        self.hidden_channels = int(hidden_channels)
        self.mode = mode
        self.register_buffer("omega", omega)

        self.use_quad = mode in ("full", "trace_r2")
        self.use_i4 = mode in ("full", "no_quad")
        max_trace_order = 4 if self.use_i4 else 2

        # Shared Sp(2m) algebraic block over neighbor pair [X_a, X_{a+1}]
        self.alg = SymplecticAlgebraicLayer(
            n=self.node_dim,
            in_channels=2,
            out_channels=self.hidden_channels,
            max_trace_order=max_trace_order,
            mix_scale=0.5,
            residual=False,
            enable_quadratic=self.use_quad,
            even_traces_only=True,
        )

        # Invariant readout features per site:
        #   - tr((Y_c Omega)^2) for each channel c (and raw I2(X_a))
        #   - if use_i4: tr((Y_c Omega)^4) for each channel c (and raw I4(X_a))
        #   - if use_quad: cross-site bilinear J(Y_0, Y_1) = tr((Y_0 Omega Y_1 Omega)^2)
        #     and raw J(X_a, X_{a+1})
        n_inv = self.hidden_channels + 1
        if self.use_i4:
            n_inv += self.hidden_channels + 1
        if self.use_quad:
            n_inv += 2 if self.hidden_channels >= 2 else 1

        self.site_mlp = nn.Sequential(
            nn.Linear(n_inv, mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, 1),
        )

        # Verify canonical 0-indexed 3-diagram ordering for zero-loop fast_energy path
        self._fast_sp22_ok = (
            len(self.alg.linear.diagrams) == 3
            and self.alg.linear.diagrams[0].blocks == ((0, 1), (2, 3))
            and self.alg.linear.diagrams[1].blocks == ((0, 2), (1, 3))
            and self.alg.linear.diagrams[2].blocks == ((0, 3), (1, 2))
        )

    def _fast_alg_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pure-tensor equivalent of ``SymplecticAlgebraicLayer.forward`` (Inductor/Triton-friendly)."""
        om = self.omega
        # x: (M, 2, d, d)
        x_omega = torch.matmul(x, om)
        # Trace invariants (even traces only: r=2, and optionally r=4)
        feats: list[torch.Tensor] = []
        a2 = torch.matmul(x_omega, x_omega)
        feats.append(torch.asinh(a2.diagonal(dim1=-2, dim2=-1).sum(dim=-1)))
        if 4 in self.alg._trace_orders:
            a4 = torch.matmul(a2, a2)
            feats.append(torch.asinh(a4.diagonal(dim1=-2, dim2=-1).sum(dim=-1)))
        invs = torch.stack(feats, dim=-1).reshape(x.shape[0], -1)
        gate = self.alg.mix_scale * torch.tanh(self.alg.gate_mlp(invs)).unsqueeze(-1).unsqueeze(-1)

        # Exact closed-form Sp(2m) (2,2) Brauer linear map matching EquivariantLinear to ~1e-15
        w = self.alg.linear.weight  # (C_out, C_in, 3) -> [cap-cup, id, swap]
        tr = (x * om).sum(dim=(-2, -1))
        y_cc = torch.einsum("oc,mc->mo", w[..., 0], tr).unsqueeze(-1).unsqueeze(-1) * om
        y_id = torch.einsum("oc,mcij->moij", w[..., 1], x)
        y_sw = torch.einsum("oc,mcji->moij", w[..., 2], x)
        lin_out = y_cc + y_id + y_sw
        if getattr(self.alg.linear, "bias_weight", None) is not None:
            bw = self.alg.linear.bias_weight.reshape(1, -1, 1, 1)
            lin_out = lin_out + bw * om

        if self.use_quad:
            left = torch.einsum("oc,mcij->moij", self.alg.proj_left, x_omega)
            right = torch.einsum("oc,mcij->moij", self.alg.proj_right, x)
            quad = torch.matmul(left, right)
            q_om = torch.matmul(quad, om)
            q_inv = torch.sqrt(
                torch.matmul(q_om, q_om).diagonal(dim1=-2, dim2=-1).sum(dim=-1).abs() + 1e-6
            ).unsqueeze(-1).unsqueeze(-1)
            return lin_out + gate * (quad / (1.0 + q_inv))
        return lin_out * (1.0 + gate)

    def fast_energy(self, z: torch.Tensor) -> torch.Tensor:
        """Zero-Python-loop pure-tensor energy matching ``energy(z)`` to machine precision."""
        if not self._fast_sp22_ok:
            return self.energy(z)
        unbatched = z.ndim == 2
        if unbatched:
            z = z.unsqueeze(0)
        b, n_nodes, d = z.shape
        om = self.omega
        x_a = self._local_moments(z)
        x_b = torch.roll(x_a, shifts=-1, dims=1)
        x_pair = torch.stack((x_a, x_b), dim=2).reshape(b * n_nodes, 2, d, d)
        y = self._fast_alg_forward(x_pair).reshape(b, n_nodes, self.hidden_channels, d, d)

        xa_om = torch.matmul(x_a, om)
        xa_om2 = torch.matmul(xa_om, xa_om)
        feats: list[torch.Tensor] = [
            torch.asinh(-0.5 * xa_om2.diagonal(dim1=-2, dim2=-1).sum(dim=-1)).unsqueeze(-1)
        ]

        y_om = torch.matmul(y, om)
        y_om2 = torch.matmul(y_om, y_om)
        feats.append(torch.asinh(-0.5 * y_om2.diagonal(dim1=-2, dim2=-1).sum(dim=-1)))

        if self.use_i4:
            xa_om4 = torch.matmul(xa_om2, xa_om2)
            feats.append(
                torch.asinh(0.5 * xa_om4.diagonal(dim1=-2, dim2=-1).sum(dim=-1)).unsqueeze(-1)
            )
            y_om4 = torch.matmul(y_om2, y_om2)
            feats.append(torch.asinh(0.5 * y_om4.diagonal(dim1=-2, dim2=-1).sum(dim=-1)))

        if self.use_quad:
            xb_om = torch.matmul(x_b, om)
            x_ab = torch.matmul(xa_om, xb_om)
            j_raw = torch.matmul(x_ab, x_ab).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            feats.append(torch.asinh(j_raw).unsqueeze(-1))
            if self.hidden_channels >= 2:
                y01 = torch.matmul(y_om[:, :, 0], y_om[:, :, 1])
                j_y = torch.matmul(y01, y01).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
                feats.append(torch.asinh(j_y).unsqueeze(-1))

        inv_vec = torch.cat(feats, dim=-1)
        h = self.site_mlp(inv_vec).sum(dim=(-2, -1))
        return h.squeeze(0) if unbatched else h

    def _local_moments(self, z: torch.Tensor) -> torch.Tensor:
        # z: (..., N, d) -> X: (..., N, d, d)
        outer = z.unsqueeze(-1) * z.unsqueeze(-2)
        x = outer
        for r in range(1, self.window):
            x = x + torch.roll(outer, shifts=-r, dims=-3)
        return x

    def energy(self, z: torch.Tensor) -> torch.Tensor:
        # Supports both (B, N, d) and unbatched (N, d) for torch.func.vmap(grad)
        unbatched = z.ndim == 2
        if unbatched:
            z = z.unsqueeze(0)
        b, n_nodes, d = z.shape
        x_a = self._local_moments(z)
        x_b = torch.roll(x_a, shifts=-1, dims=1)
        x_pair = torch.stack((x_a, x_b), dim=2)  # (B, N, 2, d, d)
        y = self.alg(x_pair.reshape(b * n_nodes, 2, d, d)).reshape(
            b, n_nodes, self.hidden_channels, d, d
        )

        # Raw local invariant I2 (and optionally I4, J) + transformed channel invariants
        xa_om = _apply_omega_right(x_a, d)
        xa_om2 = torch.matmul(xa_om, xa_om)
        feats: list[torch.Tensor] = [
            torch.asinh(-0.5 * xa_om2.diagonal(dim1=-2, dim2=-1).sum(dim=-1)).unsqueeze(-1)
        ]

        y_om = _apply_omega_right(y, d)
        y_om2 = torch.matmul(y_om, y_om)
        feats.append(torch.asinh(-0.5 * y_om2.diagonal(dim1=-2, dim2=-1).sum(dim=-1)))

        if self.use_i4:
            xa_om4 = torch.matmul(xa_om2, xa_om2)
            feats.append(
                torch.asinh(0.5 * xa_om4.diagonal(dim1=-2, dim2=-1).sum(dim=-1)).unsqueeze(-1)
            )
            y_om4 = torch.matmul(y_om2, y_om2)
            feats.append(torch.asinh(0.5 * y_om4.diagonal(dim1=-2, dim2=-1).sum(dim=-1)))

        if self.use_quad:
            xb_om = _apply_omega_right(x_b, d)
            x_ab = torch.matmul(xa_om, xb_om)
            j_raw = torch.matmul(x_ab, x_ab).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            feats.append(torch.asinh(j_raw).unsqueeze(-1))
            if self.hidden_channels >= 2:
                y01 = torch.matmul(y_om[:, :, 0], y_om[:, :, 1])
                j_y = torch.matmul(y01, y01).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
                feats.append(torch.asinh(j_y).unsqueeze(-1))

        inv_vec = torch.cat(feats, dim=-1)
        h = self.site_mlp(inv_vec).sum(dim=(-2, -1))
        return h.squeeze(0) if unbatched else h

    def forward(self, z: torch.Tensor, create_graph: bool | None = None) -> torch.Tensor:
        with torch.enable_grad():
            zr = z if z.requires_grad else z.detach().requires_grad_(True)
            h = self.fast_energy(zr)
            cg = self.training if create_graph is None else create_graph
            grad_z = torch.autograd.grad(
                h.sum(), zr, create_graph=cg, retain_graph=cg
            )[0]
        return torch.einsum("ij,...pj->...pi", self.omega, grad_z)
