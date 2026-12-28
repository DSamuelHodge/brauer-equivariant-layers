"""Head-to-head O(3)/SO(3) molecular energy+force benchmark on MD17.

Compares Cartesian ``BrauerAlg O(3)`` models (zero Clebsch-Gordan transforms,
zero spherical harmonics, powered by closed-form O(n) (2,2) ``OrthogonalAlgebraicLayer``)
against:
  - ``Brauer SO(3) pair-E`` (2-body baseline from §6.6)
  - ``e3nn (0e+1o+2e)`` (compact 1-layer baseline from §6.6)
  - ``e3nn-Gate (lmax=2, 2L)`` (stronger 2-layer NequIP-style ``o3.Gate`` + cosine envelope)
  - ``Plain MLP`` (non-equivariant control)

Supports multiple MD17 molecules (``ethanol``, ``uracil``, ``salicylic``, ``aspirin``),
multiple splits/seeds, and reports exact ``E-MAE``, ``F-MAE``, fresh ``SO(3)`` rotated
``gOOD F-MAE``, ``F EquivRMSE``, wall-clock train time, peak VRAM, and parameter counts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from brauer_equivariant import (
    EquivariantLinear,
    OrthogonalAlgebraicLayer,
    get_device,
    sample_group_element,
)

try:
    from e3nn import o3
    from e3nn.nn import Gate

    HAS_E3NN = True
except ImportError:
    o3 = None  # type: ignore[assignment]
    Gate = None  # type: ignore[assignment]
    HAS_E3NN = False


_MD17_URLS = {
    "ethanol": [
        "http://www.quantum-machine.org/gdml/data/npz/md17_ethanol.npz",
        "http://www.quantum-machine.org/gdml/data/npz/ethanol_dft.npz",
    ],
    "uracil": [
        "http://www.quantum-machine.org/gdml/data/npz/md17_uracil.npz",
        "http://www.quantum-machine.org/gdml/data/npz/uracil_dft.npz",
    ],
    "salicylic": [
        "http://www.quantum-machine.org/gdml/data/npz/md17_salicylic.npz",
        "http://www.quantum-machine.org/gdml/data/npz/salicylic_dft.npz",
    ],
    "aspirin": [
        "http://www.quantum-machine.org/gdml/data/npz/md17_aspirin.npz",
        "http://www.quantum-machine.org/gdml/data/npz/aspirin_dft.npz",
    ],
}


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def load_md17(
    molecule: str = "ethanol",
    cache_dir: str = ".cache_md17",
    n_train: int = 1000,
    n_test: int = 200,
    split_seed: int = 2026,
):
    """Download/cache and deterministically split an MD17 DFT dataset."""
    if molecule not in _MD17_URLS:
        raise ValueError(f"Unknown molecule {molecule!r}; choose from {sorted(_MD17_URLS)}.")
    os.makedirs(cache_dir, exist_ok=True)
    path = Path(cache_dir) / f"md17_{molecule}.npz"
    if not path.exists():
        last_err = None
        for url in _MD17_URLS[molecule]:
            try:
                print(f"Downloading MD17 {molecule} from {url} ...")
                urllib.request.urlretrieve(url, path)
                break
            except Exception as exc:
                last_err = exc
        if not path.exists():
            raise RuntimeError(f"Could not download MD17 {molecule}: {last_err}")

    data = np.load(path)
    R = data["R"].astype(np.float32)
    E = data["E"].astype(np.float32).reshape(-1)
    F = data["F"].astype(np.float32)
    z = data["z"].astype(np.int64)

    rng = np.random.default_rng(split_seed)
    idx = rng.choice(len(R), size=n_train + n_test, replace=False)
    tr_idx, te_idx = idx[:n_train], idx[n_train:]

    R = R - R.mean(axis=1, keepdims=True)
    e_mean = float(E[tr_idx].mean())
    e_std = float(E[tr_idx].std()) + 1e-8
    E_norm = (E - e_mean) / e_std
    F_norm = F / e_std

    return (
        torch.from_numpy(R[tr_idx]),
        torch.from_numpy(E_norm[tr_idx]),
        torch.from_numpy(F_norm[tr_idx]),
        torch.from_numpy(R[te_idx]),
        torch.from_numpy(E_norm[te_idx]),
        torch.from_numpy(F_norm[te_idx]),
        torch.from_numpy(z),
        e_std,
    )


def _cosine_cutoff(r: torch.Tensor, rcut: float) -> torch.Tensor:
    return torch.where(r < rcut, 0.5 * (1.0 + torch.cos(math.pi * r / rcut)), torch.zeros_like(r))


def _directed_edges(n_atoms: int) -> tuple[torch.Tensor, torch.Tensor]:
    idx = torch.arange(n_atoms)
    ii, jj = torch.meshgrid(idx, idx, indexing="ij")
    mask = ii != jj
    return ii[mask], jj[mask]


class BrauerAlgMD17EnergyForce(nn.Module):
    """Cartesian O(3) (or chiral SO(3)) molecular potential built on ``OrthogonalAlgebraicLayer``.

    Maintains per-atom rank-1 dipole features ``v_i in R^{C_v x 3}`` and rank-2 symmetric
    moment features ``X_i in R^{C_m x 3 x 3}`` constructed directly from unit bond vectors
    and smooth RBF x cosine-cutoff edge weights (zero CG transforms, zero spherical harmonics).

    ``readout="node"`` uses a compact node-only invariant readout (low-data efficient);
    ``readout="edge"`` adds pairwise invariants ``(v_i·v_j, u·v, u^T X u, tr(X_i X_j), u·Xv)``.
    ``chiral=True`` adds the parity-odd ``SO(3)`` scalar triple product ``(v_0 x v_1) · u``
    so enantiomers are distinguishable under improper reflections (``det(g) = -1``).
    """

    def __init__(
        self,
        z_types: torch.Tensor,
        *,
        c_s: int = 16,
        c_v: int = 6,
        c_m: int = 4,
        n_rbf: int = 12,
        rcut: float = 5.0,
        max_trace_order: int = 3,
        n_hops: int = 1,
        readout: str = "node",
        chiral: bool = False,
        hidden: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if readout not in ("node", "edge"):
            raise ValueError(f"readout must be 'node' or 'edge', got {readout!r}.")
        self.register_buffer("z_types", z_types)
        n_atoms = len(z_types)
        ei, ej = _directed_edges(n_atoms)
        self.register_buffer("ei", ei)
        self.register_buffer("ej", ej)
        self.register_buffer("rbf_centers", torch.linspace(0.5, 4.5, n_rbf))
        self.rcut = float(rcut)
        self.c_v = int(c_v)
        self.c_m = int(c_m)
        self.n_hops = int(n_hops)
        self.readout = readout
        self.chiral = bool(chiral)
        self.norm_scale = 4.0

        self.z_emb = nn.Embedding(10, c_s)
        self.edge_w1 = nn.Sequential(
            nn.Linear(2 * c_s + n_rbf, hidden),
            nn.SiLU(),
            nn.Linear(hidden, c_v + c_m),
        )
        self.alg_layers = nn.ModuleList(
            [
                OrthogonalAlgebraicLayer(
                    n=3,
                    in_channels=c_m,
                    out_channels=c_m,
                    max_trace_order=max_trace_order,
                    residual=True,
                )
                for _ in range(n_hops)
            ]
        )
        self.v_mix = nn.ModuleList([nn.Linear(c_v, c_m, bias=False) for _ in range(n_hops)])
        self.v_self = nn.ModuleList([nn.Linear(c_v, c_v, bias=False) for _ in range(n_hops)])
        self.xv_mix = nn.ModuleList([nn.Linear(c_m, c_v, bias=False) for _ in range(n_hops)])

        # Node O(3) invariants: tr(X^r) for r=1..max_trace_order, ||v||^2, v·(Xv)
        node_inv_dim = c_s + c_m * max_trace_order + c_v + c_m
        self.node_update = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(node_inv_dim, hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, c_s),
                )
                for _ in range(n_hops)
            ]
        )

        drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.node_out = nn.Sequential(
            nn.Linear(c_s + c_m * max_trace_order + c_v + c_m, hidden),
            nn.SiLU(),
            drop,
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

        if self.readout == "edge":
            edge_inv_dim = n_rbf + 2 * c_s + 3 * c_v + 4 * c_m + (1 if self.chiral else 0)
            self.edge_out = nn.Sequential(
                nn.Linear(edge_inv_dim, hidden),
                nn.SiLU(),
                drop,
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 1),
            )
        else:
            self.edge_out = None

        if self.n_hops > 1:
            self.hop_w = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(2 * c_s + n_rbf, hidden),
                        nn.SiLU(),
                        nn.Linear(hidden, c_v + c_m),
                    )
                    for _ in range(n_hops - 1)
                ]
            )
        else:
            self.hop_w = nn.ModuleList()

    def _node_invariants(self, s: torch.Tensor, v: torch.Tensor, x: torch.Tensor, xv: torch.Tensor, alg: OrthogonalAlgebraicLayer) -> torch.Tensor:
        tr = alg._trace_invariants(x)  # (B, N, c_m * max_trace_order)
        v_sq = torch.asinh((v * v).sum(dim=-1))  # (B, N, c_v)
        # Norm-squared of contracted X_i v_mix(v_i): (B, N, c_m)
        xv_sq = torch.asinh((xv * xv).sum(dim=-1))
        return torch.cat((s, tr, v_sq, xv_sq), dim=-1)

    def energy(self, R: torch.Tensor) -> torch.Tensor:
        b, n_atoms, _ = R.shape
        ei, ej = self.ei, self.ej
        rij = R[:, ej, :] - R[:, ei, :]  # (B, E, 3)
        r_len = rij.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        u = rij / r_len  # unit bond vectors (B, E, 3)
        env = _cosine_cutoff(r_len, self.rcut)
        rbf = torch.exp(-((r_len - self.rbf_centers) ** 2) * 2.0) * env  # (B, E, n_rbf)

        s = self.z_emb(self.z_types).unsqueeze(0).expand(b, -1, -1)  # (B, N, c_s)
        e_in = torch.cat((s[:, ei, :], s[:, ej, :], rbf), dim=-1)
        ew = self.edge_w1(e_in) * env
        wv = ew[..., : self.c_v]  # (B, E, c_v)
        wm = ew[..., self.c_v :]  # (B, E, c_m)

        # Build per-atom rank-1 dipoles and rank-2 covariances
        v_msg = wv.unsqueeze(-1) * u.unsqueeze(-2)  # (B, E, c_v, 3)
        u_outer = u.unsqueeze(-1) * u.unsqueeze(-2)  # (B, E, 3, 3)
        x_msg = wm.unsqueeze(-1).unsqueeze(-1) * u_outer.unsqueeze(-3)  # (B, E, c_m, 3, 3)

        v = torch.zeros(b, n_atoms, self.c_v, 3, device=R.device, dtype=R.dtype)
        x = torch.zeros(b, n_atoms, self.c_m, 3, 3, device=R.device, dtype=R.dtype)
        v.index_add_(1, ei, v_msg)
        x.index_add_(1, ei, x_msg)
        v = v / self.norm_scale
        x = x / self.norm_scale

        xv = None
        for hop in range(self.n_hops):
            if hop > 0:
                e_in_h = torch.cat((s[:, ei, :], s[:, ej, :], rbf), dim=-1)
                ew_h = self.hop_w[hop - 1](e_in_h) * env
                wv_h = ew_h[..., : self.c_v]
                wm_h = ew_h[..., self.c_v :]
                v_add = torch.zeros_like(v)
                x_add = torch.zeros_like(x)
                v_add.index_add_(1, ei, wv_h.unsqueeze(-1) * u.unsqueeze(-2))
                x_add.index_add_(1, ei, wm_h.unsqueeze(-1).unsqueeze(-1) * u_outer.unsqueeze(-3))
                v = v + v_add / self.norm_scale
                x = x + x_add / self.norm_scale

            # Passes (B, N, c_m, 3, 3) directly into OrthogonalAlgebraicLayer
            # (closed-form 3-term O(3) (2,2) fast path, arbitrary leading batch dims!)
            x = self.alg_layers[hop](x)
            vm = self.v_mix[hop](v.transpose(-1, -2)).transpose(-1, -2)  # (B, N, c_m, 3)
            xv = torch.einsum("bncpq,bncq->bncp", x, vm)  # (B, N, c_m, 3)
            xv_proj = self.xv_mix[hop](xv.transpose(-1, -2)).transpose(-1, -2)
            v = self.v_self[hop](v.transpose(-1, -2)).transpose(-1, -2) + xv_proj

            n_inv = self._node_invariants(s, v, x, xv, self.alg_layers[hop])
            s = s + self.node_update[hop](n_inv)

        assert xv is not None
        final_n_inv = self._node_invariants(s, v, x, xv, self.alg_layers[-1])
        e_node = self.node_out(final_n_inv).sum(dim=(-2, -1))
        if self.edge_out is None:
            return e_node

        # Pairwise O(3) edge invariants
        vi, vj = v[:, ei, :, :], v[:, ej, :, :]
        xi, xj = x[:, ei, :, :, :], x[:, ej, :, :, :]
        xvi = xv[:, ei, :, :]
        ue = u.unsqueeze(-2)  # (B, E, 1, 3)
        feats = [
            rbf,
            s[:, ei, :],
            s[:, ej, :],
            torch.asinh((vi * vj).sum(dim=-1)),
            torch.asinh((vi * ue).sum(dim=-1)),
            torch.asinh((vj * ue).sum(dim=-1)),
            torch.asinh(torch.einsum("bep,becpq,beq->bec", u, xi, u)),
            torch.asinh(torch.einsum("bep,becpq,beq->bec", u, xj, u)),
            torch.asinh((xi * xj.transpose(-1, -2)).sum(dim=(-2, -1))),
            torch.asinh((xvi * ue).sum(dim=-1)),
        ]
        if self.chiral and self.c_v >= 2:
            # Parity-odd SO(3)-invariant scalar triple product: (v_0 x v_1) · u
            triple = (torch.linalg.cross(vi[:, :, 0, :], vi[:, :, 1, :], dim=-1) * u).sum(dim=-1, keepdim=True)
            feats.append(torch.asinh(triple))
        e_feat = torch.cat(feats, dim=-1)
        e_edge = (self.edge_out(e_feat) * env).sum(dim=(-2, -1))
        return e_node + e_edge

    def forward(self, R: torch.Tensor, create_graph: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            Rr = R if R.requires_grad else R.detach().requires_grad_(True)
            E = self.energy(Rr)
            F = -torch.autograd.grad(E.sum(), Rr, create_graph=create_graph, retain_graph=create_graph)[0]
        return E, F


class BrauerPairMD17EnergyForce(nn.Module):
    """2-body Brauer SO(3) pairwise baseline matching §6.6."""

    def __init__(self, z_types: torch.Tensor, hidden: int = 32) -> None:
        super().__init__()
        self.register_buffer("z_types", z_types)
        i_idx, j_idx = torch.triu_indices(len(z_types), len(z_types), offset=1)
        self.register_buffer("idx_i", i_idx)
        self.register_buffer("idx_j", j_idx)
        self.z_emb = nn.Embedding(10, 4)
        self.brauer_inv = EquivariantLinear("SO", n=3, k=2, l=0, in_channels=1, out_channels=1, bias=False)
        self.pair_mlp = nn.Sequential(
            nn.Linear(1 + 8, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def energy(self, R: torch.Tensor) -> torch.Tensor:
        rij = R[:, self.idx_i, :] - R[:, self.idx_j, :]
        outer = torch.einsum("bpi,bpj->bpij", rij, rij)
        inv = self.brauer_inv(outer.unsqueeze(2))  # (B, P, 1)
        r_dist = torch.sqrt(inv.abs() + 1e-6)
        b = R.shape[0]
        zi = self.z_emb(self.z_types[self.idx_i]).unsqueeze(0).expand(b, -1, -1)
        zj = self.z_emb(self.z_types[self.idx_j]).unsqueeze(0).expand(b, -1, -1)
        return self.pair_mlp(torch.cat((r_dist, zi + zj, zi * zj), dim=-1)).sum(dim=(-2, -1))

    def forward(self, R: torch.Tensor, create_graph: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            Rr = R if R.requires_grad else R.detach().requires_grad_(True)
            E = self.energy(Rr)
            F = -torch.autograd.grad(E.sum(), Rr, create_graph=create_graph, retain_graph=create_graph)[0]
        return E, F


if HAS_E3NN:

    class E3NNCompactMD17EnergyForce(nn.Module):
        """Compact 1-layer e3nn (0e+1o+2e) baseline matching §6.6."""

        def __init__(self, z_types: torch.Tensor, hidden_s: int = 12, hidden_v: int = 4) -> None:
            super().__init__()
            self.register_buffer("z_types", z_types)
            i_idx, j_idx = torch.triu_indices(len(z_types), len(z_types), offset=1)
            self.register_buffer("idx_i", i_idx)
            self.register_buffer("idx_j", j_idx)
            self.z_emb = nn.Embedding(10, hidden_s)
            self.irreps_node = o3.Irreps(f"{hidden_s}x0e")
            self.irreps_sh = o3.Irreps.spherical_harmonics(lmax=2)
            self.irreps_mid = o3.Irreps(f"{hidden_s}x0e + {hidden_v}x1o + {hidden_v}x2e")
            self.tp1 = o3.FullyConnectedTensorProduct(
                self.irreps_node, self.irreps_sh, self.irreps_mid, shared_weights=False
            )
            self.rbf_mlp = nn.Sequential(nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, self.tp1.weight_numel))
            self.tp2 = o3.FullyConnectedTensorProduct(self.irreps_mid, self.irreps_mid, o3.Irreps("8x0e"))
            self.readout = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
            self.register_buffer("rbf_centers", torch.linspace(0.5, 4.5, 12))

        def energy(self, R: torch.Tensor) -> torch.Tensor:
            b, n_atoms, _ = R.shape
            rij = R[:, self.idx_i, :] - R[:, self.idx_j, :]
            r_len = rij.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            sh = o3.spherical_harmonics(self.irreps_sh, rij, normalize=True, normalization="component")
            rbf = torch.exp(-((r_len - self.rbf_centers) ** 2) * 2.0)
            w1 = self.rbf_mlp(rbf)
            h = self.z_emb(self.z_types).unsqueeze(0).expand(b, -1, -1)
            msg = self.tp1(h[:, self.idx_j, :], sh, w1)
            node_agg = torch.zeros(b, n_atoms, self.irreps_mid.dim, device=R.device, dtype=R.dtype)
            node_agg.index_add_(1, self.idx_i, msg)
            node_agg.index_add_(1, self.idx_j, msg)
            return self.readout(self.tp2(node_agg, node_agg)).sum(dim=(-2, -1))

        def forward(self, R: torch.Tensor, create_graph: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
            with torch.enable_grad():
                Rr = R if R.requires_grad else R.detach().requires_grad_(True)
                E = self.energy(Rr)
                F = -torch.autograd.grad(E.sum(), Rr, create_graph=create_graph, retain_graph=create_graph)[0]
            return E, F


    class E3NNGatedMD17EnergyForce(nn.Module):
        """Stronger 2-layer NequIP-style gated ``e3nn`` baseline (``o3.Gate``, ``lmax=2``)."""

        def __init__(self, z_types: torch.Tensor, hidden_s: int = 16, hidden_g: int = 6, n_rbf: int = 12, rcut: float = 5.0) -> None:
            super().__init__()
            self.register_buffer("z_types", z_types)
            ei, ej = _directed_edges(len(z_types))
            self.register_buffer("ei", ei)
            self.register_buffer("ej", ej)
            self.register_buffer("rbf_centers", torch.linspace(0.5, 4.5, n_rbf))
            self.rcut = float(rcut)
            self.norm_scale = math.sqrt(max(1.0, float(len(z_types) - 1)))

            self.z_emb = nn.Embedding(10, hidden_s)
            self.irreps_sh = o3.Irreps.spherical_harmonics(lmax=2)
            irreps_in = o3.Irreps(f"{hidden_s}x0e")
            irreps_scalars = o3.Irreps(f"{hidden_s}x0e")
            irreps_gates = o3.Irreps(f"{2 * hidden_g}x0e")
            irreps_gated = o3.Irreps(f"{hidden_g}x1o + {hidden_g}x2e")
            # CRITICAL: o3.Gate requires [scalars, gates, gated] order!
            self.irreps_tp_out = irreps_scalars + irreps_gates + irreps_gated

            self.tp1 = o3.FullyConnectedTensorProduct(irreps_in, self.irreps_sh, self.irreps_tp_out, shared_weights=False)
            self.rbf1 = nn.Sequential(nn.Linear(n_rbf, 32), nn.SiLU(), nn.Linear(32, self.tp1.weight_numel))
            self.gate1 = Gate(
                irreps_scalars, [torch.nn.functional.silu],
                irreps_gates, [torch.sigmoid],
                irreps_gated,
            )
            self.tp2 = o3.FullyConnectedTensorProduct(self.gate1.irreps_out, self.irreps_sh, self.irreps_tp_out, shared_weights=False)
            self.rbf2 = nn.Sequential(nn.Linear(n_rbf, 32), nn.SiLU(), nn.Linear(32, self.tp2.weight_numel))
            self.gate2 = Gate(
                irreps_scalars, [torch.nn.functional.silu],
                irreps_gates, [torch.sigmoid],
                irreps_gated,
            )
            self.lin_self = o3.Linear(self.gate1.irreps_out, self.gate2.irreps_out)
            self.readout = nn.Sequential(
                nn.Linear(hidden_s, 32), nn.SiLU(), nn.Linear(32, 1)
            )
            self.hidden_s = hidden_s

        def energy(self, R: torch.Tensor) -> torch.Tensor:
            b, n_atoms, _ = R.shape
            rij = R[:, self.ej, :] - R[:, self.ei, :]
            r_len = rij.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            env = _cosine_cutoff(r_len, self.rcut)
            rbf = torch.exp(-((r_len - self.rbf_centers) ** 2) * 2.0) * env
            sh = o3.spherical_harmonics(self.irreps_sh, rij, normalize=True, normalization="component")

            h = self.z_emb(self.z_types).unsqueeze(0).expand(b, -1, -1)
            m1 = self.tp1(h[:, self.ej, :], sh, self.rbf1(rbf)) * env
            a1 = torch.zeros(b, n_atoms, self.irreps_tp_out.dim, device=R.device, dtype=R.dtype)
            a1.index_add_(1, self.ei, m1)
            h1 = self.gate1(a1 / self.norm_scale)

            m2 = self.tp2(h1[:, self.ej, :], sh, self.rbf2(rbf)) * env
            a2 = torch.zeros(b, n_atoms, self.irreps_tp_out.dim, device=R.device, dtype=R.dtype)
            a2.index_add_(1, self.ei, m2)
            h2 = self.gate2(a2 / self.norm_scale) + self.lin_self(h1)
            return self.readout(h2[..., : self.hidden_s]).sum(dim=(-2, -1))

        def forward(self, R: torch.Tensor, create_graph: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
            with torch.enable_grad():
                Rr = R if R.requires_grad else R.detach().requires_grad_(True)
                E = self.energy(Rr)
                F = -torch.autograd.grad(E.sum(), Rr, create_graph=create_graph, retain_graph=create_graph)[0]
            return E, F


class PlainMD17EnergyForce(nn.Module):
    def __init__(self, n_atoms: int = 9, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_atoms * 3, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def energy(self, R: torch.Tensor) -> torch.Tensor:
        return self.net(R.reshape(R.shape[0], -1)).squeeze(-1)

    def forward(self, R: torch.Tensor, create_graph: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            Rr = R if R.requires_grad else R.detach().requires_grad_(True)
            E = self.energy(Rr)
            F = -torch.autograd.grad(E.sum(), Rr, create_graph=create_graph, retain_graph=create_graph)[0]
        return E, F


def run_split(
    molecule: str,
    n_train: int,
    n_test: int,
    epochs: int,
    batch_size: int | None,
    seeds: tuple[int, ...],
    device: torch.device,
) -> list[dict]:
    R_tr, E_tr, F_tr, R_te, E_te, F_te, z, e_std = load_md17(
        molecule=molecule, n_train=n_train, n_test=n_test
    )
    R_tr, E_tr, F_tr = R_tr.to(device), E_tr.to(device), F_tr.to(device)
    R_te, E_te, F_te = R_te.to(device), E_te.to(device), F_te.to(device)
    z = z.to(device)

    specs: list[tuple[str, callable, float]] = [
        ("Brauer SO(3) pair-E", lambda: BrauerPairMD17EnergyForce(z, hidden=32), 0.015),
        ("BrauerAlg O(3) 1h-node", lambda: BrauerAlgMD17EnergyForce(z, n_hops=1, readout="node"), 0.01),
        ("BrauerAlg O(3) 1h-edge", lambda: BrauerAlgMD17EnergyForce(z, n_hops=1, readout="edge"), 0.01),
        ("BrauerAlg O(3) 2h-edge", lambda: BrauerAlgMD17EnergyForce(z, n_hops=2, readout="edge"), 0.008),
    ]
    if HAS_E3NN:
        specs.append(("e3nn (0e+1o+2e)", lambda: E3NNCompactMD17EnergyForce(z, hidden_s=12, hidden_v=4), 0.01))
        specs.append(("e3nn-Gate (lmax=2,2L)", lambda: E3NNGatedMD17EnergyForce(z, hidden_s=12, hidden_g=4), 0.008))
    specs.append(("Plain MLP", lambda: PlainMD17EnergyForce(n_atoms=len(z), hidden=64), 0.01))

    bs_lbl = "full" if batch_size is None else str(batch_size)
    print(f"\n=== MD17 {molecule} (n_train={n_train}, n_test={n_test}, ep={epochs}, bs={bs_lbl}, seeds={seeds}, {device}) ===")
    hdr = (
        f"{'Model':23s} | {'Params':>6s} | {'Time(s)':>7s} | {'PeakMB':>6s} | "
        f"{'E-MAE':>11s} | {'F-MAE':>11s} | {'gOOD F':>11s} | {'F EquivRMSE':>11s}"
    )
    print(hdr)
    print("-" * len(hdr))

    g_gen = torch.Generator(device="cpu").manual_seed(77)
    g_rot = sample_group_element("SO", 3, generator=g_gen, dtype=torch.float32).to(device)
    rows = []

    for name, ctor, lr in specs:
        e_list, f_list, g_list, eq_list, t_list, mem_list = [], [], [], [], [], []
        n_params = 0
        for sd in seeds:
            torch.manual_seed(sd)
            model = ctor().to(device)
            n_params = _count_params(model)
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            t0 = time.perf_counter()
            model.train()
            for _ in range(epochs):
                if batch_size is None or batch_size >= n_train:
                    opt.zero_grad()
                    E_p, F_p = model(R_tr, create_graph=True)
                    loss = (E_p - E_tr).pow(2).mean() + 10.0 * (F_p - F_tr).pow(2).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                    opt.step()
                else:
                    perm = torch.randperm(n_train, device=device)
                    for i in range(0, n_train, batch_size):
                        bi = perm[i : i + batch_size]
                        opt.zero_grad()
                        E_p, F_p = model(R_tr[bi], create_graph=True)
                        loss = (E_p - E_tr[bi]).pow(2).mean() + 10.0 * (F_p - F_tr[bi]).pow(2).mean()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                        opt.step()
                sched.step()
            _sync(device)
            t_list.append(time.perf_counter() - t0)
            mem_list.append(torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0)

            model.eval()
            E_id, F_id = model(R_te, create_graph=False)
            e_list.append((E_id.detach() - E_te).abs().mean().item() * e_std)
            f_list.append((F_id.detach() - F_te).abs().mean().item() * e_std)

            R_rot = torch.einsum("ij,bnj->bni", g_rot, R_te)
            F_rot_true = torch.einsum("ij,bnj->bni", g_rot, F_te)
            F_rot_exp = torch.einsum("ij,bnj->bni", g_rot, F_id.detach())
            _, F_rot_pred = model(R_rot, create_graph=False)
            g_list.append((F_rot_pred.detach() - F_rot_true).abs().mean().item() * e_std)
            eq_list.append((F_rot_pred.detach() - F_rot_exp).pow(2).mean().sqrt().item() * e_std)

        def _fmt(xs):
            m = statistics.mean(xs)
            s = statistics.stdev(xs) if len(xs) > 1 else 0.0
            return f"{m:5.3f}±{s:4.3f}" if len(xs) > 1 else f"{m:11.3f}"

        print(
            f"{name:23s} | {n_params:6d} | {statistics.mean(t_list):7.2f} | {max(mem_list):6.1f} | "
            f"{_fmt(e_list):>11s} | {_fmt(f_list):>11s} | {_fmt(g_list):>11s} | {statistics.mean(eq_list):11.2e}"
        )
        rows.append(
            {
                "molecule": molecule,
                "n_train": n_train,
                "n_test": n_test,
                "epochs": epochs,
                "batch_size": batch_size,
                "seeds": list(seeds),
                "model": name,
                "params": n_params,
                "time_s": statistics.mean(t_list),
                "peak_mb": max(mem_list),
                "e_mae_mean": statistics.mean(e_list),
                "e_mae_std": statistics.stdev(e_list) if len(e_list) > 1 else 0.0,
                "f_mae_mean": statistics.mean(f_list),
                "f_mae_std": statistics.stdev(f_list) if len(f_list) > 1 else 0.0,
                "good_f_mae_mean": statistics.mean(g_list),
                "equiv_rmse_mean": statistics.mean(eq_list),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--molecule", choices=tuple(sorted(_MD17_URLS)), default="ethanol")
    ap.add_argument("--seeds", type=str, default="0,1,2")
    ap.add_argument("--splits", type=str, default="160,1000")
    ap.add_argument("--epochs-160", type=int, default=200)
    ap.add_argument("--epochs-1000", type=int, default=120)
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args()

    device = get_device(prefer_cuda=True)
    seeds = tuple(int(s) for s in args.seeds.split(","))
    splits = [int(s) for s in args.splits.split(",")]
    all_rows = []
    for n_tr in splits:
        if n_tr <= 200:
            all_rows.extend(run_split(args.molecule, n_tr, 80, args.epochs_160, None, seeds, device))
        else:
            all_rows.extend(run_split(args.molecule, n_tr, 200, args.epochs_1000, 64, seeds, device))

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"device": str(device), "rows": all_rows}, indent=2), encoding="utf-8")
        print(f"\nSaved JSON to {out}")


if __name__ == "__main__":
    main()
