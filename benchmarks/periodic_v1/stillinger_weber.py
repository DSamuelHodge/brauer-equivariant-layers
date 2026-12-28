"""Offline exact Stillinger-Weber (1985) Silicon empirical potential & dataset generator.

IMPORTANT: Stillinger-Weber (SW) silicon is a classic **empirical interatomic potential**
(2-body + 3-body tetrahedral angular terms), NOT first-principles DFT. It provides an
exact, offline, reproducible ``float64`` periodic-crystal ground truth with full triclinic
strain, ``GL_3(Z)`` basis changes, Cauchy/virial stress, and ``2x2x2`` supercell OOD.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from brauer_equivariant import energy_force_stress, periodic_radius_graph


# Standard Stillinger & Weber (1985) parameters for Silicon (Z = 14)
SW_EPS = 2.1683       # eV
SW_SIGMA = 2.0951     # Angstrom
SW_A = 1.80           # dimensionless cutoff multiplier (rcut = a * sigma = 3.77118 A)
SW_BIG_A = 7.049556277
SW_BIG_B = 0.6022245584
SW_P = 4
SW_Q = 0
SW_LAMBDA = 21.0
SW_GAMMA = 1.20
SW_COS_THETA0 = -1.0 / 3.0
SW_RCUT = SW_A * SW_SIGMA
SI_A0 = 5.43095       # Diamond-cubic equilibrium lattice constant (Angstrom)


def stillinger_weber_energy(R: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    """Compute exact Stillinger-Weber Silicon total energy (eV) under arbitrary triclinic PBC."""
    b_size = R.shape[0]
    b_idx, src, _dst, rij = periodic_radius_graph(R, cell, SW_RCUT)
    if int(b_idx.numel()) == 0:
        return (R * 0.0).sum() + (cell * 0.0).sum()

    r = torch.sqrt((rij * rij).sum(dim=-1) + 1e-30)
    # Safe smooth cutoff mask: exp(sigma / (-1e-4)) == 0 in float64
    active = r < (SW_RCUT - 1e-4)
    if not bool(active.any()):
        return (R * 0.0).sum() + (cell * 0.0).sum()

    b_a = b_idx[active]
    src_a = src[active]
    rij_a = rij[active]
    r_a = r[active]
    u_a = rij_a / r_a.unsqueeze(-1)

    rs = r_a / SW_SIGMA
    denom = (r_a - SW_RCUT).clamp(max=-1e-4)
    e2_pair = 0.5 * SW_EPS * SW_BIG_A * (SW_BIG_B * rs.pow(-SW_P) - 1.0) * torch.exp(SW_SIGMA / denom)
    E = torch.zeros(b_size, dtype=R.dtype, device=R.device)
    E.index_add_(0, b_a, e2_pair)

    # 3-body angular term grouped per central atom (b, i)
    n_atoms = R.shape[1]
    center_id = b_a * n_atoms + src_a
    # Precompute exp(gamma * sigma / (r - a * sigma))
    f_exp = torch.exp((SW_GAMMA * SW_SIGMA) / denom)
    # Sort edges by central atom so we form only intra-center unordered pairs (j < k)
    order = torch.argsort(center_id)
    c_sorted = center_id[order]
    u_sorted = u_a[order]
    fe_sorted = f_exp[order]

    unique_c, counts = torch.unique_consecutive(c_sorted, return_counts=True)
    e3_total = torch.zeros(b_size, dtype=R.dtype, device=R.device)
    offset = 0
    for c_val, cnt_t in zip(unique_c.tolist(), counts.tolist()):
        if cnt_t >= 2:
            ug = u_sorted[offset : offset + cnt_t]      # (d, 3)
            fg = fe_sorted[offset : offset + cnt_t]     # (d,)
            idx_i, idx_j = torch.triu_indices(cnt_t, cnt_t, offset=1, device=R.device)
            cos_th = (ug[idx_i] * ug[idx_j]).sum(dim=-1)
            ang = (cos_th - SW_COS_THETA0).pow(2)
            term = SW_EPS * SW_LAMBDA * fg[idx_i] * fg[idx_j] * ang
            bi = c_val // n_atoms
            e3_total[bi] = e3_total[bi] + term.sum()
        offset += cnt_t

    return E + e3_total


def stillinger_weber_efs(
    R: torch.Tensor,
    cell: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact ``(E, F, stress)`` for Stillinger-Weber Silicon via autograd."""
    return energy_force_stress(stillinger_weber_energy, R, cell, create_graph=False)


def diamond_silicon_unit_cell(a0: float = SI_A0, *, dtype: torch.dtype = torch.float64) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return conventional 8-atom diamond-cubic Silicon cell ``(R, cell, z)``."""
    basis = torch.tensor(
        [
            [0.00, 0.00, 0.00],
            [0.00, 0.50, 0.50],
            [0.50, 0.00, 0.50],
            [0.50, 0.50, 0.00],
            [0.25, 0.25, 0.25],
            [0.25, 0.75, 0.75],
            [0.75, 0.25, 0.75],
            [0.75, 0.75, 0.25],
        ],
        dtype=dtype,
    )
    cell = torch.eye(3, dtype=dtype) * a0
    R = basis * a0
    z = torch.full((8,), 14, dtype=torch.long)
    return R, cell, z


def _make_supercell(
    R0: torch.Tensor,
    cell0: torch.Tensor,
    z0: torch.Tensor,
    reps: tuple[int, int, int] = (2, 2, 2),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rx, ry, rz = reps
    shifts = torch.stack(
        torch.meshgrid(
            torch.arange(rx, dtype=R0.dtype),
            torch.arange(ry, dtype=R0.dtype),
            torch.arange(rz, dtype=R0.dtype),
            indexing="ij",
        ),
        dim=-1,
    ).reshape(-1, 3)
    cart_shifts = torch.matmul(shifts, cell0)  # (K, 3)
    R_sup = (R0.unsqueeze(0) + cart_shifts.unsqueeze(1)).reshape(-1, 3)
    cell_sup = cell0 * torch.tensor([rx, ry, rz], dtype=cell0.dtype).view(3, 1)
    z_sup = z0.repeat(shifts.shape[0])
    return R_sup, cell_sup, z_sup


def _sample_sw_configs(
    n_samples: int,
    rng: np.random.Generator,
    *,
    strain_std: float,
    shear_std: float,
    disp_std: float,
    unimodular_shear: bool = False,
    supercell: tuple[int, int, int] = (1, 1, 1),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate deterministic strained/rattled SW-Si configurations with exact float64 E, F, stress."""
    R0, cell0, z0 = diamond_silicon_unit_cell(dtype=torch.float64)
    if supercell != (1, 1, 1):
        R0, cell0, z0 = _make_supercell(R0, cell0, z0, supercell)
    n_atoms = R0.shape[0]
    frac0 = torch.matmul(R0, torch.linalg.inv(cell0))

    U_gl = torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    R_list: list[torch.Tensor] = []
    L_list: list[torch.Tensor] = []
    for _ in range(n_samples):
        # Homogeneous symmetric strain tensor: diagonal (volumetric/uniaxial) + off-diagonal (triclinic shear)
        diag = rng.normal(0.0, strain_std, size=3)
        off = rng.normal(0.0, shear_std, size=3)
        eps = np.array(
            [
                [diag[0], off[0], off[1]],
                [off[0], diag[1], off[2]],
                [off[1], off[2], diag[2]],
            ],
            dtype=np.float64,
        )
        deform = torch.from_numpy(np.eye(3) + np.clip(eps, -0.07, 0.07))
        cell_i = torch.matmul(cell0, deform)
        disp = torch.from_numpy(rng.normal(0.0, disp_std, size=(n_atoms, 3)).astype(np.float64))
        R_i = torch.matmul(frac0, cell_i) + disp
        if unimodular_shear:
            # Exact GL_3(Z) lattice description change (same physical crystal!)
            cell_i = torch.matmul(U_gl, cell_i)
        R_list.append(R_i)
        L_list.append(cell_i)

    R_all = torch.stack(R_list, dim=0)
    L_all = torch.stack(L_list, dim=0)

    # Evaluate exact ground truth in small chunks to bound memory on 64-atom supercells
    E_chunks, F_chunks, S_chunks = [], [], []
    chunk = 8 if n_atoms >= 32 else 16
    for s in range(0, n_samples, chunk):
        e = min(n_samples, s + chunk)
        Ec, Fc, Sc = stillinger_weber_efs(R_all[s:e], L_all[s:e])
        E_chunks.append(Ec.detach())
        F_chunks.append(Fc.detach())
        S_chunks.append(Sc.detach())

    return (
        R_all.to(torch.float32),
        L_all.to(torch.float32),
        torch.cat(E_chunks, dim=0).to(torch.float32),
        torch.cat(F_chunks, dim=0).to(torch.float32),
        torch.cat(S_chunks, dim=0).to(torch.float32),
    )


def generate_sw_si_dataset(
    *,
    n_train: int = 120,
    n_test: int = 40,
    n_shear_ood: int = 32,
    n_supercell_ood: int = 8,
    split_seed: int = 2026,
) -> dict[str, Any]:
    """Build deterministic frozen SW-Si dataset including triclinic shear & 2x2x2 supercell OOD."""
    rng = np.random.default_rng(split_seed)
    _R0, _L0, z_unit = diamond_silicon_unit_cell(dtype=torch.float64)
    z_sup = z_unit.repeat(8)

    R_tr, L_tr, E_tr, F_tr, S_tr = _sample_sw_configs(
        n_train, rng, strain_std=0.025, shear_std=0.015, disp_std=0.08
    )
    R_te, L_te, E_te, F_te, S_te = _sample_sw_configs(
        n_test, rng, strain_std=0.025, shear_std=0.015, disp_std=0.08
    )
    # OOD 1: Stronger triclinic shear + GL_3(Z) unimodular cell description change
    R_sh, L_sh, E_sh, F_sh, S_sh = _sample_sw_configs(
        n_shear_ood, rng, strain_std=0.035, shear_std=0.035, disp_std=0.09, unimodular_shear=True
    )
    # OOD 2: 2x2x2 supercell (64 atoms)
    R_sp, L_sp, E_sp, F_sp, S_sp = _sample_sw_configs(
        n_supercell_ood, rng, strain_std=0.025, shear_std=0.015, disp_std=0.08, supercell=(2, 2, 2)
    )

    e_per_atom_tr = E_tr / float(z_unit.shape[0])
    e_mean = float(e_per_atom_tr.mean().item())
    e_std = float(e_per_atom_tr.std().item()) + 1e-8

    return {
        "source": "Stillinger-Weber (1985) Silicon — empirical potential (NOT DFT)",
        "z_unit": z_unit,
        "z_supercell": z_sup,
        "e_mean_per_atom": e_mean,
        "e_std_per_atom": e_std,
        "train": (R_tr, L_tr, E_tr, F_tr, S_tr),
        "test": (R_te, L_te, E_te, F_te, S_te),
        "shear_gl3z_ood": (R_sh, L_sh, E_sh, F_sh, S_sh),
        "supercell_2x2x2_ood": (R_sp, L_sp, E_sp, F_sp, S_sp),
    }


def load_external_crystal_npz(
    path: str | Path,
    *,
    n_train: int,
    n_test: int,
    split_seed: int = 2026,
) -> dict[str, Any]:
    """Optional offline loader for user-supplied crystal ``.npz`` files (no auto-download).

    Expected keys: ``R (M, N, 3)``, ``cell (M, 3, 3)``, ``z (N,)``, ``E (M,)``,
    ``F (M, N, 3)``, and optional ``stress (M, 3, 3)``.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"External crystal dataset not found: {p}")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    data = np.load(p)
    required = {"R", "cell", "z", "E", "F"}
    missing = required - set(data.files)
    if missing:
        raise ValueError(f"External crystal .npz missing required keys: {sorted(missing)}")

    R = data["R"].astype(np.float32)
    cell = data["cell"].astype(np.float32)
    z = torch.from_numpy(data["z"].astype(np.int64))
    E = data["E"].astype(np.float32).reshape(-1)
    F = data["F"].astype(np.float32)
    stress = data["stress"].astype(np.float32) if "stress" in data.files else np.zeros_like(cell)

    if len(R) < n_train + n_test:
        raise ValueError(f"Dataset has {len(R)} frames, fewer than n_train+n_test={n_train + n_test}.")
    rng = np.random.default_rng(split_seed)
    idx = rng.choice(len(R), size=n_train + n_test, replace=False)
    tr_idx, te_idx = idx[:n_train], idx[n_train:]

    n_atoms = float(len(z))
    e_per_atom_tr = E[tr_idx] / n_atoms
    e_mean = float(e_per_atom_tr.mean())
    e_std = float(e_per_atom_tr.std()) + 1e-8

    return {
        "source": f"External crystal .npz ({p.name}, sha256={sha[:12]}...)",
        "sha256": sha,
        "z_unit": z,
        "e_mean_per_atom": e_mean,
        "e_std_per_atom": e_std,
        "has_stress": "stress" in data.files,
        "train": (
            torch.from_numpy(R[tr_idx]),
            torch.from_numpy(cell[tr_idx]),
            torch.from_numpy(E[tr_idx]),
            torch.from_numpy(F[tr_idx]),
            torch.from_numpy(stress[tr_idx]),
        ),
        "test": (
            torch.from_numpy(R[te_idx]),
            torch.from_numpy(cell[te_idx]),
            torch.from_numpy(E[te_idx]),
            torch.from_numpy(F[te_idx]),
            torch.from_numpy(stress[te_idx]),
        ),
    }
