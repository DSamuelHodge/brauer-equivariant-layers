"""Classical group utilities: symplectic form, Levi-Civita table, random samplers,
and tensor power group actions rho_k(g).
"""

from __future__ import annotations

from functools import lru_cache
from itertools import permutations

import torch

from .diagrams import Group


def symplectic_form(
    n: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Return the n x n symplectic form matrix Omega in the basis (1, 1', ..., m, m').

    Matches Appendix A eqs. (epsilondef1)-(epsilondef2):
        epsilon_{2p, 2p+1} = +1,  epsilon_{2p+1, 2p} = -1,  0 otherwise.
    """
    if n < 2 or n % 2 != 0:
        raise ValueError(f"Sp(n) requires even n >= 2, got n={n}.")
    eps = torch.zeros(n, n, device=device, dtype=dtype)
    idx = torch.arange(0, n, 2, device=device)
    eps[idx, idx + 1] = 1.0
    eps[idx + 1, idx] = -1.0
    return eps


def _perm_sign(perm: tuple[int, ...]) -> int:
    """Compute sign (+1 or -1) of a permutation via inversion count."""
    inv = 0
    m = len(perm)
    for i in range(m):
        for j in range(i + 1, m):
            if perm[i] > perm[j]:
                inv += 1
    return 1 if inv % 2 == 0 else -1


@lru_cache(maxsize=16)
def _levi_civita_table_cpu(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached (perms [n!, n] long, signs [n!] float64) on CPU."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}.")
    if n > 9:
        raise ValueError(
            f"Materializing all n!={__import__('math').factorial(n)} permutations for n={n} "
            "is infeasible; use n <= 9."
        )
    all_perms = list(permutations(range(n)))
    signs = [_perm_sign(p) for p in all_perms]
    return (
        torch.tensor(all_perms, dtype=torch.long),
        torch.tensor(signs, dtype=torch.float64),
    )


def levi_civita_indices(
    n: int,
    s: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (t_flat, b_flat, signs) for the SO(n) chi operator with s top free vertices.

    Each entry corresponds to one of the n! permutations (t_1,...,t_s, b_1,...,b_{n-s})
    of {0, ..., n-1}.
    """
    perms, signs = _levi_civita_table_cpu(n)
    n_minus_s = n - s

    t_flat = torch.zeros(perms.shape[0], dtype=torch.long)
    for r in range(s):
        t_flat = t_flat * n + perms[:, r]

    b_flat = torch.zeros(perms.shape[0], dtype=torch.long)
    for r in range(n_minus_s):
        b_flat = b_flat * n + perms[:, s + r]

    return (
        t_flat.to(device=device),
        b_flat.to(device=device),
        signs.to(device=device, dtype=dtype),
    )


def sample_group_element(
    group: str | Group,
    n: int,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
    with_det: int | None = None,
) -> torch.Tensor:
    """Sample a random matrix g in G (Haar-like for O/SO/S_n, nontrivial for Sp(2m)).

    Args:
        group: One of O, Sp, SO, Sn.
        n: Matrix dimension (must be even >= 2 for Sp).
        generator: Optional PyTorch random generator.
        device: Target device.
        dtype: Target floating-point dtype.
        with_det: For O(n), optionally force det(g) == +1 or -1.
    """
    g_type = Group.parse(group)

    if g_type in (Group.O, Group.SO):
        a = torch.randn(n, n, generator=generator, device=device, dtype=dtype)
        q, r = torch.linalg.qr(a)
        # Fix diagonal sign of R to make Q Haar-distributed on O(n).
        diag_sign = torch.sign(torch.diag(r))
        diag_sign[diag_sign == 0] = 1.0
        q = q * diag_sign.unsqueeze(0)
        det = torch.linalg.det(q)
        target_det = 1 if g_type == Group.SO else with_det
        if target_det is not None:
            if (target_det > 0 and det < 0) or (target_det < 0 and det > 0):
                q[:, 0] = -q[:, 0]
        return q

    if g_type == Group.SP:
        omega = symplectic_form(n, device=device, dtype=dtype)
        # Generate a generic element of Sp(2m) via product of two exponentials of
        # Hamiltonian matrices A = Omega @ S with S symmetric.
        g = torch.eye(n, device=device, dtype=dtype)
        for _ in range(2):
            raw = torch.randn(n, n, generator=generator, device=device, dtype=dtype) * 0.5
            sym = 0.5 * (raw + raw.T)
            ham = omega @ sym
            g = torch.linalg.matrix_exp(ham) @ g
        return g

    if g_type == Group.SN:
        perm = torch.randperm(n, generator=generator, device=device)
        p = torch.zeros(n, n, device=device, dtype=dtype)
        p[perm, torch.arange(n, device=device)] = 1.0
        return p

    raise ValueError(f"Unsupported group: {group}")


def apply_group_action(g: torch.Tensor, v: torch.Tensor, k: int) -> torch.Tensor:
    """Apply rho_k(g) = g^{⊗k} to the trailing k tensor axes of ``v``.

    If ``v`` has shape ``prefix + (n,) * k``, applies ``g`` to each of the last
    ``k`` axes independently (leaving any batch/channel prefix untouched).
    """
    if k == 0:
        return v
    out = v
    prefix_ndim = v.ndim - k
    for i in range(k):
        axis = prefix_ndim + i
        # Move target axis to end, matmul with g.T, move back
        out = torch.tensordot(out, g, dims=([axis], [1]))
        # tensordot places the new output dim at the end; move it back to `axis`
        if axis != out.ndim - 1:
            perm = list(range(out.ndim - 1))
            perm.insert(axis, out.ndim - 1)
            out = out.permute(*perm)
    return out
