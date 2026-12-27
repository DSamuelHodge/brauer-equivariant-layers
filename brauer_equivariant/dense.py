"""Explicit dense matrix builders for E_beta, F_beta, H_alpha, and E_pi.

Implements Appendix A (Definitions A.1, A.2, A.3) and Appendix E (Theorem E.2)
of Pearce-Crump (2023), arXiv:2304.14165.

Used as an exact mathematical reference to verify Algorithm 1 (MatrixMult),
test functoriality, and benchmark naive O(n^{l+k}) multiplication against
the factorized Kronecker/diagram algorithm.
"""

from __future__ import annotations

import torch

from .diagrams import Group, PartitionDiagram
from .groups import levi_civita_indices, symplectic_form


def build_partition_matrix(
    diagram: PartitionDiagram,
    n: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Build the dense matrix E_pi (for S_n) or E_beta (for O(n) / SO(n)).

    Shape returned: (n**l, n**k), using row-major ordering of tuples in [n]^l and [n]^k.
    """
    k, l = diagram.k, diagram.l
    out_dim = n**l
    in_dim = n**k
    total_verts = l + k

    if total_verts == 0:
        return torch.ones(1, 1, device=device, dtype=dtype)

    num_blocks = diagram.num_blocks
    # Map each vertex to its block index [0, num_blocks).
    vert_to_block = [0] * total_verts
    for b_idx, block in enumerate(diagram.blocks):
        for v in block:
            vert_to_block[v] = b_idx

    # Enumerate all assignments of values in [0, n) to blocks: n**num_blocks entries.
    # This constructs E_pi directly without looping over all n**(l+k) pairs.
    block_vals = torch.cartesian_prod(*([torch.arange(n, device=device)] * num_blocks))
    if num_blocks == 1:
        block_vals = block_vals.unsqueeze(1)  # shape (n, 1)

    row_idx = torch.zeros(block_vals.shape[0], dtype=torch.long, device=device)
    for v in range(l):
        row_idx = row_idx * n + block_vals[:, vert_to_block[v]]

    col_idx = torch.zeros(block_vals.shape[0], dtype=torch.long, device=device)
    for v in range(l, l + k):
        col_idx = col_idx * n + block_vals[:, vert_to_block[v]]

    mat = torch.zeros(out_dim, in_dim, device=device, dtype=dtype)
    mat[row_idx, col_idx] = 1.0
    return mat


def build_symplectic_matrix(
    diagram: PartitionDiagram,
    n: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
    signed_cap: bool = False,
) -> torch.Tensor:
    """Build the dense matrix F_beta in Hom_{Sp(n)}((R^n)^{⊗k}, (R^n)^{⊗l}).

    Uses canonical left-to-right ordering r_p < u_p within each same-row pair.

    Args:
        diagram: A (k, l)-Brauer diagram.
        n: Even integer >= 2.
        device: Target PyTorch device.
        dtype: Target dtype.
        signed_cap: If False (default), uses epsilon_{r_p, u_p} with r_p < u_p for
            both top and bottom same-row pairs, matching Definition A.2 literally.
            If True, negates bottom-row caps (i.e. uses epsilon_{u_p, r_p} =
            -epsilon_{r_p, u_p}), which yields the strict signed Brauer category
            functor X: B(-n) -> C(Sp(n)) where loop = -n and snake = +I.
    """
    if not diagram.is_brauer:
        raise ValueError(f"Sp(n) requires a Brauer diagram, got {diagram}.")
    if n < 2 or n % 2 != 0:
        raise ValueError(f"Sp(n) requires even n >= 2, got n={n}.")

    k, l = diagram.k, diagram.l
    out_dim = n**l
    in_dim = n**k
    if l + k == 0:
        return torch.ones(1, 1, device=device, dtype=dtype)

    eps = symplectic_form(n, device=device, dtype=dtype)
    # Build full tensor T of shape (n,) * (l + k) using product over pairs.
    full = torch.ones((n,) * (l + k), device=device, dtype=dtype)
    for r, u in diagram.blocks:  # r < u guaranteed by canonical storage
        same_top = r < l and u < l
        same_bot = r >= l and u >= l
        if same_top:
            pair_mat = eps
        elif same_bot:
            pair_mat = -eps if signed_cap else eps
        else:
            pair_mat = torch.eye(n, device=device, dtype=dtype)

        shape = [1] * (l + k)
        shape[r] = n
        shape[u] = n
        full = full * pair_mat.reshape(shape)

    return full.reshape(out_dim, in_dim)


def build_grood_matrix(
    diagram: PartitionDiagram,
    n: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Build the dense matrix H_alpha in Hom_{SO(n)}((R^n)^{⊗k}, (R^n)^{⊗l}).

    Implements Definition A.3 eq. (SO(n)Halpha).
    """
    if not diagram.is_grood(n):
        raise ValueError(f"Expected an (l+k)\\{n}-diagram, got {diagram}.")

    k, l = diagram.k, diagram.l
    out_dim = n**l
    in_dim = n**k

    top_free = diagram.free_top_vertices()
    bot_free = diagram.free_bottom_vertices()
    s = len(top_free)
    pairs = [b for b in diagram.blocks if len(b) == 2]

    # Build pair factor tensor on (n,)*(l+k)
    pair_tensor = torch.ones((n,) * (l + k), device=device, dtype=dtype)
    if pairs:
        eye = torch.eye(n, device=device, dtype=dtype)
        for r, u in pairs:
            shape = [1] * (l + k)
            shape[r] = n
            shape[u] = n
            pair_tensor = pair_tensor * eye.reshape(shape)

    # Build Levi-Civita factor on the n free vertices ordered (top_free..., bot_free...)
    t_flat, b_flat, signs = levi_civita_indices(n, s, device=device, dtype=dtype)
    free_order = list(top_free) + list(bot_free)

    # Construct dense Levi-Civita tensor of shape (n,)*n
    # Decode each permutation index directly from t_flat and b_flat
    chi_dense = torch.zeros((n,) * n, device=device, dtype=dtype)
    perms_list = []
    tmp = t_flat
    t_digits = []
    for _ in range(s):
        t_digits.append(tmp % n)
        tmp = tmp // n
    perms_list.extend(reversed(t_digits))
    tmp = b_flat
    b_digits = []
    for _ in range(n - s):
        b_digits.append(tmp % n)
        tmp = tmp // n
    perms_list.extend(reversed(b_digits))
    chi_dense[tuple(perms_list)] = signs

    # Permute/broadcast chi_dense into the full (l+k) tensor axes
    # Start with shape (n,)*n + (1,)*(l+k-n), then permute to place free_order
    # at its target axes and remaining paired axes as size 1.
    full_axes = free_order + [v for v in range(l + k) if v not in free_order]
    inv_axes = [0] * (l + k)
    for pos, v in enumerate(full_axes):
        inv_axes[v] = pos

    chi_full = chi_dense.reshape((n,) * n + (1,) * (l + k - n)).permute(*inv_axes)
    return (pair_tensor * chi_full).reshape(out_dim, in_dim)


def build_equivariant_matrix(
    group: str | Group,
    diagram: PartitionDiagram,
    n: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
    signed_cap: bool = False,
) -> torch.Tensor:
    """Dispatch to the dense spanning/basis matrix builder for ``group``."""
    g = Group.parse(group)
    if not diagram.is_valid_for(g, n=n):
        raise ValueError(f"Diagram {diagram} is not valid for group {g.value} (n={n}).")
    if g == Group.O:
        return build_partition_matrix(diagram, n, device=device, dtype=dtype)
    if g == Group.SP:
        return build_symplectic_matrix(
            diagram, n, device=device, dtype=dtype, signed_cap=signed_cap
        )
    if g == Group.SO:
        if diagram.is_brauer:
            return build_partition_matrix(diagram, n, device=device, dtype=dtype)
        return build_grood_matrix(diagram, n, device=device, dtype=dtype)
    if g == Group.SN:
        return build_partition_matrix(diagram, n, device=device, dtype=dtype)
    raise ValueError(f"Unsupported group: {group}")


def naive_matrix_mult(
    group: str | Group,
    diagram: PartitionDiagram,
    v: torch.Tensor,
    n: int,
    signed_cap: bool = False,
) -> torch.Tensor:
    """Multiply ``v`` by the explicit dense matrix of ``diagram`` (O(n^{l+k}) baseline).

    Accepts ``v`` of shape ``prefix + (n,) * k`` and returns ``prefix + (n,) * l``.
    """
    k, l = diagram.k, diagram.l
    prefix_shape = v.shape[: v.ndim - k]
    mat = build_equivariant_matrix(
        group, diagram, n, device=v.device, dtype=v.dtype, signed_cap=signed_cap
    )
    v_flat = v.reshape(-1, n**k)
    out_flat = v_flat @ mat.T
    return out_flat.reshape(prefix_shape + (n,) * l)
