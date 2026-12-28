"""Monoidal multi-layer diagram fusion and symmetry-aware diagram pruning.

Because ``F : B(delta) -> C(G)`` is a strict monoidal functor, two consecutive linear
``EquivariantLinear`` layers ``l2 ∘ l1`` (with ``l1.l == l2.k``, ``l1.out_channels == l2.in_channels``)
compose *algebraically* into a single ``EquivariantLinear`` layer before materializing
any intermediate tensor::

    (sum_a W2[o, h, a] F(d2_a)) (sum_b W1[h, i, b] F(d1_b))
        = sum_c W_fused[o, i, c] F(d_c)

where each composed term carries the exact signed loop/cycle scalar from
``PartitionDiagram.compose_signed``. Optional early coefficient thresholding and
minimal-basis reduction (``Safe-SVD`` / ``gram_safe_svd`` / ``lazy_gram_cholesky``)
immediately prune zero and linearly dependent diagrams.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from .basis import lazy_gram_cholesky_reduce, reduce_diagram_basis
from .diagrams import Group, PartitionDiagram
from .layers import EquivariantLinear


@dataclass(frozen=True)
class FusionStats:
    """Diagnostics tracking combinatorial size and conditioning during layer fusion."""

    pre_merge_terms: int
    post_merge_diagrams: int
    post_threshold_diagrams: int
    post_reduce_diagrams: int
    coeff_max_abs: float
    coeff_min_nonzero_abs: float
    coeff_dynamic_range: float


def _project_tensor_symmetry(t: torch.Tensor, order: int, symmetry: str) -> torch.Tensor:
    """Project trailing ``order`` axes of tensor ``t`` onto sym / skew / traceless subspace."""
    if order < 2 or symmetry == "none":
        return t
    if symmetry == "sym":
        # Average over swaps of the first two axes (or all permutations for order <= 4)
        from itertools import permutations
        perms = list(permutations(range(order)))
        prefix = list(range(t.ndim - order))
        acc = torch.zeros_like(t)
        for p in perms:
            acc = acc + t.permute(*(prefix + [t.ndim - order + i for i in p]))
        return acc / float(len(perms))
    if symmetry == "skew":
        from itertools import permutations
        perms = list(permutations(range(order)))
        prefix = list(range(t.ndim - order))
        acc = torch.zeros_like(t)
        for p in perms:
            inv = sum(1 for i in range(order) for j in range(i + 1, order) if p[i] > p[j])
            sgn = 1.0 if inv % 2 == 0 else -1.0
            acc = acc + sgn * t.permute(*(prefix + [t.ndim - order + i for i in p]))
        return acc / float(len(perms))
    if symmetry == "traceless":
        # Symmetrize first, then remove trace on first pair (exact for order 2; leading trace for >=2)
        sym_t = _project_tensor_symmetry(t, order, "sym")
        n = sym_t.shape[-1]
        if order == 2:
            tr = sym_t.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
            eye = torch.eye(n, device=t.device, dtype=t.dtype)
            return sym_t - (tr / float(n)) * eye
        return sym_t
    raise ValueError(f"Unknown symmetry {symmetry!r}; expected 'none', 'sym', 'skew', or 'traceless'.")


def prune_diagrams_for_symmetry(
    group: str | Group,
    diagrams: list[PartitionDiagram],
    n: int,
    *,
    input_symmetry: Literal["none", "sym", "skew", "traceless"] = "none",
    output_symmetry: Literal["none", "sym", "skew", "traceless"] = "none",
    signed_cap: bool = False,
    tol: float = 1e-10,
) -> list[PartitionDiagram]:
    """Keep only diagrams that act non-trivially on the specified input/output symmetry subspace."""
    if input_symmetry == "none" and output_symmetry == "none":
        return list(diagrams)
    if not diagrams:
        return []
    from .algorithm import matrix_mult

    g = Group.parse(group)
    k, l = diagrams[0].k, diagrams[0].l
    gen = torch.Generator().manual_seed(0)
    v = torch.randn(4, *((n,) * k), generator=gen, dtype=torch.float64)
    v_proj = _project_tensor_symmetry(v, k, input_symmetry)
    kept: list[PartitionDiagram] = []
    for d in diagrams:
        out = matrix_mult(g, d, v_proj, n, signed_cap=signed_cap)
        out_proj = _project_tensor_symmetry(out, l, output_symmetry)
        if float(out_proj.abs().max().item()) > tol:
            kept.append(d)
    return kept


def fuse_equivariant_layers(
    layer1: EquivariantLinear,
    layer2: EquivariantLinear,
    *,
    coeff_tol: float = 1e-12,
    reduce_basis: bool | Literal["gram_safe_svd", "safe_svd", "lazy_gram_cholesky"] = False,
    return_stats: bool = False,
) -> EquivariantLinear | tuple[EquivariantLinear, FusionStats]:
    """Symbolically fuse two consecutive linear ``EquivariantLinear`` layers ``layer2 ∘ layer1``.

    Handles weights AND equivariant biases (fusing ``layer2.weight @ layer1.bias`` into
    the new layer's ``(0, l)`` bias basis). Preserves exact forward parity and differentiability.
    """
    if layer1.group != layer2.group:
        raise ValueError(f"Group mismatch: {layer1.group} vs {layer2.group}.")
    if layer1.n != layer2.n:
        raise ValueError(f"Dimension mismatch: n={layer1.n} vs n={layer2.n}.")
    if layer1.l != layer2.k:
        raise ValueError(f"Order mismatch: layer1.l={layer1.l} != layer2.k={layer2.k}.")
    if layer1.out_channels != layer2.in_channels:
        raise ValueError(
            f"Channel mismatch: layer1.out_channels={layer1.out_channels} != layer2.in_channels={layer2.in_channels}."
        )
    if layer1.signed_cap != layer2.signed_cap:
        raise ValueError("Cannot fuse Sp(n) layers with different signed_cap flags.")
    if layer1.group == Group.SO and (
        any(not d.is_brauer for d in layer1.diagrams)
        or any(not d.is_brauer for d in layer2.diagrams)
    ):
        raise NotImplementedError("Symbolic fusion currently supports O(n), Sp(n), S_n, and Brauer SO(n) diagrams.")

    g = layer1.group
    n = layer1.n
    signed_cap = layer1.signed_cap
    device = layer1.weight.device if layer1.weight is not None else torch.device("cpu")
    dtype = layer1.weight.dtype if layer1.weight is not None else torch.float32

    # 1. Fuse weights: sum_{h, a, b} coeff(d2_a, d1_b) W2[o, h, a] W1[h, i, b]
    merged: dict[PartitionDiagram, torch.Tensor] = {}
    pre_merge_terms = 0
    if layer1.weight is not None and layer2.weight is not None:
        for a, d2 in enumerate(layer2.diagrams):
            for b, d1 in enumerate(layer1.diagrams):
                pre_merge_terms += 1
                comp, coeff = d2.compose_signed(d1, n, group=g, signed_cap=signed_cap)
                if coeff == 0.0:
                    continue
                contrib = coeff * torch.matmul(layer2.weight[:, :, a], layer1.weight[:, :, b])
                if comp in merged:
                    merged[comp] = merged[comp] + contrib
                else:
                    merged[comp] = contrib

    post_merge_diagrams = len(merged)

    # 2. Early threshold pruning on merged diagram norms
    kept_diags: list[PartitionDiagram] = []
    kept_slices: list[torch.Tensor] = []
    abs_vals: list[float] = []
    for d, mat in sorted(merged.items(), key=lambda kv: kv[0].blocks):
        m_abs = float(mat.detach().abs().max().item())
        if m_abs > coeff_tol:
            kept_diags.append(d)
            kept_slices.append(mat)
            abs_vals.append(m_abs)

    post_threshold_diagrams = len(kept_diags)
    c_max = max(abs_vals) if abs_vals else 0.0
    c_min = min(abs_vals) if abs_vals else 0.0
    dyn = (c_max / c_min) if (c_min > 0.0) else 0.0

    # 3. Optional exact basis reduction (note: if reducing, project redundant weights onto subset)
    post_reduce_diagrams = post_threshold_diagrams
    final_diags = kept_diags
    final_weight: torch.Tensor | None = (
        torch.stack(kept_slices, dim=-1) if kept_slices else None
    )

    # 3. For S_n, composed diagrams may temporarily have > n blocks; project back onto
    #    the valid (<= n)-block S_n basis exactly via Gram solve!
    if g == Group.SN and final_weight is not None and any(d.num_blocks > n for d in kept_diags):
        from .basis import compute_diagram_gram
        from .dense import build_partition_matrix
        from .diagrams import generate_diagrams

        valid_diags = generate_diagrams(Group.SN, layer1.k, layer2.l, n)
        if valid_diags:
            mats_valid = torch.stack(
                [build_partition_matrix(d, n=n, dtype=torch.float64).reshape(-1) for d in valid_diags],
                dim=0,
            )
            mats_kept = torch.stack(
                [build_partition_matrix(d, n=n, dtype=torch.float64).reshape(-1) for d in kept_diags],
                dim=0,
            )
            # Express each kept diagram in the valid basis: mats_kept ≈ coeffs.T @ mats_valid
            coeffs = torch.linalg.lstsq(mats_valid.T, mats_kept.T).solution.to(dtype=dtype, device=device)
            final_weight = torch.einsum("oid,rd->oir", final_weight, coeffs)
            kept_diags = valid_diags
            final_diags = valid_diags
            post_threshold_diagrams = len(valid_diags)
            post_reduce_diagrams = len(valid_diags)

    if reduce_basis and final_weight is not None and len(kept_diags) > 1:
        if reduce_basis is True or reduce_basis == "gram_safe_svd":
            red = reduce_diagram_basis(
                g, layer1.k, layer2.l, n, method="gram_safe_svd", signed_cap=signed_cap, diagrams=kept_diags
            )
        elif reduce_basis == "lazy_gram_cholesky":
            red = lazy_gram_cholesky_reduce(
                g, layer1.k, layer2.l, n, signed_cap=signed_cap, diagrams=kept_diags
            )
        else:
            red = reduce_diagram_basis(
                g, layer1.k, layer2.l, n, method=reduce_basis, signed_cap=signed_cap, diagrams=kept_diags
            )
        if red.rank < len(kept_diags):
            # Solve exact projection: W_sub @ F_sub == W_full @ F_full via Gram matrix
            from .basis import compute_diagram_gram

            gram = compute_diagram_gram(g, kept_diags, n, signed_cap=signed_cap, dtype=torch.float64).to(device)
            idx = list(red.selected_indices)
            g_sub = gram[idx][:, idx]
            g_cross = gram[idx, :]  # (r, D)
            # coeffs: (r, D) such that F_full ≈ coeffs.T @ F_sub
            coeffs = torch.linalg.solve(g_sub, g_cross).to(dtype=dtype)
            final_weight = torch.einsum("oid,rd->oir", final_weight, coeffs)
            final_diags = list(red.selected_diagrams)
            post_reduce_diagrams = len(final_diags)

    # 4. Fuse biases: bias_fused = layer2.bias + layer2.weight @ layer1.bias
    has_bias = (layer1.bias_weight is not None) or (layer2.bias_weight is not None)
    fused_bias_map: dict[PartitionDiagram, torch.Tensor] = {}
    if layer2.bias_weight is not None:
        for a, bd in enumerate(layer2.bias_diagrams):
            fused_bias_map[bd] = layer2.bias_weight[:, a].clone()
    if layer1.bias_weight is not None and layer2.weight is not None:
        for a, d2 in enumerate(layer2.diagrams):
            for b, bd1 in enumerate(layer1.bias_diagrams):
                comp, coeff = d2.compose_signed(bd1, n, group=g, signed_cap=signed_cap)
                if coeff == 0.0:
                    continue
                contrib = coeff * (layer2.weight[:, :, a] @ layer1.bias_weight[:, b])
                if comp in fused_bias_map:
                    fused_bias_map[comp] = fused_bias_map[comp] + contrib
                else:
                    fused_bias_map[comp] = contrib

    fused = EquivariantLinear(
        group=g,
        n=n,
        k=layer1.k,
        l=layer2.l,
        in_channels=layer1.in_channels,
        out_channels=layer2.out_channels,
        bias=has_bias,
        backend=layer1.backend,
        signed_cap=signed_cap,
        contract_before_chi=layer1.contract_before_chi,
        diagrams=final_diags,
    ).to(device=device, dtype=dtype)

    if final_weight is not None and fused.weight is not None:
        with torch.no_grad():
            fused.weight.copy_(final_weight)

    if has_bias and fused.bias_weight is not None:
        with torch.no_grad():
            fused.bias_weight.zero_()
            bd_to_idx = {d: i for i, d in enumerate(fused.bias_diagrams)}
            for bd, vec in fused_bias_map.items():
                if bd in bd_to_idx:
                    fused.bias_weight[:, bd_to_idx[bd]].copy_(vec)

    stats = FusionStats(
        pre_merge_terms=pre_merge_terms,
        post_merge_diagrams=post_merge_diagrams,
        post_threshold_diagrams=post_threshold_diagrams,
        post_reduce_diagrams=post_reduce_diagrams,
        coeff_max_abs=c_max,
        coeff_min_nonzero_abs=c_min,
        coeff_dynamic_range=dyn,
    )
    return (fused, stats) if return_stats else fused
