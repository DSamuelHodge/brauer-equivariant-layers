"""Core PyTorch implementation of Algorithm 1 (MATRIX-MULT) from Pearce-Crump (2023).

Implements:
- PERMUTE(v, sigma)                [eq. (18)]
- PLANAR-MULT(G, d_planar, v)      [Appendix B.1 (O), B.2 (Sp), B.3 (SO), Appendix E (S_n)]
- MATRIX-MULT(G, d_pi, v)          [Algorithm 1]
- CompiledDiagramPlan              [Pre-factored plan for fast repeated forward passes]
- matrix_mult_einsum               [Optional torch.einsum baseline for comparison]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import torch

from .diagrams import Group, PartitionDiagram
from .factor import PlanarFactorization, factor
from .groups import levi_civita_indices


def permute(v: torch.Tensor, sigma: Sequence[int], k: int | None = None) -> torch.Tensor:
    """Apply PERMUTE(v, sigma) from eq. (18) to the trailing ``k`` tensor axes of ``v``.

    Maps basis vector e_{i_0} ⊗ ... ⊗ e_{i_{k-1}} to e_{i_{sigma[0]}} ⊗ ... ⊗ e_{i_{sigma[k-1]}},
    which leaves any leading batch/channel prefix dimensions untouched.
    """
    m = len(sigma) if k is None else k
    if m != len(sigma):
        raise ValueError(f"Expected permutation length {m}, got {len(sigma)}.")
    if m <= 1 or tuple(sigma) == tuple(range(m)):
        return v
    prefix_ndim = v.ndim - m
    if prefix_ndim < 0:
        raise ValueError(f"Input tensor ndim ({v.ndim}) is smaller than k ({m}).")
    axes = list(range(prefix_ndim)) + [prefix_ndim + p for p in sigma]
    return v.permute(*axes)


def _contract_bottom_pair_ortho(w: torch.Tensor, dim1: int, dim2: int) -> torch.Tensor:
    """Contract two axes of ``w`` with delta_{i, j}: sum_j w[..., j, j, ...]."""
    # diagonal() appends the contracted index at the last axis, preserving order of all others.
    return w.diagonal(dim1=dim1, dim2=dim2).sum(dim=-1)


def _contract_bottom_pair_symp(
    w: torch.Tensor, dim1: int, dim2: int, sign: float = 1.0
) -> torch.Tensor:
    """Contract two axes of ``w`` with epsilon_{a, b} = sum_p (w_{2p, 2p+1} - w_{2p+1, 2p})."""
    if dim2 < dim1:
        dim1, dim2 = dim2, dim1
    n = w.shape[dim1]
    even_idx = slice(0, n, 2)
    odd_idx = slice(1, n, 2)

    sl_even_odd = [slice(None)] * w.ndim
    sl_even_odd[dim1] = even_idx
    sl_even_odd[dim2] = odd_idx

    sl_odd_even = [slice(None)] * w.ndim
    sl_odd_even[dim1] = odd_idx
    sl_odd_even[dim2] = even_idx

    pos = w[tuple(sl_even_odd)].diagonal(dim1=dim1, dim2=dim2).sum(dim=-1)
    neg = w[tuple(sl_odd_even)].diagonal(dim1=dim1, dim2=dim2).sum(dim=-1)
    res = pos - neg
    return -res if sign < 0 else res


def _prepend_top_pair_ortho(w: torch.Tensor, prefix_ndim: int, n: int) -> torch.Tensor:
    """Insert (sum_m e_m ⊗ e_m) at ``prefix_ndim`` without dense multiplication."""
    prefix_shape = w.shape[:prefix_ndim]
    trailing_shape = w.shape[prefix_ndim:]
    out = w.new_zeros(prefix_shape + (n, n) + trailing_shape)
    # diagonal() puts the diagonal index at the end: shape prefix + trailing + (n,)
    out.diagonal(dim1=prefix_ndim, dim2=prefix_ndim + 1).copy_(
        w.unsqueeze(-1).expand(prefix_shape + trailing_shape + (n,))
    )
    return out


def _prepend_top_pair_symp(w: torch.Tensor, prefix_ndim: int, n: int) -> torch.Tensor:
    """Insert (sum_{a,b} epsilon_{a,b} e_a ⊗ e_b) at ``prefix_ndim``."""
    prefix_shape = w.shape[:prefix_ndim]
    trailing_shape = w.shape[prefix_ndim:]
    m = n // 2
    out = w.new_zeros(prefix_shape + (n, n) + trailing_shape)
    expanded = w.unsqueeze(-1).expand(prefix_shape + trailing_shape + (m,))

    sl_eo = [slice(None)] * out.ndim
    sl_eo[prefix_ndim] = slice(0, n, 2)
    sl_eo[prefix_ndim + 1] = slice(1, n, 2)
    out[tuple(sl_eo)].diagonal(dim1=prefix_ndim, dim2=prefix_ndim + 1).copy_(expanded)

    sl_oe = [slice(None)] * out.ndim
    sl_oe[prefix_ndim] = slice(1, n, 2)
    sl_oe[prefix_ndim + 1] = slice(0, n, 2)
    out[tuple(sl_oe)].diagonal(dim1=prefix_ndim, dim2=prefix_ndim + 1).copy_(-expanded)
    return out


def _contract_bottom_block_sn(w: torch.Tensor, block_size: int, n: int) -> torch.Tensor:
    """Contract the trailing ``block_size`` axes of ``w`` along their diagonal."""
    if block_size == 1:
        return w.sum(dim=-1)
    idx = torch.arange(n, device=w.device)
    diag = w[(Ellipsis,) + (idx,) * block_size]
    return diag.sum(dim=-1)


def _transfer_sn(
    w: torch.Tensor,
    prefix_ndim: int,
    through_blocks: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...],
    n: int,
) -> torch.Tensor:
    """Apply the S_n transfer operation for planar through-blocks D_1, ..., D_d.

    Maps shape ``prefix + (n,)*sum(|D_i^L|)`` to ``prefix + (n,)*sum(|D_i^U|)``.
    When every |D_i^L| == |D_i^U| == 1, this is strictly the identity map.
    """
    d = len(through_blocks)
    if d == 0:
        return w

    lower_sizes = [len(dl) for _, dl in through_blocks]
    upper_sizes = [len(du) for du, _ in through_blocks]
    if all(m == 1 for m in lower_sizes) and all(m == 1 for m in upper_sizes):
        return w

    prefix_shape = w.shape[:prefix_ndim]

    # Step 2a: extract multi-diagonals along each D_i^L -> shape prefix + (n,)*d
    if all(m == 1 for m in lower_sizes):
        core = w
    else:
        base_idx = torch.arange(n, device=w.device)
        idx_per_block = []
        for i in range(d):
            shape = [1] * d
            shape[i] = n
            idx_per_block.append(base_idx.reshape(shape))
        gather_idx: list[torch.Tensor] = []
        for i, m in enumerate(lower_sizes):
            gather_idx.extend([idx_per_block[i]] * m)
        core = w[(Ellipsis,) + tuple(gather_idx)]

    # Step 2b: embed core along multi-diagonals of each D_i^U
    if all(m == 1 for m in upper_sizes):
        return core

    total_u = sum(upper_sizes)
    out = core.new_zeros(prefix_shape + (n,) * total_u)
    base_idx = torch.arange(n, device=w.device)
    scatter_idx: list[torch.Tensor] = []
    for i, m in enumerate(upper_sizes):
        shape = [1] * d
        shape[i] = n
        idx_i = base_idx.reshape(shape)
        scatter_idx.extend([idx_i] * m)
    out[(Ellipsis,) + tuple(scatter_idx)] = core
    return out


def _prepend_top_block_sn(
    w: torch.Tensor, prefix_ndim: int, block_size: int, n: int
) -> torch.Tensor:
    """Prepend a top-row block T_i of size ``block_size`` at ``prefix_ndim``."""
    prefix_shape = w.shape[:prefix_ndim]
    trailing_shape = w.shape[prefix_ndim:]
    if block_size == 1:
        return w.unsqueeze(prefix_ndim).expand(prefix_shape + (n,) + trailing_shape)

    # Put the new diagonal axes at the trailing end to avoid PyTorch advanced-index
    # reordering when slices surround fancy indices, then permute to prefix_ndim.
    out = w.new_zeros(prefix_shape + trailing_shape + (n,) * block_size)
    idx = torch.arange(n, device=w.device)
    out[(Ellipsis,) + (idx,) * block_size] = w.unsqueeze(-1).expand(
        prefix_shape + trailing_shape + (n,)
    )
    trailing_ndim = len(trailing_shape)
    perm = (
        list(range(prefix_ndim))
        + list(range(prefix_ndim + trailing_ndim, prefix_ndim + trailing_ndim + block_size))
        + list(range(prefix_ndim, prefix_ndim + trailing_ndim))
    )
    return out.permute(*perm)


def _apply_chi(
    v: torch.Tensor,
    prefix_ndim: int,
    n: int,
    s: int,
    lead_axes_count: int,
    t_flat: torch.Tensor | None = None,
    b_flat: torch.Tensor | None = None,
    signs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply the SO(n) free-vertex operator chi to the trailing (n - s) axes of ``v``.

    Input shape:  ``prefix + (n,)*lead_axes_count + (n,)*(n - s)``
    Output shape: ``prefix + (n,)*lead_axes_count + (n,)*s``

    Performs exactly ``n^{lead_axes_count} * n!`` multiplications by iterating only
    over the n! non-zero permutations in chi.
    """
    if t_flat is None or b_flat is None or signs is None:
        t_flat, b_flat, signs = levi_civita_indices(n, s, device=v.device, dtype=v.dtype)
    else:
        if t_flat.device != v.device:
            t_flat = t_flat.to(device=v.device)
            b_flat = b_flat.to(device=v.device)
        if signs.device != v.device or signs.dtype != v.dtype:
            signs = signs.to(device=v.device, dtype=v.dtype)

    prefix_shape = v.shape[:prefix_ndim]
    lead_shape = (n,) * lead_axes_count
    n_minus_s = n - s
    v_flat = v.reshape(-1, n**n_minus_s)
    M = v_flat.shape[0]

    if s == 0:
        # Output has 0 free top vertices: pure contraction sum over n! permutations.
        gathered = v_flat[:, b_flat] * signs
        out_flat = gathered.sum(dim=1, keepdim=True)
    elif n_minus_s == 0:
        # Input has 0 free bottom vertices: scatter Levi-Civita tensor scaled by v.
        gathered = v_flat * signs  # broadcasts (M, 1) * (n!,) -> (M, n!)
        out_flat = v_flat.new_zeros(M, n**s)
        out_flat = out_flat.index_add(1, t_flat, gathered)
    else:
        gathered = v_flat[:, b_flat] * signs
        out_flat = v_flat.new_zeros(M, n**s)
        out_flat = out_flat.index_add(1, t_flat, gathered)

    return out_flat.reshape(prefix_shape + lead_shape + (n,) * s)


def estimate_so_flops(n: int, b: int, d: int, s: int) -> tuple[int, int]:
    """Return (paper_chi_first_muls, opt_b_first_muls) for an SO(n) (l+k)\\n-diagram."""
    import math

    n_fact = math.factorial(n)
    # Paper order: chi first, then B_b ... B_1
    chi_first = (n ** (2 * b + d)) * n_fact + sum(
        n ** (d + s + 2 * i - 1) for i in range(1, b + 1)
    )
    # Commuted order: B_b ... B_1 first, then chi
    b_first = sum(
        n ** (d + (n - s) + 2 * i - 1) for i in range(1, b + 1)
    ) + (n**d) * n_fact
    return chi_first, b_first


def _should_contract_before_chi(
    n: int, b: int, d: int, s: int, contract_before_chi: bool | Literal["auto"]
) -> bool:
    if b == 0:
        return False
    if contract_before_chi == "auto":
        chi_first, b_first = estimate_so_flops(n, b, d, s)
        return b_first < chi_first
    return bool(contract_before_chi)


@dataclass(frozen=True)
class SparseTopPairOutput:
    """Compact output of ``planar_mult`` / ``matrix_mult`` without expanding top pairs/blocks.

    Stores only the ``core`` tensor of shape ``prefix + (n,)*num_free_axes``, avoiding
    the ``n^t`` (Brauer) or ``n^{sum(|T_i|-1)}`` (S_n) dense allocation of top-row
    diagonal/symplectic pairs until explicitly requested via :meth:`to_dense`.
    """

    group: Group
    n: int
    l: int
    prefix_ndim: int
    core: torch.Tensor
    sigma_l: tuple[int, ...]
    num_top_pairs: int = 0
    through_upper_sizes: tuple[int, ...] = ()
    top_block_sizes: tuple[int, ...] = ()

    @property
    def num_free_axes(self) -> int:
        return self.core.ndim - self.prefix_ndim

    @property
    def dense_shape(self) -> tuple[int, ...]:
        return self.core.shape[: self.prefix_ndim] + (self.n,) * self.l

    @property
    def core_bytes(self) -> int:
        return self.core.numel() * self.core.element_size()

    @property
    def dense_bytes(self) -> int:
        prefix_elems = 1
        for dim in self.core.shape[: self.prefix_ndim]:
            prefix_elems *= dim
        return prefix_elems * (self.n ** self.l) * self.core.element_size()

    @property
    def compression_ratio(self) -> float:
        return self.dense_bytes / max(1, self.core_bytes)

    def to_dense(self) -> torch.Tensor:
        """Materialize the full ``prefix + (n,)*l`` dense output tensor."""
        w = self.core
        if self.group in (Group.O, Group.SO):
            for _ in range(self.num_top_pairs):
                w = _prepend_top_pair_ortho(w, self.prefix_ndim, self.n)
        elif self.group == Group.SP:
            for _ in range(self.num_top_pairs):
                w = _prepend_top_pair_symp(w, self.prefix_ndim, self.n)
        elif self.group == Group.SN:
            # Embed upper multi-diagonals for through-blocks (if any |D_i^U| > 1)
            if any(m > 1 for m in self.through_upper_sizes):
                d = len(self.through_upper_sizes)
                total_u = sum(self.through_upper_sizes)
                prefix_shape = w.shape[: self.prefix_ndim]
                out = w.new_zeros(prefix_shape + (self.n,) * total_u)
                base_idx = torch.arange(self.n, device=w.device)
                scatter_idx: list[torch.Tensor] = []
                for i, m in enumerate(self.through_upper_sizes):
                    shape = [1] * d
                    shape[i] = self.n
                    idx_i = base_idx.reshape(shape)
                    scatter_idx.extend([idx_i] * m)
                out[(Ellipsis,) + tuple(scatter_idx)] = w
                w = out
            for sz in reversed(self.top_block_sizes):
                w = _prepend_top_block_sn(w, self.prefix_ndim, sz, self.n)
        else:
            raise ValueError(f"Unsupported group: {self.group}")
        return permute(w, self.sigma_l, k=self.l)

    def inner_product(self, target_dense: torch.Tensor) -> torch.Tensor:
        """Compute exact Frobenius inner product ``<self.to_dense(), target_dense>``
        per prefix element WITHOUT materializing the dense output tensor.
        """
        if target_dense.shape != self.dense_shape:
            raise ValueError(
                f"Expected target shape {self.dense_shape}, got {tuple(target_dense.shape)}."
            )
        # Invert output permutation sigma_l on target so axes match planar order
        inv_sigma_l = [0] * self.l
        for pos, src in enumerate(self.sigma_l):
            inv_sigma_l[src] = pos
        t = permute(target_dense, inv_sigma_l, k=self.l)

        if self.group in (Group.O, Group.SO):
            for _ in range(self.num_top_pairs):
                t = _contract_bottom_pair_ortho(t, self.prefix_ndim, self.prefix_ndim + 1)
        elif self.group == Group.SP:
            for _ in range(self.num_top_pairs):
                t = _contract_bottom_pair_symp(t, self.prefix_ndim, self.prefix_ndim + 1, sign=1.0)
        elif self.group == Group.SN:
            # Contract top blocks (leading planar axes) via diagonal sum
            for sz in self.top_block_sizes:
                if sz == 1:
                    t = t.sum(dim=self.prefix_ndim)
                else:
                    idx = torch.arange(self.n, device=t.device)
                    # Move leading sz axes to end, extract diagonal, sum
                    perm = (
                        list(range(self.prefix_ndim))
                        + list(range(self.prefix_ndim + sz, t.ndim))
                        + list(range(self.prefix_ndim, self.prefix_ndim + sz))
                    )
                    t = t.permute(*perm)[(Ellipsis,) + (idx,) * sz].sum(dim=-1)
            # Extract multi-diagonals for through-blocks with |D_i^U| > 1
            if any(m > 1 for m in self.through_upper_sizes):
                d = len(self.through_upper_sizes)
                base_idx = torch.arange(self.n, device=t.device)
                gather_idx: list[torch.Tensor] = []
                for i, m in enumerate(self.through_upper_sizes):
                    shape = [1] * d
                    shape[i] = self.n
                    gather_idx.extend([base_idx.reshape(shape)] * m)
                t = t[(Ellipsis,) + tuple(gather_idx)]
        else:
            raise ValueError(f"Unsupported group: {self.group}")

        if self.num_free_axes == 0:
            return self.core * t
        reduce_dims = tuple(range(self.prefix_ndim, self.core.ndim))
        return (self.core * t).sum(dim=reduce_dims)


def planar_mult(
    group: str | Group,
    fact: PlanarFactorization,
    v: torch.Tensor,
    n: int,
    *,
    signed_cap: bool = False,
    contract_before_chi: bool | Literal["auto"] = False,
    chi_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    sparse_output: bool = False,
) -> torch.Tensor | SparseTopPairOutput:
    """Apply PLANAR-MULT(G, d_planar, v) to ``v`` of shape ``prefix + (n,)*k``.

    Args:
        group: Symmetry group (O, Sp, SO, Sn).
        fact: PlanarFactorization produced by ``factor()``.
        v: Input tensor of shape ``prefix + (n,)*k``.
        n: Ambient dimension.
        signed_cap: For Sp(n), if True negates bottom-row cap contractions to match
            the signed Brauer category functor B(-n) -> C(Sp(n)).
        contract_before_chi: For SO(n) (l+k)\\n-diagrams only.
            - False (default): exact Algorithm 1 order from the paper (chi then B).
            - True: commuted order (B then chi).
            - "auto": choose whichever order has fewer multiplications.
        chi_cache: Optional precomputed (t_flat, b_flat, signs) tuple for SO(n).
    """
    g = Group.parse(group)
    k = fact.planar_diagram.k
    prefix_ndim = v.ndim - k
    if prefix_ndim < 0:
        raise ValueError(f"Input ndim ({v.ndim}) < k ({k}).")

    w = v

    if g == Group.O or (g == Group.SO and not fact.is_grood):
        # Step 1: contract bottom pairs B_b -> B_1
        for _ in range(fact.b):
            w = _contract_bottom_pair_ortho(w, -2, -1)
        # Step 2: middle diagram (through pairs) is the identity map
        if sparse_output:
            return SparseTopPairOutput(
                group=g,
                n=n,
                l=fact.planar_diagram.l,
                prefix_ndim=prefix_ndim,
                core=w,
                sigma_l=tuple(fact.sigma_l),
                num_top_pairs=fact.t,
            )
        # Step 3: insert top pairs T_t -> T_1
        for _ in range(fact.t):
            w = _prepend_top_pair_ortho(w, prefix_ndim, n)
        return w

    if g == Group.SP:
        cap_sign = -1.0 if signed_cap else 1.0
        # Step 1: contract bottom pairs B_b -> B_1 with epsilon
        for _ in range(fact.b):
            w = _contract_bottom_pair_symp(w, -2, -1, sign=cap_sign)
        # Step 2: middle diagram (through pairs) is the identity map
        if sparse_output:
            return SparseTopPairOutput(
                group=g,
                n=n,
                l=fact.planar_diagram.l,
                prefix_ndim=prefix_ndim,
                core=w,
                sigma_l=tuple(fact.sigma_l),
                num_top_pairs=fact.t,
            )
        # Step 3: insert top pairs T_t -> T_1 with epsilon
        for _ in range(fact.t):
            w = _prepend_top_pair_symp(w, prefix_ndim, n)
        return w

    if g == Group.SO and fact.is_grood:
        d, b, s = fact.d, fact.b, fact.s
        t_flat, b_flat, signs = chi_cache if chi_cache is not None else (None, None, None)
        do_b_first = _should_contract_before_chi(n, b, d, s, contract_before_chi)

        if do_b_first:
            # Commuted order: contract B_b -> B_1 first (axes d+2(i-1), d+2(i-1)+1)
            for i in range(b, 0, -1):
                dim1 = prefix_ndim + d + 2 * (i - 1)
                w = _contract_bottom_pair_ortho(w, dim1, dim1 + 1)
            # Apply chi on trailing (n - s) axes
            w = _apply_chi(w, prefix_ndim, n, s, lead_axes_count=d, t_flat=t_flat, b_flat=b_flat, signs=signs)
        else:
            # Exact paper order (Appendix B.3): Step 1 apply chi on trailing (n - s) axes
            w = _apply_chi(
                w, prefix_ndim, n, s, lead_axes_count=d + 2 * b, t_flat=t_flat, b_flat=b_flat, signs=signs
            )
            # Step 2: contract B_b -> B_1 sitting immediately before the s top-free axes
            for i in range(b, 0, -1):
                dim1 = prefix_ndim + d + 2 * (i - 1)
                w = _contract_bottom_pair_ortho(w, dim1, dim1 + 1)

        # Step 3: middle diagram (through pairs) is the identity map
        if sparse_output:
            return SparseTopPairOutput(
                group=g,
                n=n,
                l=fact.planar_diagram.l,
                prefix_ndim=prefix_ndim,
                core=w,
                sigma_l=tuple(fact.sigma_l),
                num_top_pairs=fact.t,
            )
        # Step 4: insert top pairs T_t -> T_1
        for _ in range(fact.t):
            w = _prepend_top_pair_ortho(w, prefix_ndim, n)
        return w

    if g == Group.SN:
        # Step 1: contract bottom blocks B_b -> B_1
        for blk in reversed(fact.bottom_blocks):
            w = _contract_bottom_block_sn(w, len(blk), n)
        if sparse_output:
            # Extract lower multi-diagonals only -> compact shape prefix + (n,)*d
            d_cnt = len(fact.through_blocks)
            lower_sizes = [len(dl) for _, dl in fact.through_blocks]
            upper_sizes = tuple(len(du) for du, _ in fact.through_blocks)
            if d_cnt > 0 and any(m > 1 for m in lower_sizes):
                base_idx = torch.arange(n, device=w.device)
                gather_idx: list[torch.Tensor] = []
                for i, m in enumerate(lower_sizes):
                    shape = [1] * d_cnt
                    shape[i] = n
                    gather_idx.extend([base_idx.reshape(shape)] * m)
                w = w[(Ellipsis,) + tuple(gather_idx)]
            return SparseTopPairOutput(
                group=g,
                n=n,
                l=fact.planar_diagram.l,
                prefix_ndim=prefix_ndim,
                core=w,
                sigma_l=tuple(fact.sigma_l),
                through_upper_sizes=upper_sizes,
                top_block_sizes=tuple(len(blk) for blk in fact.top_blocks),
            )
        # Step 2: transfer operation on through-blocks D_1, ..., D_d
        w = _transfer_sn(w, prefix_ndim, fact.through_blocks, n)
        # Step 3: insert top blocks T_t -> T_1
        for blk in reversed(fact.top_blocks):
            w = _prepend_top_block_sn(w, prefix_ndim, len(blk), n)
        return w

    raise ValueError(f"Unsupported group: {group}")


@dataclass(frozen=True)
class CompiledDiagramPlan:
    """Pre-factored execution plan for a single diagram under group ``G``."""

    group: Group
    diagram: PartitionDiagram
    n: int
    factorization: PlanarFactorization
    signed_cap: bool = False
    contract_before_chi: bool | Literal["auto"] = False
    chi_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def __call__(self, v: torch.Tensor, *, sparse_output: bool = False) -> torch.Tensor | SparseTopPairOutput:
        k, l = self.diagram.k, self.diagram.l
        v_p = permute(v, self.factorization.sigma_k, k=k)
        w = planar_mult(
            self.group,
            self.factorization,
            v_p,
            self.n,
            signed_cap=self.signed_cap,
            contract_before_chi=self.contract_before_chi,
            chi_cache=self.chi_cache,
            sparse_output=sparse_output,
        )
        if sparse_output:
            return w
        assert isinstance(w, torch.Tensor)
        return permute(w, self.factorization.sigma_l, k=l)


def compile_diagram_plan(
    group: str | Group,
    diagram: PartitionDiagram,
    n: int,
    *,
    signed_cap: bool = False,
    contract_before_chi: bool | Literal["auto"] = False,
    through_order: Literal["bottom", "top"] = "bottom",
    precompute_chi: bool = True,
    device: torch.device | str | None = None,
) -> CompiledDiagramPlan:
    """Pre-factor a diagram and cache its Levi-Civita indices for repeated forward passes."""
    g = Group.parse(group)
    fact = factor(g, diagram, n=n, through_order=through_order)
    chi_cache = None
    if precompute_chi and g == Group.SO and fact.is_grood:
        chi_cache = levi_civita_indices(n, fact.s, device=device)
    return CompiledDiagramPlan(
        group=g,
        diagram=diagram,
        n=n,
        factorization=fact,
        signed_cap=signed_cap,
        contract_before_chi=contract_before_chi,
        chi_cache=chi_cache,
    )


def matrix_mult(
    group: str | Group,
    diagram: PartitionDiagram,
    v: torch.Tensor,
    n: int,
    *,
    signed_cap: bool = False,
    contract_before_chi: bool | Literal["auto"] = False,
    through_order: Literal["bottom", "top"] = "bottom",
    sparse_output: bool = False,
) -> torch.Tensor | SparseTopPairOutput:
    """Execute Algorithm 1 (MATRIX-MULT) from Pearce-Crump (2023).

    Args:
        group: Symmetry group ("O", "Sp", "SO", or "Sn").
        diagram: Valid (k, l)-partition diagram for ``group``.
        v: Input tensor of shape ``prefix + (n,)*k`` (supports arbitrary batch/channel prefix).
        n: Ambient space dimension (even >= 2 for Sp(n)).
        signed_cap: For Sp(n), negate bottom-row cap contractions for B(-n) functoriality.
        contract_before_chi: For SO(n) (l+k)\\n-diagrams: False (exact paper order),
            True (contract B before chi), or "auto" (fewest multiplications).
        through_order: Ordering of through-blocks in FACTOR ("bottom" or "top").

    Returns:
        Output tensor of shape ``prefix + (n,)*l``.
    """
    plan = compile_diagram_plan(
        group,
        diagram,
        n,
        signed_cap=signed_cap,
        contract_before_chi=contract_before_chi,
        through_order=through_order,
        precompute_chi=False,
    )
    return plan(v, sparse_output=sparse_output)


def matrix_mult_einsum(
    group: str | Group,
    diagram: PartitionDiagram,
    v: torch.Tensor,
    n: int,
    signed_cap: bool = False,
) -> torch.Tensor:
    """Reference PyTorch ``einsum`` implementation for O(n), S_n, and Brauer SO(n) diagrams.

    Handles both repeated output subscripts (from blocks with >=2 top vertices) and
    top-only blocks (which introduce indices absent from the input tensor) by running
    ``torch.einsum`` on the unique input/through indices and expanding top/duplicate
    axes with Kronecker deltas.
    """
    g = Group.parse(group)
    if g not in (Group.O, Group.SN) and not (g == Group.SO and diagram.is_brauer):
        raise NotImplementedError(
            "Direct einsum reference only applies to O(n), S_n, and Brauer SO(n) diagrams."
        )
    k, l = diagram.k, diagram.l
    prefix_ndim = v.ndim - k
    prefix_shape = v.shape[:prefix_ndim]
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if diagram.num_blocks > len(alphabet):
        raise ValueError("Too many blocks for single-character einsum subscript.")

    # Assign a unique label per block
    vert_to_block = [0] * (l + k)
    for b_idx, block in enumerate(diagram.blocks):
        for vert in block:
            vert_to_block[vert] = b_idx

    in_blocks = [vert_to_block[v_idx] for v_idx in range(l, l + k)]
    in_block_set = set(in_blocks)
    in_str = "".join(alphabet[b] for b in in_blocks)

    # Keep only the first occurrence of each through-block in the einsum output
    unique_out_blocks: list[int] = []
    seen_out: set[int] = set()
    for v_idx in range(l):
        b = vert_to_block[v_idx]
        if b in in_block_set and b not in seen_out:
            unique_out_blocks.append(b)
            seen_out.add(b)
    out_str = "".join(alphabet[b] for b in unique_out_blocks)
    core = torch.einsum(f"...{in_str}->...{out_str}", v)

    # Expand core to all l top axes by enforcing equality on same-block vertices
    if l == 0:
        return core

    block_to_core_axis = {b: idx for idx, b in enumerate(unique_out_blocks)}
    top_only_blocks = [
        b for b in sorted({vert_to_block[v_idx] for v_idx in range(l)}) if b not in in_block_set
    ]
    # Allocate full output indexed by (prefix..., unique_through..., top_only_1..., top_only_m...)
    # Even simpler: place each block's shared index at its target top positions via broadcasting.
    free_blocks = unique_out_blocks + top_only_blocks
    block_to_axis = {b: idx for idx, b in enumerate(free_blocks)}
    num_free = len(free_blocks)

    # Expand core to shape prefix + (n,)*len(unique_out_blocks) + (1,)*len(top_only_blocks)
    if top_only_blocks:
        expanded = core.reshape(
            prefix_shape + (n,) * len(unique_out_blocks) + (1,) * len(top_only_blocks)
        ).expand(prefix_shape + (n,) * num_free)
    else:
        expanded = core

    # Check if every top vertex belongs to a distinct block in free_blocks order
    out_block_seq = [vert_to_block[v_idx] for v_idx in range(l)]
    if out_block_seq == free_blocks:
        return expanded

    # Scatter along multi-diagonals for blocks appearing multiple times in the top row
    out = core.new_zeros(prefix_shape + (n,) * l)
    base_idx = torch.arange(n, device=v.device)
    axis_idx = []
    for a in range(num_free):
        sh = [1] * num_free
        sh[a] = n
        axis_idx.append(base_idx.reshape(sh))
    target_idx = tuple(axis_idx[block_to_axis[b]] for b in out_block_seq)
    out[(Ellipsis,) + target_idx] = expanded
    return out
