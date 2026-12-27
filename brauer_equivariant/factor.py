"""Diagram factorization (FACTOR) and permutation utilities.

Implements the FACTOR procedure from Pearce-Crump (2023), arXiv:2304.14165:
given a diagram d_pi valid for group G, computes (sigma_k, d_planar, sigma_l)
such that:
    d_pi = sigma_l ∘ d_planar ∘ sigma_k
with d_planar in the canonical planar layout:
- For O(n), Sp(n), S_n:
    Top row:    [T_1, ..., T_t | D_1^U, ..., D_d^U]
    Bottom row: [D_1^L, ..., D_d^L | B_1, ..., B_b]
- For SO(n) (l+k)\\n-diagrams:
    Top row:    [T_1, ..., T_t | D_1^U, ..., D_d^U | TF_1, ..., TF_s]
    Bottom row: [D_1^L, ..., D_d^L | B_1, ..., B_b | BF_1, ..., BF_{n-s}]

Critical invariants preserved by ``factor``:
1. Within every same-row pair (T_i, B_i), the left-to-right order of vertices is
   preserved, avoiding sign flips under Sp(n)'s skew-symmetric form epsilon.
2. Within the top free vertices TF and bottom free vertices BF, the left-to-right
   order is preserved, avoiding sign flips under SO(n)'s Levi-Civita symbol chi.
3. Through-blocks D_1, ..., D_d appear in the same left-to-right order on both rows,
   ensuring planarity and reducing transfer operations to the identity for
   O(n), Sp(n), and SO(n).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from .diagrams import Group, PartitionDiagram


@dataclass(frozen=True)
class PlanarFactorization:
    """Result of FACTOR(G, d_pi).

    Attributes:
        sigma_k: 0-indexed tuple of length k representing the input permutation.
            Following eq. (18) in the paper, Permute(v, sigma_k) maps basis vector
            e_{i_0} ⊗ ... ⊗ e_{i_{k-1}} to e_{i_{sigma_k[0]}} ⊗ ... ⊗ e_{i_{sigma_k[k-1]}}.
        planar_diagram: The canonical planar (k, l)-diagram.
        sigma_l: 0-indexed tuple of length l representing the output permutation.
        top_blocks: Sizes/tuples of T_1, ..., T_t in the planar diagram.
        through_blocks: List of (D_i^U, D_i^L) pairs of tuples in the planar diagram.
        bottom_blocks: Sizes/tuples of B_1, ..., B_b in the planar diagram.
        num_top_free: s, number of free vertices in top row (0 unless (l+k)\\n-diagram).
        num_bottom_free: n - s, number of free vertices in bottom row.
        is_grood: True iff planar_diagram is an (l+k)\\n-diagram (has free vertices).
    """

    sigma_k: tuple[int, ...]
    planar_diagram: PartitionDiagram
    sigma_l: tuple[int, ...]
    top_blocks: tuple[tuple[int, ...], ...]
    through_blocks: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    bottom_blocks: tuple[tuple[int, ...], ...]
    num_top_free: int
    num_bottom_free: int
    is_grood: bool

    @property
    def t(self) -> int:
        return len(self.top_blocks)

    @property
    def d(self) -> int:
        return len(self.through_blocks)

    @property
    def b(self) -> int:
        return len(self.bottom_blocks)

    @property
    def s(self) -> int:
        return self.num_top_free

    @property
    def n_minus_s(self) -> int:
        return self.num_bottom_free


def inverse_perm(perm: Sequence[int]) -> tuple[int, ...]:
    """Compute the inverse of a 0-indexed permutation."""
    inv = [0] * len(perm)
    for pos, val in enumerate(perm):
        inv[val] = pos
    return tuple(inv)


def perm_to_cycles(perm: Sequence[int], one_indexed: bool = True) -> list[tuple[int, ...]]:
    """Convert a permutation tuple to disjoint cycle notation (omitting fixed points)."""
    n = len(perm)
    visited = [False] * n
    cycles: list[tuple[int, ...]] = []
    offset = 1 if one_indexed else 0
    for start in range(n):
        if visited[start] or perm[start] == start:
            visited[start] = True
            continue
        cycle: list[int] = []
        cur = start
        while not visited[cur]:
            visited[cur] = True
            cycle.append(cur + offset)
            cur = perm[cur]
        if len(cycle) > 1:
            cycles.append(tuple(cycle))
    return cycles


def format_perm_cycles(perm: Sequence[int], one_indexed: bool = True) -> str:
    """Format a permutation in compact cycle notation, e.g. '(1524)' or 'id'."""
    cycles = perm_to_cycles(perm, one_indexed=one_indexed)
    if not cycles:
        return "id"
    return "".join(f"({''.join(str(x) for x in c)})" for c in cycles)


def perm_to_diagram(perm: Sequence[int]) -> PartitionDiagram:
    """Convert a 0-indexed permutation sigma in S_m to its (m, m)-Brauer diagram.

    Top vertex i (0-indexed) connects to bottom vertex m + sigma(i), matching the
    paper's convention in Section 3:
    'if i is a vertex in the top row, then the vertex in the bottom row that it
    is connected to (using the same labelling) is sigma(i).'
    """
    m = len(perm)
    blocks = tuple((i, m + perm[i]) for i in range(m))
    return PartitionDiagram(k=m, l=m, blocks=blocks)


def factor(
    group: str | Group,
    diagram: PartitionDiagram,
    n: int | None = None,
    through_order: Literal["bottom", "top"] = "bottom",
) -> PlanarFactorization:
    """Factor a diagram into (sigma_k, d_planar, sigma_l) for ``group``.

    Args:
        group: Symmetry group (O, Sp, SO, Sn).
        diagram: Input (k, l)-partition diagram valid for ``group``.
        n: Ambient dimension (used for validating SO(n) / Sp(n) / S_n diagrams).
        through_order: Whether to sort through-blocks D_i by their first bottom
            vertex ("bottom", matching the worked examples in Pearce-Crump 2023)
            or by their first top vertex ("top"). Both produce valid planar diagrams.

    Returns:
        PlanarFactorization containing sigma_k, planar_diagram, sigma_l, and block metadata.
    """
    g = Group.parse(group)
    if not diagram.is_valid_for(g, n=n):
        raise ValueError(f"Diagram {diagram} is not valid for group {g.value} (n={n}).")

    k, l = diagram.k, diagram.l
    is_grood = (g == Group.SO) and (not diagram.is_brauer)

    if is_grood:
        top_free = sorted(diagram.free_top_vertices())
        bot_free = sorted(diagram.free_bottom_vertices())
        top_only = [b for b in diagram.top_only_blocks() if len(b) == 2]
        bot_only = [b for b in diagram.bottom_only_blocks() if len(b) == 2]
        through = [b for b in diagram.through_blocks() if len(b) == 2]
    else:
        top_free = []
        bot_free = []
        top_only = list(diagram.top_only_blocks())
        bot_only = list(diagram.bottom_only_blocks())
        through = list(diagram.through_blocks())

    # Sort each category canonically, preserving internal left-to-right vertex order.
    top_only = [tuple(sorted(b)) for b in sorted(top_only, key=lambda b: b[0])]
    bot_only = [tuple(sorted(b)) for b in sorted(bot_only, key=lambda b: b[0])]

    if through_order == "bottom":
        through_sorted = sorted(
            through, key=lambda b: min(v for v in b if v >= l)
        )
    elif through_order == "top":
        through_sorted = sorted(
            through, key=lambda b: min(v for v in b if v < l)
        )
    else:
        raise ValueError(f"through_order must be 'bottom' or 'top', got {through_order!r}.")

    through_pairs = [
        (tuple(sorted(v for v in b if v < l)), tuple(sorted(v for v in b if v >= l)))
        for b in through_sorted
    ]

    # Build bottom_order (indices in [0, k)) -> sigma_k
    bottom_order: list[int] = []
    for _, dl in through_pairs:
        bottom_order.extend(v - l for v in dl)
    for b in bot_only:
        bottom_order.extend(v - l for v in b)
    for v in bot_free:
        bottom_order.append(v - l)

    # Build top_order (indices in [0, l)) -> sigma_l = inverse(top_order)
    top_order: list[int] = []
    for b in top_only:
        top_order.extend(b)
    for du, _ in through_pairs:
        top_order.extend(du)
    for v in top_free:
        top_order.append(v)

    assert len(bottom_order) == k and sorted(bottom_order) == list(range(k))
    assert len(top_order) == l and sorted(top_order) == list(range(l))

    sigma_k = tuple(bottom_order)
    sigma_l = inverse_perm(top_order)

    # Construct the canonical planar diagram blocks directly.
    planar_blocks: list[tuple[int, ...]] = []
    planar_top_blocks: list[tuple[int, ...]] = []
    planar_through_blocks: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    planar_bot_blocks: list[tuple[int, ...]] = []

    top_cursor = 0
    for b in top_only:
        grp = tuple(range(top_cursor, top_cursor + len(b)))
        planar_top_blocks.append(grp)
        planar_blocks.append(grp)
        top_cursor += len(b)

    bot_cursor = l
    for du, dl in through_pairs:
        p_du = tuple(range(top_cursor, top_cursor + len(du)))
        p_dl = tuple(range(bot_cursor, bot_cursor + len(dl)))
        planar_through_blocks.append((p_du, p_dl))
        planar_blocks.append(p_du + p_dl)
        top_cursor += len(du)
        bot_cursor += len(dl)

    for _ in range(len(top_free)):
        planar_blocks.append((top_cursor,))
        top_cursor += 1

    for b in bot_only:
        grp = tuple(range(bot_cursor, bot_cursor + len(b)))
        planar_bot_blocks.append(grp)
        planar_blocks.append(grp)
        bot_cursor += len(b)

    for _ in range(len(bot_free)):
        planar_blocks.append((bot_cursor,))
        bot_cursor += 1

    planar_diagram = PartitionDiagram(k=k, l=l, blocks=tuple(planar_blocks))
    return PlanarFactorization(
        sigma_k=sigma_k,
        planar_diagram=planar_diagram,
        sigma_l=sigma_l,
        top_blocks=tuple(planar_top_blocks),
        through_blocks=tuple(planar_through_blocks),
        bottom_blocks=tuple(planar_bot_blocks),
        num_top_free=len(top_free),
        num_bottom_free=len(bot_free),
        is_grood=is_grood,
    )
