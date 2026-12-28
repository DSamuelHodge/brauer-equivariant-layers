"""Set partition, Brauer, and (l+k)\\n diagrams for classical groups.

Implements the diagrammatic objects from Pearce-Crump (2023),
"An Algorithm for Computing with Brauer's Group Equivariant Neural Network Layers"
(arXiv:2304.14165).

Vertex indexing convention (0-indexed internally):
- Top row (output, l vertices):    0, 1, ..., l - 1
- Bottom row (input, k vertices):  l, l + 1, ..., l + k - 1

Every block is stored as a sorted tuple of 0-indexed vertex IDs, and ``blocks``
is a tuple of blocks sorted by each block's minimum vertex.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from typing import Iterable, Iterator


class Group(str, Enum):
    """Supported classical symmetry groups."""

    O = "O"
    SP = "Sp"
    SO = "SO"
    SN = "Sn"

    @classmethod
    def parse(cls, group: str | "Group") -> "Group":
        if isinstance(group, cls):
            return group
        key = group.strip().lower().replace("(n)", "").replace("(", "").replace(")", "")
        mapping = {
            "o": cls.O,
            "orthogonal": cls.O,
            "sp": cls.SP,
            "symplectic": cls.SP,
            "so": cls.SO,
            "special_orthogonal": cls.SO,
            "specialorthogonal": cls.SO,
            "sn": cls.SN,
            "s": cls.SN,
            "s_n": cls.SN,
            "symmetric": cls.SN,
        }
        if key not in mapping:
            raise ValueError(
                f"Unknown group {group!r}. Expected one of: O(n), Sp(n), SO(n), S_n."
            )
        return mapping[key]


def double_factorial(m: int) -> int:
    """Compute m!! with (-1)!! = 0!! = 1."""
    if m < -1:
        raise ValueError(f"double_factorial undefined for {m}")
    result = 1
    for val in range(m, 0, -2):
        result *= val
    return result


@dataclass(frozen=True)
class PartitionDiagram:
    """A (k, l)-partition diagram representing a set partition of [l + k].

    Attributes:
        k: Number of bottom-row (input) vertices.
        l: Number of top-row (output) vertices.
        blocks: Canonical sorted tuple of sorted tuples of 0-indexed vertices.
            Top vertices are in [0, l), bottom vertices are in [l, l + k).
    """

    k: int
    l: int
    blocks: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if self.k < 0 or self.l < 0:
            raise ValueError(f"k and l must be non-negative, got k={self.k}, l={self.l}")
        canonical_blocks = tuple(
            sorted((tuple(sorted(b)) for b in self.blocks), key=lambda b: b[0])
        )
        seen: list[int] = []
        for block in canonical_blocks:
            if not block:
                raise ValueError("Blocks in a partition diagram must be non-empty.")
            if len(set(block)) != len(block):
                raise ValueError(f"Duplicate vertex inside block {block}.")
            seen.extend(block)
        expected = list(range(self.l + self.k))
        if sorted(seen) != expected:
            raise ValueError(
                f"Blocks must partition range({self.l + self.k}), got vertices {sorted(seen)}."
            )
        object.__setattr__(self, "blocks", canonical_blocks)

    @classmethod
    def from_blocks(
        cls,
        k: int,
        l: int,
        blocks: Iterable[Iterable[int]],
        one_indexed: bool = False,
    ) -> "PartitionDiagram":
        """Construct a PartitionDiagram from blocks (optionally 1-indexed paper notation)."""
        offset = 1 if one_indexed else 0
        norm = tuple(tuple(int(v) - offset for v in b) for b in blocks)
        return cls(k=k, l=l, blocks=norm)

    @property
    def num_blocks(self) -> int:
        return len(self.blocks)

    @property
    def is_brauer(self) -> bool:
        """True iff every block has size exactly 2."""
        return all(len(b) == 2 for b in self.blocks)

    def is_grood(self, n: int) -> bool:
        """True iff this is an (l + k)\\n-diagram (exactly n singletons, rest pairs)."""
        sizes = [len(b) for b in self.blocks]
        return sizes.count(1) == n and all(s in (1, 2) for s in sizes)

    def top_only_blocks(self) -> tuple[tuple[int, ...], ...]:
        """Blocks contained solely in the top row, sorted by first vertex."""
        return tuple(b for b in self.blocks if b[-1] < self.l)

    def bottom_only_blocks(self) -> tuple[tuple[int, ...], ...]:
        """Blocks contained solely in the bottom row, sorted by first vertex."""
        return tuple(b for b in self.blocks if b[0] >= self.l)

    def through_blocks(self) -> tuple[tuple[int, ...], ...]:
        """Blocks connecting vertices in both the top and bottom rows."""
        return tuple(b for b in self.blocks if b[0] < self.l and b[-1] >= self.l)

    def free_top_vertices(self) -> tuple[int, ...]:
        """Singleton vertices in the top row, in left-to-right order."""
        return tuple(b[0] for b in self.blocks if len(b) == 1 and b[0] < self.l)

    def free_bottom_vertices(self) -> tuple[int, ...]:
        """Singleton vertices in the bottom row, in left-to-right order."""
        return tuple(b[0] for b in self.blocks if len(b) == 1 and b[0] >= self.l)

    def is_planar(self) -> bool:
        """Return True iff the diagram can be drawn in the rectangle without edge crossings.

        Uses the boundary cyclic order around the rectangle:
        top vertices left-to-right: 0, 1, ..., l - 1
        bottom vertices right-to-left: l + k - 1, l + k - 2, ..., l
        Two blocks cross iff they contain alternating vertices a < c < b < d
        in this cyclic boundary order.
        """
        boundary_pos: dict[int, int] = {}
        for i in range(self.l):
            boundary_pos[i] = i
        for idx, v in enumerate(range(self.l + self.k - 1, self.l - 1, -1)):
            boundary_pos[v] = self.l + idx

        mapped_blocks = [sorted(boundary_pos[v] for v in b) for b in self.blocks]
        for i in range(len(mapped_blocks)):
            bi = mapped_blocks[i]
            if len(bi) < 2:
                continue
            for j in range(i + 1, len(mapped_blocks)):
                bj = mapped_blocks[j]
                if len(bj) < 2:
                    continue
                # Two sorted sets cross iff there exist adjacent elements in bi
                # trapping an element of bj strictly between them, and another
                # element of bj strictly outside that interval.
                for p in range(len(bi) - 1):
                    lo, hi = bi[p], bi[p + 1]
                    inside = any(lo < x < hi for x in bj)
                    if inside and any(x < lo or x > hi for x in bj):
                        return False
        return True

    def is_valid_for(self, group: str | Group, n: int | None = None) -> bool:
        """Check whether this diagram belongs to the spanning/basis set of ``group``."""
        g = Group.parse(group)
        if g == Group.O:
            return self.is_brauer
        if g == Group.SP:
            if n is not None and (n < 2 or n % 2 != 0):
                return False
            return self.is_brauer
        if g == Group.SO:
            if n is None:
                raise ValueError("n is required to validate diagrams for SO(n).")
            return self.is_brauer or self.is_grood(n)
        if g == Group.SN:
            if n is not None and self.num_blocks > n:
                return False
            return True
        return False

    def to_paper_blocks(self) -> tuple[tuple[int, ...], ...]:
        """Return blocks using 1-indexed vertex labels matching Pearce-Crump (2023)."""
        return tuple(tuple(v + 1 for v in b) for b in self.blocks)

    def compose(self, other: "PartitionDiagram") -> tuple["PartitionDiagram", int]:
        """Vertically compose ``self ∘ other`` in the partition category.

        ``other`` maps from ``other.k`` to ``other.l`` (bottom diagram).
        ``self`` maps from ``self.k`` to ``self.l`` (top diagram).
        Requires ``self.k == other.l``.

        Returns:
            (composed_diagram, num_loops): the resulting (other.k, self.l)-diagram
            and the number of internal connected components strictly in the middle row.
            In P(n) and B(n), each closed component contributes a scalar factor of n
            (or -n for the signed Brauer category of Sp(n)).
        """
        if self.k != other.l:
            raise ValueError(
                f"Cannot compose ({self.k}, {self.l}) with ({other.k}, {other.l}): "
                f"self.k ({self.k}) != other.l ({other.l})."
            )
        m = self.k  # middle row size
        total = self.l + m + other.k
        parent = list(range(total))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        # self vertices already indexed: top [0, self.l), mid [self.l, self.l + m)
        for block in self.blocks:
            for v in block[1:]:
                union(block[0], v)

        # other vertices shifted by self.l: mid [self.l, self.l + m), bot [self.l + m, total)
        shift = self.l
        for block in other.blocks:
            for v in block[1:]:
                union(block[0] + shift, v + shift)

        components: dict[int, list[int]] = {}
        for v in range(total):
            components.setdefault(find(v), []).append(v)

        num_loops = 0
        out_blocks: list[tuple[int, ...]] = []
        for comp in components.values():
            outer = [
                v if v < self.l else v - m
                for v in comp
                if v < self.l or v >= self.l + m
            ]
            if outer:
                out_blocks.append(tuple(sorted(outer)))
            else:
                num_loops += 1

        return PartitionDiagram(k=other.k, l=self.l, blocks=tuple(out_blocks)), num_loops

    def compose_signed(
        self,
        other: "PartitionDiagram",
        n: int,
        group: str | Group = Group.O,
        *,
        signed_cap: bool = False,
    ) -> tuple["PartitionDiagram", float]:
        """Vertically compose ``self ∘ other`` with the EXACT scalar coefficient in ``C(G)``.

        For ``O(n)`` and ``S_n``, returns ``(d_comp, float(n ** num_loops))``.
        For ``Sp(n)`` (even ``n = 2m``), walks both closed loops and open outer-strand
        paths multiplying alternating ``I_2`` / ``±J_2`` blocks to return the exact signed
        coefficient ``± n ** num_loops`` (matching ``F(self) @ F(other)`` identically for
        both ``signed_cap=False`` and ``signed_cap=True``).
        """
        g = Group.parse(group)
        if g == Group.SO and not (self.is_brauer and other.is_brauer):
            raise NotImplementedError(
                "Signed diagrammatic composition is implemented for Brauer (O/Sp/Brauer-SO) and S_n diagrams."
            )
        comp, loops = self.compose(other)
        if g != Group.SP:
            return comp, float(n**loops)

        if n < 2 or n % 2 != 0:
            raise ValueError(f"Sp(n) requires even n >= 2, got n={n}.")
        if not (self.is_brauer and other.is_brauer):
            raise ValueError("Sp(n) composition requires Brauer diagrams.")

        l_top = self.l
        m_mid = self.k
        total = l_top + m_mid + other.k
        cap_sign = -1 if signed_cap else 1

        # Adjacency: adj[v] = [(neighbor, tag)] where tag in {0: I_2, 1: +J_2, -1: -J_2}
        adj: list[list[tuple[int, int]]] = [[] for _ in range(total)]

        # self edges: top [0, l_top), mid [l_top, l_top + m_mid)
        for r, u in self.blocks:
            if r < l_top and u < l_top:
                tag = 1
            elif r >= l_top and u >= l_top:
                tag = cap_sign
            else:
                tag = 0
            adj[r].append((u, tag))
            adj[u].append((r, -tag))

        # other edges shifted by l_top: mid [l_top, l_top + m_mid), bot [l_top + m_mid, total)
        shift = l_top
        for r0, u0 in other.blocks:
            r, u = r0 + shift, u0 + shift
            if r0 < other.l and u0 < other.l:
                tag = 1
            elif r0 >= other.l and u0 >= other.l:
                tag = cap_sign
            else:
                tag = 0
            adj[r].append((u, tag))
            adj[u].append((r, -tag))

        def _is_outer(v: int) -> bool:
            return v < l_top or v >= l_top + m_mid

        def _to_comp_idx(v: int) -> int:
            return v if v < l_top else v - m_mid

        def _mul_step(sign: int, j_cnt: int, tag: int) -> tuple[int, int]:
            if tag == 0:
                return sign, j_cnt
            if tag == 1:
                return sign, j_cnt + 1
            return -sign, j_cnt + 1

        coeff = 1.0
        visited = [False] * total

        # 1. Open strands connecting outer vertices a < b
        for start in range(total):
            if not _is_outer(start) or visited[start]:
                continue
            sign, j_cnt = 1, 0
            prev = -1
            cur = start
            while True:
                visited[cur] = True
                # Outer vertex has degree 1; internal middle vertex has degree 2
                if prev == -1:
                    nxt, tag = adj[cur][0]
                else:
                    n0, t0 = adj[cur][0]
                    n1, t1 = adj[cur][1]
                    nxt, tag = (n1, t1) if n0 == prev else (n0, t0)
                sign, j_cnt = _mul_step(sign, j_cnt, tag)
                prev, cur = cur, nxt
                if _is_outer(cur):
                    visited[cur] = True
                    break

            a, b = _to_comp_idx(start), _to_comp_idx(cur)
            # Ensure we orient a -> b (if reversed, transpose/negate odd J_2 parity)
            if a > b:
                a, b = b, a
                if j_cnt % 2 == 1:
                    sign = -sign
            if a < l_top and b >= l_top:
                # Through-pair: canonical I_2
                assert j_cnt % 2 == 0
                if (j_cnt // 2) % 2 == 1:
                    sign = -sign
            elif b < l_top:
                # Top-pair: canonical +J_2
                assert j_cnt % 2 == 1
                if ((j_cnt - 1) // 2) % 2 == 1:
                    sign = -sign
            else:
                # Bottom-pair: canonical cap_sign * (+J_2)
                assert j_cnt % 2 == 1
                if ((j_cnt - 1) // 2) % 2 == 1:
                    sign = -sign
                sign *= cap_sign
            coeff *= float(sign)

        # 2. Closed internal loops
        for start in range(l_top, l_top + m_mid):
            if visited[start]:
                continue
            sign, j_cnt = 1, 0
            prev = -1
            cur = start
            while True:
                visited[cur] = True
                n0, t0 = adj[cur][0]
                n1, t1 = adj[cur][1]
                if prev == -1:
                    nxt, tag = n0, t0
                else:
                    nxt, tag = (n1, t1) if n0 == prev else (n0, t0)
                sign, j_cnt = _mul_step(sign, j_cnt, tag)
                prev, cur = cur, nxt
                if cur == start:
                    break
            if j_cnt % 2 != 0:
                return comp, 0.0
            if (j_cnt // 2) % 2 == 1:
                sign = -sign
            coeff *= float(sign * n)

        return comp, coeff

    def tensor(self, other: "PartitionDiagram") -> "PartitionDiagram":
        """Horizontal composition (tensor product) ``self ⊗ other``."""
        new_l = self.l + other.l
        new_k = self.k + other.k
        blocks: list[tuple[int, ...]] = []
        for b in self.blocks:
            mapped = tuple(v if v < self.l else v + other.l for v in b)
            blocks.append(mapped)
        for b in other.blocks:
            mapped = tuple(
                v + self.l if v < other.l else v + self.l + self.k for v in b
            )
            blocks.append(mapped)
        return PartitionDiagram(k=new_k, l=new_l, blocks=tuple(blocks))

    def __str__(self) -> str:
        top_str = str(tuple(range(1, self.l + 1))) if self.l else "()"
        bot_str = str(tuple(range(self.l + 1, self.l + self.k + 1))) if self.k else "()"
        return f"Diagram(k={self.k}, l={self.l}, top={top_str}, bot={bot_str}, blocks={self.to_paper_blocks()})"


def _iter_pairings(vertices: list[int]) -> Iterator[tuple[tuple[int, int], ...]]:
    """Yield all perfect matchings (pairings) of ``vertices``."""
    if not vertices:
        yield ()
        return
    first = vertices[0]
    for i in range(1, len(vertices)):
        partner = vertices[i]
        rest = vertices[1:i] + vertices[i + 1 :]
        for sub in _iter_pairings(rest):
            yield ((first, partner),) + sub


def _iter_set_partitions(
    vertices: list[int], max_blocks: int | None = None
) -> Iterator[tuple[tuple[int, ...], ...]]:
    """Yield all set partitions of ``vertices``, optionally with at most ``max_blocks``."""
    if not vertices:
        yield ()
        return

    current: list[list[int]] = []

    def backtrack(idx: int) -> Iterator[tuple[tuple[int, ...], ...]]:
        if idx == len(vertices):
            yield tuple(tuple(b) for b in current)
            return
        v = vertices[idx]
        for block in current:
            block.append(v)
            yield from backtrack(idx + 1)
            block.pop()
        if max_blocks is None or len(current) < max_blocks:
            current.append([v])
            yield from backtrack(idx + 1)
            current.pop()

    yield from backtrack(0)


def generate_brauer_diagrams(k: int, l: int) -> list[PartitionDiagram]:
    """Generate all (k, l)-Brauer diagrams (pairings of [l + k])."""
    if (k + l) % 2 != 0:
        return []
    verts = list(range(l + k))
    return [PartitionDiagram(k=k, l=l, blocks=p) for p in _iter_pairings(verts)]


def generate_grood_diagrams(k: int, l: int, n: int) -> list[PartitionDiagram]:
    """Generate all (l + k)\\n-diagrams (n singletons, remaining vertices paired)."""
    if n < 0 or l + k < n or (l + k - n) % 2 != 0:
        return []
    verts = list(range(l + k))
    diagrams: list[PartitionDiagram] = []
    for free in combinations(verts, n):
        free_set = set(free)
        free_blocks = tuple((v,) for v in free)
        remaining = [v for v in verts if v not in free_set]
        for pairing in _iter_pairings(remaining):
            diagrams.append(PartitionDiagram(k=k, l=l, blocks=free_blocks + pairing))
    return diagrams


def generate_partition_diagrams(
    k: int, l: int, max_blocks: int | None = None
) -> list[PartitionDiagram]:
    """Generate all (k, l)-partition diagrams (optionally with at most ``max_blocks`` blocks)."""
    verts = list(range(l + k))
    return [
        PartitionDiagram(k=k, l=l, blocks=p)
        for p in _iter_set_partitions(verts, max_blocks=max_blocks)
    ]


def generate_diagrams(group: str | Group, k: int, l: int, n: int) -> list[PartitionDiagram]:
    """Generate the spanning/basis diagram set for ``group`` on (R^n)^{⊗k} -> (R^n)^{⊗l}.

    - O(n): all (k, l)-Brauer diagrams.
    - Sp(n): all (k, l)-Brauer diagrams (requires even n >= 2).
    - SO(n): all (k, l)-Brauer diagrams union all (l + k)\\n-diagrams.
    - S_n: all (k, l)-partition diagrams with at most n blocks.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}.")
    g = Group.parse(group)
    if g == Group.O:
        return generate_brauer_diagrams(k, l)
    if g == Group.SP:
        if n < 2 or n % 2 != 0:
            raise ValueError(f"Sp(n) requires even n >= 2, got n={n}.")
        return generate_brauer_diagrams(k, l)
    if g == Group.SO:
        return generate_brauer_diagrams(k, l) + generate_grood_diagrams(k, l, n)
    if g == Group.SN:
        return generate_partition_diagrams(k, l, max_blocks=n)
    raise ValueError(f"Unsupported group: {group}")
