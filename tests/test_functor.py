"""Tests verifying monoidal functor properties (Theorems 2.7, 2.8, 2.9, E.3).

Notably tests the subtle sign convention in Sp(n):
- Definition A.2 literally uses epsilon_{r_p, u_p} (r_p < u_p) on both top and bottom rows,
  giving cap ∘ cup = +n and snake = -I.
- Negating bottom-row caps (signed_cap=True) gives the strict signed Brauer functor
  X: B(-n) -> C(Sp(n)), where cap ∘ cup = -n and snake = +I.
"""

import pytest
import torch

from brauer_equivariant import (
    PartitionDiagram,
    build_equivariant_matrix,
    build_grood_matrix,
    build_partition_matrix,
    build_symplectic_matrix,
    generate_diagrams,
)


def test_monoidal_tensor_product_matches_kron() -> None:
    d1 = PartitionDiagram.from_blocks(k=2, l=1, blocks=[(1, 2), (3,)], one_indexed=True)
    d2 = PartitionDiagram.from_blocks(k=1, l=2, blocks=[(1, 3), (2,)], one_indexed=True)
    prod = d1.tensor(d2)
    m1 = build_partition_matrix(d1, n=2)
    m2 = build_partition_matrix(d2, n=2)
    mp = build_partition_matrix(prod, n=2)
    torch.testing.assert_close(mp, torch.kron(m1, m2), atol=1e-12, rtol=1e-12)

    b1 = PartitionDiagram.from_blocks(k=2, l=0, blocks=[(1, 2)], one_indexed=True)
    b2 = PartitionDiagram.from_blocks(k=1, l=3, blocks=[(1, 2), (3, 4)], one_indexed=True)
    bprod = b1.tensor(b2)
    for grp, n in [("O", 3), ("Sp", 2), ("SO", 3)]:
        mb1 = build_equivariant_matrix(grp, b1, n=n)
        mb2 = build_equivariant_matrix(grp, b2, n=n)
        mbp = build_equivariant_matrix(grp, bprod, n=n)
        torch.testing.assert_close(mbp, torch.kron(mb1, mb2), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("group,n", [("O", 3), ("Sn", 3)])
def test_vertical_composition_functoriality(group: str, n: int) -> None:
    # The functor Theta: P(n) -> C(S_n) acts on ALL partition diagrams (even > n blocks).
    d_mid_out = generate_diagrams(group, k=2, l=2, n=n)
    d_in_mid = generate_diagrams(group, k=2, l=2, n=n)
    for d1 in d_mid_out:
        m1 = build_partition_matrix(d1, n=n)
        for d2 in d_in_mid:
            m2 = build_partition_matrix(d2, n=n)
            comp, loops = d1.compose(d2)
            mc = build_partition_matrix(comp, n=n)
            expected = (n**loops) * mc
            torch.testing.assert_close(m1 @ m2, expected, atol=1e-12, rtol=1e-12)


def test_symplectic_loop_and_snake_sign_subtlety() -> None:
    """Explicitly verify the B(-n) vs Definition A.2 sign convention for Sp(n)."""
    n = 4
    id1 = PartitionDiagram.from_blocks(k=1, l=1, blocks=[(1, 2)], one_indexed=True)
    cup = PartitionDiagram.from_blocks(k=0, l=2, blocks=[(1, 2)], one_indexed=True)
    cap = PartitionDiagram.from_blocks(k=2, l=0, blocks=[(1, 2)], one_indexed=True)

    # Literal Definition A.2 (signed_cap=False): loop = +n, snake = -I
    f_cup = build_symplectic_matrix(cup, n=n, signed_cap=False)
    f_cap = build_symplectic_matrix(cap, n=n, signed_cap=False)
    f_id = build_symplectic_matrix(id1, n=n, signed_cap=False)
    torch.testing.assert_close(f_cap @ f_cup, torch.tensor([[float(n)]], dtype=torch.float64))
    snake = torch.kron(f_cap, f_id) @ torch.kron(f_id, f_cup)
    torch.testing.assert_close(snake, -f_id, atol=1e-12, rtol=1e-12)

    # Strict signed Brauer category B(-n) functor (signed_cap=True): loop = -n, snake = +I
    s_cup = build_symplectic_matrix(cup, n=n, signed_cap=True)
    s_cap = build_symplectic_matrix(cap, n=n, signed_cap=True)
    s_snake = torch.kron(s_cap, f_id) @ torch.kron(f_id, s_cup)
    torch.testing.assert_close(s_cap @ s_cup, torch.tensor([[-float(n)]], dtype=torch.float64))
    torch.testing.assert_close(s_snake, f_id, atol=1e-12, rtol=1e-12)


def test_so3_levi_civita_contraction_identity() -> None:
    """Verify epsilon_{i,j,k} epsilon_{i,j,l} = 2 delta_{k,l} via Grood diagrams."""
    eps_up = build_grood_matrix(
        PartitionDiagram.from_blocks(k=0, l=3, blocks=[(1,), (2,), (3,)], one_indexed=True), n=3
    ).reshape(3, 3, 3)
    eps_dn = build_grood_matrix(
        PartitionDiagram.from_blocks(k=3, l=0, blocks=[(1,), (2,), (3,)], one_indexed=True), n=3
    ).reshape(3, 3, 3)
    contracted = torch.einsum("ijk,ijl->kl", eps_up, eps_dn)
    torch.testing.assert_close(contracted, 2.0 * torch.eye(3, dtype=torch.float64), atol=1e-12, rtol=1e-12)
    # Full contraction equals 3! = 6
    full = torch.einsum("ijk,ijk->", eps_up, eps_dn)
    torch.testing.assert_close(full, torch.tensor(6.0, dtype=torch.float64), atol=1e-12, rtol=1e-12)
