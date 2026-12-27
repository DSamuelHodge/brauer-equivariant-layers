"""Tests for Algorithm 1 (MATRIX-MULT) exact correctness vs dense matrices and worked examples."""

import pytest
import torch

from brauer_equivariant import (
    Group,
    PartitionDiagram,
    factor,
    format_perm_cycles,
    generate_diagrams,
    matrix_mult,
    matrix_mult_einsum,
    naive_matrix_mult,
)


def test_paper_example_orthogonal_5_5() -> None:
    """Reproduce Appendix D.1 example (Figure 2a): (5, 5)-Brauer diagram for O(n)."""
    # Paper 1-indexed: top 1..5, bot 6..10
    # Top pair {2, 4}; through (1, 10), (3, 9), (5, 8); bottom pair {6, 7}
    d = PartitionDiagram.from_blocks(
        k=5, l=5, blocks=[(2, 4), (1, 10), (3, 9), (5, 8), (6, 7)], one_indexed=True
    )
    fact = factor("O", d, through_order="top")
    assert format_perm_cycles(fact.sigma_k) == "(1524)"
    assert format_perm_cycles(fact.sigma_l) == "(1342)"
    assert fact.planar_diagram.is_planar()
    assert (fact.t, fact.d, fact.b) == (1, 3, 1)

    n = 3
    gen = torch.Generator().manual_seed(42)
    v = torch.randn((n,) * 5, generator=gen, dtype=torch.float64)

    out_algo = matrix_mult("O", d, v, n)
    out_dense = naive_matrix_mult("O", d, v, n)
    out_einsum = matrix_mult_einsum("O", d, v, n)

    # Also verify closed-form expression eq. (65):
    # output[l5, m, l4, m, l3] = sum_j v[j, j, l3, l4, l5]
    expected = torch.zeros((n,) * 5, dtype=torch.float64)
    w = v.diagonal(dim1=0, dim2=1).sum(dim=-1)  # [l3, l4, l5]
    for m in range(n):
        expected[:, m, :, m, :] = w.permute(2, 1, 0)

    torch.testing.assert_close(out_algo, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(out_algo, out_dense, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(out_algo, out_einsum, atol=1e-12, rtol=1e-12)


def test_paper_example_symplectic_5_5() -> None:
    """Reproduce Appendix D.2 example (Figure 2a): (5, 5)-Brauer diagram for Sp(n)."""
    d = PartitionDiagram.from_blocks(
        k=5, l=5, blocks=[(2, 4), (1, 10), (3, 9), (5, 8), (6, 7)], one_indexed=True
    )
    fact = factor("Sp", d, through_order="top")
    assert format_perm_cycles(fact.sigma_k) == "(1524)"
    assert format_perm_cycles(fact.sigma_l) == "(1342)"
    assert fact.planar_diagram.is_planar()

    n = 2  # Sp(2)
    gen = torch.Generator().manual_seed(7)
    v = torch.randn((n,) * 5, generator=gen, dtype=torch.float64)

    out_algo = matrix_mult("Sp", d, v, n)
    out_dense = naive_matrix_mult("Sp", d, v, n)
    torch.testing.assert_close(out_algo, out_dense, atol=1e-12, rtol=1e-12)

    # Verify closed-form eq. (72) for n=2 (eps_{0,1}=1, eps_{1,0}=-1)
    w = v[0, 1] - v[1, 0]  # [l3, l4, l5]
    expected = torch.zeros((n,) * 5, dtype=torch.float64)
    expected[:, 0, :, 1, :] = w.permute(2, 1, 0)
    expected[:, 1, :, 0, :] = -w.permute(2, 1, 0)
    torch.testing.assert_close(out_algo, expected, atol=1e-12, rtol=1e-12)


def test_paper_example_so3_5_4() -> None:
    """Reproduce Appendix D.3 example (Figure 2b): (4+5)\\3-diagram for SO(3)."""
    # Top 1..4: free {1}, top pair {2, 3}, through (4, 7)
    # Bot 5..9: free {5}, {6}, through (4, 7), bot pair {8, 9}
    d = PartitionDiagram.from_blocks(
        k=5, l=4, blocks=[(1,), (2, 3), (4, 7), (5,), (6,), (8, 9)], one_indexed=True
    )
    fact = factor("SO", d, n=3)
    assert format_perm_cycles(fact.sigma_k) == "(13524)"
    assert format_perm_cycles(fact.sigma_l) == "(1432)"
    assert fact.planar_diagram.is_planar()
    assert (fact.t, fact.d, fact.b, fact.s, fact.n_minus_s) == (1, 1, 1, 1, 2)

    n = 3
    gen = torch.Generator().manual_seed(99)
    v = torch.randn((n,) * 5, generator=gen, dtype=torch.float64)

    out_paper = matrix_mult("SO", d, v, n, contract_before_chi=False)
    out_opt = matrix_mult("SO", d, v, n, contract_before_chi=True)
    out_auto = matrix_mult("SO", d, v, n, contract_before_chi="auto")
    out_dense = naive_matrix_mult("SO", d, v, n)

    torch.testing.assert_close(out_paper, out_dense, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(out_opt, out_dense, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(out_auto, out_dense, atol=1e-12, rtol=1e-12)


def test_paper_example_sn_5_4() -> None:
    """Reproduce Appendix E.0.1 example (Figure 6): (5, 4)-partition diagram for S_n."""
    # Top 1..4, bot 5..9:
    # {1, 8}, {2, 3, 7}, {4}, {5, 6, 9}
    d = PartitionDiagram.from_blocks(
        k=5, l=4, blocks=[(1, 8), (2, 3, 7), (4,), (5, 6, 9)], one_indexed=True
    )
    fact = factor("Sn", d, n=4)
    assert format_perm_cycles(fact.sigma_k) == "(13)(24)"
    assert format_perm_cycles(fact.sigma_l) == "(14)"
    assert fact.planar_diagram.is_planar()

    n = 4
    gen = torch.Generator().manual_seed(123)
    v = torch.randn((n,) * 5, generator=gen, dtype=torch.float64)

    out_algo = matrix_mult("Sn", d, v, n)
    out_dense = naive_matrix_mult("Sn", d, v, n)
    out_einsum = matrix_mult_einsum("Sn", d, v, n)

    torch.testing.assert_close(out_algo, out_dense, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(out_algo, out_einsum, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize(
    "group,n,k,l",
    [
        ("O", 1, 0, 0),
        ("O", 1, 2, 2),
        ("O", 2, 0, 2),
        ("O", 2, 2, 0),
        ("O", 2, 2, 2),
        ("O", 3, 3, 1),
        ("O", 2, 3, 3),
        ("Sp", 2, 0, 0),
        ("Sp", 2, 0, 2),
        ("Sp", 2, 2, 0),
        ("Sp", 2, 2, 2),
        ("Sp", 2, 3, 3),
        ("Sp", 4, 2, 2),
        ("SO", 1, 0, 1),
        ("SO", 1, 1, 0),
        ("SO", 2, 1, 1),
        ("SO", 2, 2, 2),
        ("SO", 2, 3, 1),
        ("SO", 3, 0, 3),
        ("SO", 3, 3, 0),
        ("SO", 3, 2, 1),
        ("SO", 3, 1, 2),
        ("SO", 3, 3, 2),
        ("SO", 3, 2, 3),
        ("Sn", 1, 2, 2),
        ("Sn", 2, 0, 0),
        ("Sn", 2, 0, 2),
        ("Sn", 2, 2, 0),
        ("Sn", 2, 2, 2),
        ("Sn", 3, 3, 2),
    ],
)
def test_exhaustive_match_vs_dense(group: str, n: int, k: int, l: int) -> None:
    """Test EVERY diagram in the spanning/basis set against dense matrix multiplication."""
    gen = torch.Generator().manual_seed(17)
    v = torch.randn((n,) * k, generator=gen, dtype=torch.float64)
    v_batched = torch.randn((2, 3) + (n,) * k, generator=gen, dtype=torch.float64)

    for d in generate_diagrams(group, k, l, n):
        fact = factor(group, d, n=n)
        assert fact.planar_diagram.is_planar()

        out_algo = matrix_mult(group, d, v, n)
        out_dense = naive_matrix_mult(group, d, v, n)
        torch.testing.assert_close(out_algo, out_dense, atol=1e-12, rtol=1e-12)

        # Also test batched + channel prefix
        out_b = matrix_mult(group, d, v_batched, n)
        out_bd = naive_matrix_mult(group, d, v_batched, n)
        torch.testing.assert_close(out_b, out_bd, atol=1e-12, rtol=1e-12)

        # Test through_order="top" consistency
        out_top = matrix_mult(group, d, v, n, through_order="top")
        torch.testing.assert_close(out_top, out_dense, atol=1e-12, rtol=1e-12)

        # For SO(n), test commuted order too
        if Group.parse(group) == Group.SO:
            out_opt = matrix_mult(group, d, v, n, contract_before_chi=True)
            torch.testing.assert_close(out_opt, out_dense, atol=1e-12, rtol=1e-12)

        # For Sp(n), test signed_cap=True consistency
        if Group.parse(group) == Group.SP:
            out_sc = matrix_mult(group, d, v, n, signed_cap=True)
            out_scd = naive_matrix_mult(group, d, v, n, signed_cap=True)
            torch.testing.assert_close(out_sc, out_scd, atol=1e-12, rtol=1e-12)
