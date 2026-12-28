"""Explicit regression tests cross-referenced to every item in Appendix A Errata.

Each test maps 1-to-1 to an erratum (E1--E10) in TECHNICAL_NOTE.md Appendix A and
REVIEW.md Section 3.4, verifying the corrected/explicit convention (and, where
applicable, demonstrating the exact discrepancy under the original paper wording).
"""

from __future__ import annotations

import math

import pytest
import torch

from brauer_equivariant import (
    PartitionDiagram,
    apply_group_action,
    build_grood_matrix,
    build_partition_matrix,
    build_symplectic_matrix,
    compute_flops,
    estimate_so_cost_model,
    factor,
    format_perm_cycles,
    generate_diagrams,
    matrix_mult,
    naive_matrix_mult,
    sample_group_element,
)


def test_e01_sp_functor_domain_and_signed_cap() -> None:
    """E1 (Thm 2.8): Domain is B(-n) for strict functoriality; Hom(X(k), X(l)).

    Verifies that literal Def. A.2 (signed_cap=False) yields loop=+n and snake=-I,
    whereas signed_cap=True yields the strict B(-n) functor (loop=-n, snake=+I).
    """
    n = 4
    id1 = PartitionDiagram.from_blocks(k=1, l=1, blocks=[(1, 2)], one_indexed=True)
    cup = PartitionDiagram.from_blocks(k=0, l=2, blocks=[(1, 2)], one_indexed=True)
    cap = PartitionDiagram.from_blocks(k=2, l=0, blocks=[(1, 2)], one_indexed=True)

    f_id = build_symplectic_matrix(id1, n=n, signed_cap=False)
    f_cup_lit = build_symplectic_matrix(cup, n=n, signed_cap=False)
    f_cap_lit = build_symplectic_matrix(cap, n=n, signed_cap=False)
    torch.testing.assert_close(f_cap_lit @ f_cup_lit, torch.tensor([[float(n)]], dtype=torch.float64))
    torch.testing.assert_close(
        torch.kron(f_cap_lit, f_id) @ torch.kron(f_id, f_cup_lit), -f_id, atol=1e-12, rtol=1e-12
    )

    f_cup_sgn = build_symplectic_matrix(cup, n=n, signed_cap=True)
    f_cap_sgn = build_symplectic_matrix(cap, n=n, signed_cap=True)
    torch.testing.assert_close(f_cap_sgn @ f_cup_sgn, torch.tensor([[-float(n)]], dtype=torch.float64))
    torch.testing.assert_close(
        torch.kron(f_cap_sgn, f_id) @ torch.kron(f_id, f_cup_sgn), f_id, atol=1e-12, rtol=1e-12
    )


def test_e02_so_functor_category_is_bg_not_b() -> None:
    """E2 (Thm 2.9): SO(n) diagrams live in Brauer-Grood BG(n), not Brauer B(n)."""
    # (2, 1) has odd k+l=3 so B(3) has ZERO diagrams, yet BG(3) has the cross-product diagram.
    assert generate_diagrams("O", k=2, l=1, n=3) == []
    so_diags = generate_diagrams("SO", k=2, l=1, n=3)
    assert len(so_diags) == 1
    assert so_diags[0].is_grood(3) and not so_diags[0].is_brauer


def test_e03_so_functor_codomain_uses_psi_not_phi() -> None:
    """E3 (Thm 2.9): Grood image H_alpha is SO(n)-equivariant, NOT O(n)-equivariant (Psi != Phi)."""
    d = PartitionDiagram.from_blocks(k=2, l=1, blocks=[(1,), (2,), (3,)], one_indexed=True)
    gen = torch.Generator().manual_seed(303)
    v = torch.randn(3, 3, generator=gen, dtype=torch.float64)
    g_so = sample_group_element("SO", 3, generator=gen, dtype=torch.float64)
    g_ref = sample_group_element("O", 3, generator=gen, dtype=torch.float64, with_det=-1)

    torch.testing.assert_close(
        matrix_mult("SO", d, apply_group_action(g_so, v, 2), 3),
        apply_group_action(g_so, matrix_mult("SO", d, v, 3), 1),
        atol=1e-10,
        rtol=1e-10,
    )
    # Reflection flips sign, proving codomain map is Psi (SO(n)) not Phi (O(n))
    torch.testing.assert_close(
        matrix_mult("SO", d, apply_group_action(g_ref, v, 2), 3),
        -apply_group_action(g_ref, matrix_mult("SO", d, v, 3), 1),
        atol=1e-10,
        rtol=1e-10,
    )


def test_e04_so_functor_index_matching_d_alpha_to_h_alpha() -> None:
    """E4 (Thm 2.9): d_alpha maps to H_alpha (same index), not an arbitrary H_beta."""
    diags = generate_diagrams("SO", k=2, l=2, n=2)
    groods = [d for d in diags if d.is_grood(2)]
    assert len(groods) >= 2
    mats = [build_grood_matrix(d, n=2) for d in groods]
    # Each diagram's Algorithm 1 output must match its own H_alpha, not a different H_beta.
    gen = torch.Generator().manual_seed(404)
    v = torch.randn(2, 2, generator=gen, dtype=torch.float64)
    for idx, d in enumerate(groods):
        out = matrix_mult("SO", d, v, n=2)
        own = (mats[idx] @ v.reshape(-1)).reshape(2, 2)
        torch.testing.assert_close(out, own, atol=1e-12, rtol=1e-12)
        other_idx = (idx + 1) % len(groods)
        other = (mats[other_idx] @ v.reshape(-1)).reshape(2, 2)
        assert (out - other).abs().max() > 1e-3


def test_e05_so_step1_addition_count_typo() -> None:
    """E5 (App. C.3): Paper wrote n!/((n-s)!-1)*(n-s)!; true count is (n!/(n-s)!)*((n-s)!-1)."""
    # Use (k=2, l=1, n=3): b=0, d=0, s=1 => n-s=2
    d = PartitionDiagram.from_blocks(k=2, l=1, blocks=[(1,), (2,), (3,)], one_indexed=True)
    fl = compute_flops("SO", d, n=3)
    expected_adds = (math.factorial(3) // math.factorial(2)) * (math.factorial(2) - 1)
    assert fl.algo1_adds == expected_adds == 3
    # Literal paper typo evaluates to 3!/(2!-1)*2! = 12 (wrong by 4x)
    paper_typo_adds = (math.factorial(3) // (math.factorial(2) - 1)) * math.factorial(2)
    assert fl.algo1_adds != paper_typo_adds


def test_e06_so_step2_cost_is_zero_when_b_is_zero() -> None:
    """E6 (App. C.3): Step 2 contraction cost is 0 when b=0 (not O(n^{k+s-(n-s)-1}))."""
    # SO(3) (k=2, l=1) has d=0, b=0, s=1 -> only chi runs (6 mults, 0 Step-2 mults)
    d = PartitionDiagram.from_blocks(k=2, l=1, blocks=[(1,), (2,), (3,)], one_indexed=True)
    fl = compute_flops("SO", d, n=3)
    assert fl.b == 0
    assert fl.algo1_mults == math.factorial(3) == 6
    assert fl.opt_so_mults == math.factorial(3) == 6


def test_e07_sn_blocks_not_restricted_to_pairs() -> None:
    """E7 (App. E Steps 1 & 3): S_n top/bottom components are arbitrary blocks, not pairs."""
    # Bottom block of size 3: (4, 5, 6); top block of size 3: (1, 2, 3) (1-indexed)
    d = PartitionDiagram.from_blocks(k=3, l=3, blocks=[(1, 2, 3), (4, 5, 6)], one_indexed=True)
    fact = factor("Sn", d, n=3)
    assert len(fact.top_blocks[0]) == 3
    assert len(fact.bottom_blocks[0]) == 3
    v = torch.randn(3, 3, 3, dtype=torch.float64)
    torch.testing.assert_close(
        matrix_mult("Sn", d, v, n=3),
        naive_matrix_mult("Sn", d, v, n=3),
        atol=1e-12,
        rtol=1e-12,
    )


def test_e08_sn_step2_sum_starts_at_1_not_i() -> None:
    """E8 (App. E Step 2): Lower-bound summation runs j=1..d (all through-blocks), not j=i..d."""
    # Two through-blocks of size (2, 1) and (1, 2) -> output order = 3, input order = 3
    # If sum started at j=i, index offsets for block 2 would misalign axis positions.
    d = PartitionDiagram.from_blocks(
        k=3, l=3, blocks=[(1, 2, 4), (3, 5, 6)], one_indexed=True
    )
    gen = torch.Generator().manual_seed(808)
    v = torch.randn(3, 3, 3, generator=gen, dtype=torch.float64)
    torch.testing.assert_close(
        matrix_mult("Sn", d, v, n=3),
        naive_matrix_mult("Sn", d, v, n=3),
        atol=1e-12,
        rtol=1e-12,
    )


def test_e09_sn_dimension_n_distinct_from_product_index() -> None:
    """E9 (App. E Steps 2 & 3): Ambient dim n stays independent of block count / product index."""
    # Test n=4 with only 2 blocks (so block count != ambient dim n)
    d = PartitionDiagram.from_blocks(k=2, l=2, blocks=[(1, 3), (2, 4)], one_indexed=True)
    assert d.num_blocks == 2
    m = build_partition_matrix(d, n=4)
    assert m.shape == (4**2, 4**2)
    v = torch.randn(4, 4, dtype=torch.float64)
    torch.testing.assert_close(
        matrix_mult("Sn", d, v, n=4),
        (m @ v.reshape(-1)).reshape(4, 4),
        atol=1e-12,
        rtol=1e-12,
    )


def test_e10_through_order_top_vs_bottom_convention() -> None:
    """E10 (App. D.1/D.2 vs App. E): through_order='top' gives paper cycles; both evaluate identically."""
    d_o = PartitionDiagram.from_blocks(
        k=5, l=5, blocks=[(2, 4), (1, 10), (3, 9), (5, 8), (6, 7)], one_indexed=True
    )
    f_top = factor("O", d_o, through_order="top")
    f_bot = factor("O", d_o, through_order="bottom")
    assert format_perm_cycles(f_top.sigma_k) == "(1524)"
    assert format_perm_cycles(f_top.sigma_l) == "(1342)"
    # Bottom ordering changes the intermediate permutations but produces identical linear maps
    assert f_top.sigma_k != f_bot.sigma_k or f_top.sigma_l != f_bot.sigma_l

    v = torch.randn((2,) * 5, dtype=torch.float64)
    torch.testing.assert_close(
        matrix_mult("O", d_o, v, n=2, through_order="top"),
        matrix_mult("O", d_o, v, n=2, through_order="bottom"),
        atol=1e-12,
        rtol=1e-12,
    )


def test_so_refined_cost_model_consistency() -> None:
    """Verify refined SO(n) cost model tracks FLOPs, bytes, launches, and roofline timing."""
    # B-first regime: SO(3), d=1, b=3, s=3
    m_b = estimate_so_cost_model(
        n=3, b=3, d=1, s=3, batch_size=16, peak_gflops=100.0, bandwidth_gbps=50.0, tau_launch_ms=0.01
    )
    assert m_b.mult_winner == "b_first"
    assert m_b.byte_winner == "b_first"
    assert m_b.pred_winner == "b_first"
    assert m_b.chi_first_launches == m_b.b_first_launches == 4
    assert m_b.chi_first_pred_ms is not None and m_b.b_first_pred_ms is not None

    # chi-first regime: SO(4), d=0, b=1, s=0
    m_c = estimate_so_cost_model(
        n=4, b=1, d=0, s=0, batch_size=8, peak_gflops=100.0, bandwidth_gbps=50.0, tau_launch_ms=0.01
    )
    assert m_c.mult_winner == "chi_first"
    assert m_c.byte_winner == "chi_first"
    assert m_c.pred_winner == "chi_first"
