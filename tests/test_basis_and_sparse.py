"""Tests for Safe-SVD vs standard SVD, Gram/SVD minimal-basis reduction, and sparse top-pair outputs."""

import pytest
import torch

from brauer_equivariant import (
    EquivariantLinear,
    PartitionDiagram,
    apply_group_action,
    build_equivariant_matrix,
    compute_diagram_gram,
    generate_diagrams,
    matrix_mult,
    reduce_diagram_basis,
    safe_svd,
    sample_group_element,
    standard_svd,
)


@pytest.mark.parametrize(
    "group,n,k,l,signed_cap",
    [
        ("O", 2, 2, 2, False),
        ("O", 3, 3, 1, False),
        ("O", 2, 3, 3, False),
        ("Sp", 2, 2, 2, False),
        ("Sp", 2, 2, 2, True),
        ("Sp", 4, 2, 2, False),
        ("Sp", 4, 2, 2, True),
        ("Sp", 2, 3, 1, True),
        ("Sn", 3, 2, 2, False),
        ("Sn", 2, 3, 1, False),
    ],
)
def test_analytic_gram_matches_dense_gram(
    group: str, n: int, k: int, l: int, signed_cap: bool
) -> None:
    diags = generate_diagrams(group, k, l, n)
    g_analytic = compute_diagram_gram(group, diags, n, signed_cap=signed_cap, method="analytic")
    g_dense = compute_diagram_gram(group, diags, n, signed_cap=signed_cap, method="dense")
    torch.testing.assert_close(g_analytic, g_dense, atol=1e-11, rtol=1e-11)


def test_safe_svd_edge_cases_and_extreme_scaling() -> None:
    # Empty matrix
    u, s, vh, info = safe_svd(torch.empty(0, 4), return_info=True)
    assert info == "empty" and s.numel() == 0 and u.shape == (0, 0) and vh.shape == (0, 4)

    # All-zero matrix
    u, s, vh, info = safe_svd(torch.zeros(4, 3), return_info=True)
    assert info == "zero" and (s == 0).all()

    # Non-finite input raises cleanly
    bad = torch.eye(3)
    bad[1, 1] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        safe_svd(bad)

    # Extreme scale in float32 (would overflow/underflow in naive squaring / Gram)
    torch.manual_seed(0)
    base = torch.randn(5, 4, dtype=torch.float32)
    for scale in (1e22, 1e-22):
        a = base * scale
        u, s, vh, drv = safe_svd(a, use_double=True, return_info=True)
        assert torch.isfinite(u).all() and torch.isfinite(s).all() and torch.isfinite(vh).all()
        recon = (u * s.unsqueeze(0)) @ vh
        rel_err = (recon - a).norm() / a.norm()
        assert rel_err < 1e-5, f"scale={scale}, driver={drv}, rel_err={rel_err}"


def test_safe_svd_backward_finite_on_repeated_and_zero_singular_values() -> None:
    # Construct matrix with exact repeated singular values (2, 2, 0)
    a_std = torch.diag(torch.tensor([2.0, 2.0, 0.0], dtype=torch.float64)).requires_grad_(True)
    u_std, s_std, vh_std = standard_svd(a_std)
    loss_std = (u_std[:, 0] ** 2).sum() + (vh_std[1, :] ** 2).sum()
    loss_std.backward()
    assert not torch.isfinite(a_std.grad).all(), "Expected standard SVD backward NaN on repeated singular values"

    a_safe = torch.diag(torch.tensor([2.0, 2.0, 0.0], dtype=torch.float64)).requires_grad_(True)
    u_safe, s_safe, vh_safe = safe_svd(a_safe)
    loss_safe = (u_safe[:, 0] ** 2).sum() + (vh_safe[1, :] ** 2).sum()
    loss_safe.backward()
    assert torch.isfinite(a_safe.grad).all()

    # Gradcheck on well-separated rectangular matrix
    torch.manual_seed(42)
    a_gc = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x: (safe_svd(x)[0] * safe_svd(x)[1].unsqueeze(0)) @ safe_svd(x)[2],
        (a_gc,),
        eps=1e-6,
        atol=1e-4,
    )


@pytest.mark.parametrize(
    "group,n,k,l,expected_rank",
    [
        ("O", 2, 3, 3, 10),    # 15 diagrams -> rank 10 (dim End_{O(2)}((R^2)^{⊗3}))
        ("Sp", 2, 2, 2, 2),    # 3 diagrams -> rank 2 (overcomplete even at k=l=2)
        ("SO", 2, 2, 2, 6),    # Brauer+Grood overcomplete at n=2
        ("O", 2, 4, 4, 35),    # 105 diagrams -> rank 35 (3x reduction!)
        ("Sn", 3, 2, 2, 15),   # Bell(4)=15 partition diagrams, all <= 3 blocks? Wait: 14!
    ],
)
def test_reduce_diagram_basis_methods_agree_and_span_same_space(
    group: str, n: int, k: int, l: int, expected_rank: int
) -> None:
    if group == "Sn":
        # S_3 has only diagrams with <= 3 blocks: B(4) - 1 = 14, all linearly independent
        expected_rank = len(generate_diagrams("Sn", k, l, n))

    methods = ["safe_svd", "svd", "gram_safe_svd", "gram_svd", "gram_eigh"]
    results = {}
    for m in methods:
        if group == "SO" and m.startswith("gram_"):
            # compute_diagram_gram falls back cleanly to dense for SO(n)
            pass
        r = reduce_diagram_basis(group, k, l, n, method=m)
        results[m] = r
        assert r.rank == expected_rank, f"{group}({n}) ({k},{l}) method={m}: got rank {r.rank}, expected {expected_rank}"
        assert len(r.selected_indices) == r.rank

    # Confirm the selected subset spans the exact same subspace as all diagrams
    all_diags = generate_diagrams(group, k, l, n)
    full_mat = torch.stack(
        [build_equivariant_matrix(group, d, n, dtype=torch.float64).reshape(-1) for d in all_diags],
        dim=0,
    )
    sub_mat = full_mat[list(results["safe_svd"].selected_indices)]
    # Least-squares projection of every diagram onto the reduced subset must have ~0 residual
    coeffs = torch.linalg.lstsq(sub_mat.T, full_mat.T).solution
    recon = (sub_mat.T @ coeffs).T
    torch.testing.assert_close(recon, full_mat, atol=1e-10, rtol=1e-10)


def test_equivariant_linear_reduce_basis_preserves_equivariance_and_output() -> None:
    torch.manual_seed(7)
    layer = EquivariantLinear("O", n=2, k=3, l=3, in_channels=2, out_channels=3, bias=True, reduce_basis="safe_svd").double()
    assert layer.full_num_basis == 15
    assert layer.num_basis == 10
    assert layer.basis_reduction is not None and layer.basis_reduction.removed_count == 5

    gen = torch.Generator().manual_seed(9)
    x = torch.randn(3, 2, 2, 2, 2, generator=gen, dtype=torch.float64)
    g = sample_group_element("O", 2, generator=gen, dtype=torch.float64)
    lhs = layer(apply_group_action(g, x, 3))
    rhs = apply_group_action(g, layer(x), 3)
    torch.testing.assert_close(lhs, rhs, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize(
    "group,n,diagram,signed_cap",
    [
        ("O", 4, PartitionDiagram.from_blocks(k=2, l=4, blocks=[(0, 1), (2, 3), (4, 5)]), False),
        ("O", 3, PartitionDiagram.from_blocks(k=2, l=4, blocks=[(0, 2), (1, 3), (4, 5)]), False),
        ("Sp", 4, PartitionDiagram.from_blocks(k=2, l=4, blocks=[(0, 1), (2, 4), (3, 5)]), False),
        ("Sp", 4, PartitionDiagram.from_blocks(k=2, l=4, blocks=[(0, 1), (2, 4), (3, 5)]), True),
        ("SO", 3, PartitionDiagram.from_blocks(k=2, l=5, blocks=[(0, 1), (2,), (3,), (4,), (5, 6)]), False),
        ("Sn", 3, PartitionDiagram.from_blocks(k=2, l=4, blocks=[(0, 1), (2, 3, 4), (5,)]), False),
        ("Sn", 3, PartitionDiagram.from_blocks(k=2, l=4, blocks=[(0, 1), (2, 3), (4, 5)]), False),
    ],
)
def test_sparse_top_pair_output_matches_dense_and_inner_product(
    group: str, n: int, diagram: PartitionDiagram, signed_cap: bool
) -> None:
    torch.manual_seed(19)
    v = torch.randn(3, *((n,) * diagram.k), dtype=torch.float64)
    dense = matrix_mult(group, diagram, v, n, signed_cap=signed_cap, sparse_output=False)
    sparse = matrix_mult(group, diagram, v, n, signed_cap=signed_cap, sparse_output=True)

    assert sparse.dense_shape == dense.shape
    torch.testing.assert_close(sparse.to_dense(), dense, atol=1e-12, rtol=1e-12)
    assert sparse.compression_ratio >= float(n)

    target = torch.randn_like(dense)
    ip_ref = (dense * target).reshape(3, -1).sum(dim=-1)
    ip_sparse = sparse.inner_product(target)
    torch.testing.assert_close(ip_sparse, ip_ref, atol=1e-11, rtol=1e-11)
