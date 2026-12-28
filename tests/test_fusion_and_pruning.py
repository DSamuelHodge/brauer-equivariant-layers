"""Tests for signed monoidal composition, multi-layer diagram fusion, lazy Gram-Cholesky,
and symmetry-aware diagram pruning (Phase 2).
"""

import pytest
import torch

from brauer_equivariant import (
    EquivariantLinear,
    build_equivariant_matrix,
    build_partition_matrix,
    fuse_equivariant_layers,
    generate_diagrams,
    lazy_gram_cholesky_reduce,
    prune_diagrams_for_symmetry,
    reduce_diagram_basis,
)


@pytest.mark.parametrize(
    "group,n,k,m,l,signed_cap",
    [
        ("O", 3, 2, 2, 2, False),
        ("O", 2, 2, 0, 2, False),
        ("Sp", 2, 2, 2, 2, False),
        ("Sp", 2, 2, 2, 2, True),
        ("Sp", 4, 2, 2, 2, False),
        ("Sp", 4, 2, 2, 2, True),
        ("Sp", 4, 3, 1, 3, True),
        ("Sn", 3, 2, 2, 2, False),
    ],
)
def test_compose_signed_matches_dense_matmul(
    group: str, n: int, k: int, m: int, l: int, signed_cap: bool
) -> None:
    d1s = generate_diagrams(group, k=k, l=m, n=n)
    d2s = generate_diagrams(group, k=m, l=l, n=n)
    for d2 in d2s:
        m2 = build_equivariant_matrix(group, d2, n=n, signed_cap=signed_cap, dtype=torch.float64)
        for d1 in d1s:
            m1 = build_equivariant_matrix(group, d1, n=n, signed_cap=signed_cap, dtype=torch.float64)
            comp, coeff = d2.compose_signed(d1, n=n, group=group, signed_cap=signed_cap)
            if group == "Sn":
                mc = build_partition_matrix(comp, n=n, dtype=torch.float64)
            else:
                mc = build_equivariant_matrix(group, comp, n=n, signed_cap=signed_cap, dtype=torch.float64)
            torch.testing.assert_close(m2 @ m1, coeff * mc, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize(
    "group,n,k,m,l,signed_cap,reduce_opt",
    [
        ("O", 3, 2, 2, 2, False, False),
        ("O", 2, 3, 3, 3, False, "gram_safe_svd"),
        ("Sp", 4, 2, 2, 2, False, False),
        ("Sp", 4, 2, 2, 2, True, False),
        ("Sp", 2, 3, 3, 3, True, "lazy_gram_cholesky"),
        ("Sn", 3, 2, 2, 2, False, False),
    ],
)
def test_fuse_equivariant_layers_matches_sequential(
    group: str, n: int, k: int, m: int, l: int, signed_cap: bool, reduce_opt
) -> None:
    torch.manual_seed(7)
    l1 = EquivariantLinear(group, n=n, k=k, l=m, in_channels=2, out_channels=3, bias=True, signed_cap=signed_cap).double()
    l2 = EquivariantLinear(group, n=n, k=m, l=l, in_channels=3, out_channels=2, bias=True, signed_cap=signed_cap).double()
    fused, stats = fuse_equivariant_layers(l1, l2, reduce_basis=reduce_opt, return_stats=True)

    assert stats.pre_merge_terms == l1.num_basis * l2.num_basis
    assert stats.post_merge_diagrams <= stats.pre_merge_terms
    assert stats.post_reduce_diagrams <= stats.post_threshold_diagrams

    x = torch.randn(4, 2, *((n,) * k), dtype=torch.float64)
    y_seq = l2(l1(x))
    y_fus = fused(x)
    torch.testing.assert_close(y_fus, y_seq, atol=1e-10, rtol=1e-10)


def test_lazy_gram_cholesky_matches_gram_safe_svd() -> None:
    for group, n, k, l, expected_r in [
        ("O", 2, 3, 3, 10),
        ("O", 2, 4, 4, 35),
        ("Sp", 2, 3, 3, 5),
        ("Sp", 2, 4, 4, 14),
    ]:
        r_lazy = lazy_gram_cholesky_reduce(group, k, l, n, signed_cap=(group == "Sp"))
        r_gram = reduce_diagram_basis(group, k, l, n, method="gram_safe_svd", signed_cap=(group == "Sp"))
        assert r_lazy.rank == r_gram.rank == expected_r
        assert len(r_lazy.selected_indices) == expected_r


def test_prune_diagrams_for_symmetry() -> None:
    diags = generate_diagrams("O", k=2, l=2, n=3)
    assert len(diags) == 3
    # Traceless symmetric input -> traceless symmetric output kills the trace*I diagram!
    kept_tr = prune_diagrams_for_symmetry("O", diags, n=3, input_symmetry="traceless", output_symmetry="traceless")
    assert len(kept_tr) == 2
    # Skew-symmetric input -> skew-symmetric output kills trace*I!
    kept_sk = prune_diagrams_for_symmetry("O", diags, n=3, input_symmetry="skew", output_symmetry="skew")
    assert len(kept_sk) == 2
    # Skew input -> symmetric output yields ZERO surviving diagrams!
    kept_zero = prune_diagrams_for_symmetry("O", diags, n=3, input_symmetry="skew", output_symmetry="sym")
    assert len(kept_zero) == 0
