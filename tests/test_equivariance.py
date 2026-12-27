"""Group equivariance, anti-equivariance, and symmetry-separation tests."""

import pytest
import torch

from brauer_equivariant import (
    EquivariantLinear,
    EquivariantMLP,
    PartitionDiagram,
    apply_group_action,
    generate_diagrams,
    matrix_mult,
    sample_group_element,
)


@pytest.mark.parametrize(
    "group,n,k,l",
    [
        ("O", 3, 2, 2),
        ("O", 3, 3, 1),
        ("O", 3, 0, 2),
        ("Sp", 2, 2, 2),
        ("Sp", 4, 2, 2),
        ("Sp", 4, 3, 1),
        ("SO", 2, 1, 1),
        ("SO", 3, 2, 1),
        ("SO", 3, 1, 2),
        ("SO", 3, 3, 2),
        ("SO", 3, 0, 3),
        ("Sn", 3, 2, 2),
        ("Sn", 4, 3, 2),
    ],
)
def test_single_diagram_equivariance(group: str, n: int, k: int, l: int) -> None:
    gen = torch.Generator().manual_seed(2025)
    v = torch.randn((n,) * k, generator=gen, dtype=torch.float64)
    g = sample_group_element(group, n, generator=gen, dtype=torch.float64)
    gv = apply_group_action(g, v, k)

    for d in generate_diagrams(group, k, l, n):
        lhs = matrix_mult(group, d, gv, n)
        rhs = apply_group_action(g, matrix_mult(group, d, v, n), l)
        torch.testing.assert_close(lhs, rhs, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize(
    "group,n,k,l",
    [
        ("O", 3, 2, 2),
        ("Sp", 4, 2, 2),
        ("SO", 3, 2, 1),
        ("SO", 3, 1, 2),
        ("Sn", 3, 2, 2),
    ],
)
def test_nn_module_layer_equivariance(group: str, n: int, k: int, l: int) -> None:
    torch.manual_seed(0)
    layer = EquivariantLinear(
        group=group, n=n, k=k, l=l, in_channels=3, out_channels=4, bias=True
    ).double()
    gen = torch.Generator().manual_seed(11)
    x = torch.randn(5, 3, *((n,) * k), generator=gen, dtype=torch.float64)
    g = sample_group_element(group, n, generator=gen, dtype=torch.float64)

    lhs = layer(apply_group_action(g, x, k))
    rhs = apply_group_action(g, layer(x), l)
    torch.testing.assert_close(lhs, rhs, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize(
    "group,n,orders,channels",
    [
        ("O", 3, [2, 2, 0], [2, 3, 2]),
        ("SO", 3, [2, 1, 2], [2, 3, 2]),
        ("Sp", 4, [2, 2, 0], [2, 3, 2]),
        ("Sn", 3, [2, 2, 1], [2, 3, 2]),
    ],
)
def test_equivariant_mlp_equivariance(
    group: str, n: int, orders: list[int], channels: list[int]
) -> None:
    torch.manual_seed(5)
    mlp = EquivariantMLP(group=group, n=n, orders=orders, channels=channels, bias=True).double()
    gen = torch.Generator().manual_seed(13)
    x = torch.randn(4, channels[0], *((n,) * orders[0]), generator=gen, dtype=torch.float64)
    g = sample_group_element(group, n, generator=gen, dtype=torch.float64)

    lhs = mlp(apply_group_action(g, x, orders[0]))
    rhs = apply_group_action(g, mlp(x), orders[-1])
    torch.testing.assert_close(lhs, rhs, atol=1e-10, rtol=1e-10)


def test_so3_grood_anti_equivariant_under_reflection() -> None:
    """H_alpha is SO(n)-equivariant (det=+1) and ANTI-equivariant for det=-1 in O(n)."""
    # Cross product diagram: (k=2, l=1) in SO(3)
    d = PartitionDiagram.from_blocks(k=2, l=1, blocks=[(1,), (2,), (3,)], one_indexed=True)
    gen = torch.Generator().manual_seed(77)
    v = torch.randn(3, 3, generator=gen, dtype=torch.float64)

    g_pos = sample_group_element("O", 3, generator=gen, dtype=torch.float64, with_det=+1)
    g_neg = sample_group_element("O", 3, generator=gen, dtype=torch.float64, with_det=-1)

    lhs_pos = matrix_mult("SO", d, apply_group_action(g_pos, v, 2), 3)
    rhs_pos = apply_group_action(g_pos, matrix_mult("SO", d, v, 3), 1)
    torch.testing.assert_close(lhs_pos, rhs_pos, atol=1e-10, rtol=1e-10)

    lhs_neg = matrix_mult("SO", d, apply_group_action(g_neg, v, 2), 3)
    rhs_neg = apply_group_action(g_neg, matrix_mult("SO", d, v, 3), 1)
    torch.testing.assert_close(lhs_neg, -rhs_neg, atol=1e-10, rtol=1e-10)


def test_sp_not_o_equivariant() -> None:
    """Symplectic cap diagram is Sp(4)-equivariant but NOT O(4)-equivariant."""
    cap = PartitionDiagram.from_blocks(k=2, l=0, blocks=[(1, 2)], one_indexed=True)
    gen = torch.Generator().manual_seed(3)
    v = torch.randn(4, 4, generator=gen, dtype=torch.float64)
    g_o = sample_group_element("O", 4, generator=gen, dtype=torch.float64)
    diff = (matrix_mult("Sp", cap, apply_group_action(g_o, v, 2), 4) - matrix_mult("Sp", cap, v, 4)).abs()
    assert diff > 1e-2


def test_sn_not_o_equivariant() -> None:
    """A partition diagram with a size-3 block is S_3-equivariant but NOT O(3)-equivariant."""
    d = PartitionDiagram.from_blocks(k=2, l=1, blocks=[(1, 2, 3)], one_indexed=True)
    gen = torch.Generator().manual_seed(4)
    v = torch.randn(3, 3, generator=gen, dtype=torch.float64)
    g_o = sample_group_element("O", 3, generator=gen, dtype=torch.float64)
    lhs = matrix_mult("Sn", d, apply_group_action(g_o, v, 2), 3)
    rhs = apply_group_action(g_o, matrix_mult("Sn", d, v, 3), 1)
    assert (lhs - rhs).abs().max() > 1e-2
