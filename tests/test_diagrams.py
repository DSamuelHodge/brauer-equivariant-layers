"""Tests for diagram generation, validation, planarity, composition, and tensor product."""

import math

import pytest

from brauer_equivariant import (
    Group,
    PartitionDiagram,
    double_factorial,
    generate_brauer_diagrams,
    generate_diagrams,
    generate_grood_diagrams,
    generate_partition_diagrams,
)


def _bell_number(m: int) -> int:
    bell = [[0] * (m + 1) for _ in range(m + 1)]
    bell[0][0] = 1
    for i in range(1, m + 1):
        bell[i][0] = bell[i - 1][i - 1]
        for j in range(1, i + 1):
            bell[i][j] = bell[i - 1][j - 1] + bell[i][j - 1]
    return bell[m][0]


@pytest.mark.parametrize("k,l", [(0, 0), (1, 1), (2, 0), (0, 2), (2, 2), (3, 1), (3, 3)])
def test_brauer_diagram_counts(k: int, l: int) -> None:
    diags = generate_brauer_diagrams(k, l)
    expected = double_factorial(k + l - 1) if (k + l) % 2 == 0 else 0
    assert len(diags) == expected
    assert len(set(diags)) == expected
    for d in diags:
        assert d.is_brauer
        assert d.is_valid_for(Group.O)
        assert d.is_valid_for(Group.SP, n=4)


@pytest.mark.parametrize("k,l", [(1, 0), (2, 1), (3, 2)])
def test_brauer_odd_empty(k: int, l: int) -> None:
    assert generate_brauer_diagrams(k, l) == []


@pytest.mark.parametrize(
    "n,k,l",
    [(1, 1, 0), (1, 0, 1), (2, 1, 1), (2, 2, 2), (3, 3, 0), (3, 2, 1), (3, 3, 2), (4, 2, 2)],
)
def test_grood_diagram_counts(n: int, k: int, l: int) -> None:
    diags = generate_grood_diagrams(k, l, n)
    expected = math.comb(k + l, n) * double_factorial(k + l - n - 1)
    assert len(diags) == expected
    assert len(set(diags)) == expected
    for d in diags:
        assert d.is_grood(n)
        assert d.is_valid_for(Group.SO, n=n)


@pytest.mark.parametrize("k,l", [(0, 0), (1, 1), (2, 1), (2, 2), (3, 2)])
def test_partition_diagram_bell_counts(k: int, l: int) -> None:
    diags = generate_partition_diagrams(k, l)
    assert len(diags) == _bell_number(k + l)
    assert len(set(diags)) == _bell_number(k + l)


def test_partition_max_blocks_restriction() -> None:
    diags_n2 = generate_diagrams("Sn", k=2, l=2, n=2)
    assert all(d.num_blocks <= 2 for d in diags_n2)
    # Stirling S(4,1) + S(4,2) = 1 + 7 = 8
    assert len(diags_n2) == 8


def test_validation_rejects_invalid_sp_n() -> None:
    with pytest.raises(ValueError):
        generate_diagrams("Sp", k=1, l=1, n=3)
    with pytest.raises(ValueError):
        generate_diagrams("Sp", k=1, l=1, n=1)


def test_planarity_check() -> None:
    # Identity (2, 2) is planar; swap (2, 2) is NOT planar.
    id2 = PartitionDiagram.from_blocks(k=2, l=2, blocks=[(1, 3), (2, 4)], one_indexed=True)
    swap2 = PartitionDiagram.from_blocks(k=2, l=2, blocks=[(1, 4), (2, 3)], one_indexed=True)
    cup_cap = PartitionDiagram.from_blocks(k=2, l=2, blocks=[(1, 2), (3, 4)], one_indexed=True)
    assert id2.is_planar()
    assert not swap2.is_planar()
    assert cup_cap.is_planar()


def test_diagram_compose_loop() -> None:
    cap = PartitionDiagram.from_blocks(k=2, l=0, blocks=[(1, 2)], one_indexed=True)
    cup = PartitionDiagram.from_blocks(k=0, l=2, blocks=[(1, 2)], one_indexed=True)
    comp, loops = cap.compose(cup)
    assert comp.k == 0 and comp.l == 0
    assert loops == 1


def test_diagram_tensor_product() -> None:
    id1 = PartitionDiagram.from_blocks(k=1, l=1, blocks=[(1, 2)], one_indexed=True)
    cup = PartitionDiagram.from_blocks(k=0, l=2, blocks=[(1, 2)], one_indexed=True)
    prod = cup.tensor(id1)
    assert prod.k == 1 and prod.l == 3
    assert prod.to_paper_blocks() == ((1, 2), (3, 4))
    assert prod.is_planar()
