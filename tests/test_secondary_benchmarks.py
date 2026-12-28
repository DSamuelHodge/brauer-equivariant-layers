"""Smoke & exactness tests for the staged Cartesian and S_n beyond-1-WL benchmarks."""

import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(_ROOT / "examples"))

from bench_high_order_cartesian import (
    BrauerDeg4Nonlinear,
    degree4_linear_invariant,
    degree4_nonlinear_invariant,
)
from bench_sn_beyond_1wl import (
    BrauerSn2IGN,
    canonical_1wl_pairs,
    triangle_and_c4_counts,
)
from brauer_equivariant import apply_group_action, sample_group_element


def test_degree4_invariants_and_brauer_equivariance() -> None:
    torch.manual_seed(0)
    x = torch.randn(3, 1, 3, 3, 3, 3, dtype=torch.float64)
    g = sample_group_element("O", 3, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    gx = apply_group_action(g, x, k=4)
    torch.testing.assert_close(degree4_linear_invariant(gx[:, 0]), degree4_linear_invariant(x[:, 0]), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(degree4_nonlinear_invariant(gx[:, 0]), degree4_nonlinear_invariant(x[:, 0]), atol=1e-10, rtol=1e-10)

    model = BrauerDeg4Nonlinear(n=3, hidden=4).double()
    torch.testing.assert_close(model(gx), model(x), atol=1e-10, rtol=1e-10)


def test_sn_subgraph_counts_and_2ign_equivariance() -> None:
    pairs = canonical_1wl_pairs()
    # C6 has 0 triangles, 0 C4; K3+K3 has 2 triangles, 0 C4
    (_, c6, k3k3), (_, k33, prism) = pairs
    tri_c6, c4_c6 = triangle_and_c4_counts(c6.unsqueeze(0))
    tri_k3, c4_k3 = triangle_and_c4_counts(k3k3.unsqueeze(0))
    assert tri_c6.item() == 0.0 and tri_k3.item() == 2.0
    assert c4_c6.item() == 0.0 and c4_k3.item() == 0.0

    # K_{3,3} has 0 triangles, 9 four-cycles; prism has 2 triangles, 3 four-cycles
    tri_k33, c4_k33 = triangle_and_c4_counts(k33.unsqueeze(0))
    tri_pr, c4_pr = triangle_and_c4_counts(prism.unsqueeze(0))
    assert tri_k33.item() == 0.0 and tri_pr.item() == 2.0
    assert c4_k33.item() == 9.0 and c4_pr.item() == 3.0

    # Exact S_6 invariance of BrauerSn2IGN
    model = BrauerSn2IGN(n=6, hidden=4, out_dim=1).double()
    g_p = sample_group_element("Sn", 6, generator=torch.Generator().manual_seed(9), dtype=torch.float64)
    a = c6.unsqueeze(0).double()
    pa = apply_group_action(g_p, a, k=2)
    torch.testing.assert_close(model(pa), model(a), atol=1e-10, rtol=1e-10)
