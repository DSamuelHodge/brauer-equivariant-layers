"""Tests for nn.Module layers: backend parity, autograd gradcheck, and training convergence."""

import pytest
import torch

from brauer_equivariant import (
    EquivariantLinear,
    EquivariantMLP,
    OrthogonalAlgebraicLayer,
    OrthogonalLinear,
    PartitionDiagram,
    SpecialOrthogonalLinear,
    SymmetricLinear,
    SymplecticAlgebraicLayer,
    SymplecticChannelMixingActivation,
    SymplecticInvariantActivation,
    SymplecticLinear,
    apply_group_action,
    matrix_mult,
    sample_group_element,
    symplectic_form,
)


@pytest.mark.parametrize(
    "group,n,k,l",
    [
        ("O", 3, 2, 2),
        ("Sp", 2, 2, 2),
        ("SO", 3, 2, 1),
        ("SO", 3, 3, 2),
        ("Sn", 3, 2, 2),
    ],
)
def test_layer_algorithm1_matches_dense_and_grads(group: str, n: int, k: int, l: int) -> None:
    torch.manual_seed(42)
    layer_algo = EquivariantLinear(
        group=group, n=n, k=k, l=l, in_channels=2, out_channels=3, bias=True, backend="algorithm1"
    ).double()
    layer_dense = EquivariantLinear(
        group=group, n=n, k=k, l=l, in_channels=2, out_channels=3, bias=True, backend="dense"
    ).double()
    layer_dense.load_state_dict(layer_algo.state_dict())

    x1 = torch.randn(4, 2, *((n,) * k), dtype=torch.float64, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y1 = layer_algo(x1)
    y2 = layer_dense(x2)
    torch.testing.assert_close(y1, y2, atol=1e-12, rtol=1e-12)

    target = torch.randn_like(y1)
    ((y1 - target) ** 2).mean().backward()
    ((y2 - target) ** 2).mean().backward()

    torch.testing.assert_close(x1.grad, x2.grad, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(layer_algo.weight.grad, layer_dense.weight.grad, atol=1e-12, rtol=1e-12)
    if layer_algo.bias_weight is not None:
        torch.testing.assert_close(
            layer_algo.bias_weight.grad, layer_dense.bias_weight.grad, atol=1e-12, rtol=1e-12
        )


def test_autograd_gradcheck_all_groups() -> None:
    torch.manual_seed(0)
    cases = [
        ("O", PartitionDiagram.from_blocks(k=4, l=2, blocks=[(1, 2), (3, 4), (5, 6)], one_indexed=True), 2, {}),
        ("Sp", PartitionDiagram.from_blocks(k=4, l=2, blocks=[(1, 2), (3, 4), (5, 6)], one_indexed=True), 2, {}),
        ("Sp", PartitionDiagram.from_blocks(k=4, l=2, blocks=[(1, 2), (3, 4), (5, 6)], one_indexed=True), 2, {"signed_cap": True}),
        ("SO", PartitionDiagram.from_blocks(k=3, l=2, blocks=[(1,), (2, 3), (4,), (5,)], one_indexed=True), 3, {"contract_before_chi": False}),
        ("SO", PartitionDiagram.from_blocks(k=3, l=2, blocks=[(1,), (2, 3), (4,), (5,)], one_indexed=True), 3, {"contract_before_chi": True}),
        ("SO", PartitionDiagram.from_blocks(k=4, l=2, blocks=[(1,), (2, 3), (4,), (5, 6)], one_indexed=True), 2, {"contract_before_chi": False}),
        ("SO", PartitionDiagram.from_blocks(k=4, l=2, blocks=[(1,), (2, 3), (4,), (5, 6)], one_indexed=True), 2, {"contract_before_chi": True}),
        ("Sn", PartitionDiagram.from_blocks(k=3, l=3, blocks=[(1, 2), (3, 4, 5), (6,)], one_indexed=True), 3, {}),
    ]
    for grp, d, n, kwargs in cases:
        v = torch.randn((2,) + (n,) * d.k, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda x: matrix_mult(grp, d, x, n, **kwargs), (v,), eps=1e-6, atol=1e-4
        )


def test_subclass_wrappers() -> None:
    o_lin = OrthogonalLinear(n=3, k=2, l=0, in_channels=2, out_channels=3)
    sp_lin = SymplecticLinear(n=2, k=2, l=2, in_channels=2, out_channels=2)
    so_lin = SpecialOrthogonalLinear(n=3, k=2, l=1, in_channels=2, out_channels=2)
    sn_lin = SymmetricLinear(n=3, k=2, l=2, in_channels=2, out_channels=2)

    assert o_lin(torch.randn(4, 2, 3, 3)).shape == (4, 3)
    assert sp_lin(torch.randn(4, 2, 2, 2)).shape == (4, 2, 2, 2)
    assert so_lin(torch.randn(4, 2, 3, 3)).shape == (4, 2, 3)
    assert sn_lin(torch.randn(4, 2, 3, 3)).shape == (4, 2, 3, 3)


def test_training_so3_cross_product_task() -> None:
    """Train a tiny SO(3)-equivariant layer to recover the cross product u x v."""
    torch.manual_seed(0)
    layer = SpecialOrthogonalLinear(n=3, k=2, l=1, in_channels=1, out_channels=1, bias=False)
    opt = torch.optim.Adam(layer.parameters(), lr=0.1)

    u = torch.randn(32, 3)
    v = torch.randn(32, 3)
    x = torch.einsum("bi,bj->bij", u, v).unsqueeze(1)  # (32, 1, 3, 3)
    y = torch.linalg.cross(u, v).unsqueeze(1)  # (32, 1, 3)

    init_loss = ((layer(x) - y) ** 2).mean().item()
    for _ in range(150):
        opt.zero_grad()
        loss = ((layer(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
    final_loss = ((layer(x) - y) ** 2).mean().item()
    assert final_loss < 1e-6 * max(init_loss, 1.0)


def test_training_o3_invariant_mlp() -> None:
    """Train an O(3)-equivariant MLP on a matrix trace + Frobenius norm target."""
    torch.manual_seed(1)
    model = EquivariantMLP(group="O", n=3, orders=[2, 2, 0], channels=[1, 4, 1], bias=True)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)

    x = torch.randn(40, 1, 3, 3)
    traces = torch.einsum("bii->b", x[:, 0]).unsqueeze(1)
    y = 2.0 * traces - 1.0

    init_loss = ((model(x) - y) ** 2).mean().item()
    for _ in range(120):
        opt.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
    final_loss = ((model(x) - y) ** 2).mean().item()
    assert final_loss < 0.05 * init_loss


def test_benchmark_device_fallback() -> None:
    """get_device and benchmark_diagram safely fall back to CPU if CUDA is unavailable."""
    from brauer_equivariant import benchmark_diagram, get_device

    dev = get_device(prefer_cuda=True)
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert dev.type == expected
    assert get_device(prefer_cuda=False).type == "cpu"

    d = PartitionDiagram.from_blocks(k=2, l=0, blocks=[(1, 2)], one_indexed=True)
    res = benchmark_diagram("O", d, n=3, device="cuda", warmup=1, repeats=2)
    assert res["device"] == expected
    assert res["algorithm1_ms"] >= 0.0


@pytest.mark.parametrize("n,k,use_full_gram", [(2, 1, False), (4, 1, True), (4, 2, False), (4, 2, True), (2, 3, False)])
def test_symplectic_invariant_activation_equivariance_and_omega(n: int, k: int, use_full_gram: bool) -> None:
    torch.manual_seed(123)
    act = SymplecticInvariantActivation(k=k, channels=3, n=n, use_full_gram=use_full_gram).double()
    gen = torch.Generator().manual_seed(456)
    x = torch.randn(4, 3, *((n,) * k), generator=gen, dtype=torch.float64)
    g = sample_group_element("Sp", n, generator=gen, dtype=torch.float64)

    # Verify matrix-free _apply_omega_tensor matches explicit Omega^{⊗k} contraction
    omega = symplectic_form(n, dtype=torch.float64)
    ox_fast = SymplecticInvariantActivation._apply_omega_tensor(x, k, n)
    ox_ref = apply_group_action(omega, x, k)
    torch.testing.assert_close(ox_fast, ox_ref, atol=1e-13, rtol=1e-13)

    # Exact Sp(n)-equivariance (batched and unbatched)
    lhs = act(apply_group_action(g, x, k))
    rhs = apply_group_action(g, act(x), k)
    torch.testing.assert_close(lhs, rhs, atol=1e-10, rtol=1e-10)

    x_unbatched = x[0]
    torch.testing.assert_close(
        act(apply_group_action(g, x_unbatched, k)),
        apply_group_action(g, act(x_unbatched), k),
        atol=1e-10,
        rtol=1e-10,
    )

    # Verify genuine nonlinearity: f(2x) != 2f(x)
    assert (act(2.0 * x) - 2.0 * act(x)).abs().max() > 1e-3


def test_symplectic_activation_not_orthogonal_equivariant_and_gradcheck() -> None:
    torch.manual_seed(7)
    act = SymplecticInvariantActivation(k=1, channels=3, n=4, use_full_gram=True).double()
    gen = torch.Generator().manual_seed(8)
    x = torch.randn(2, 3, 4, generator=gen, dtype=torch.float64)
    g_o = sample_group_element("O", 4, generator=gen, dtype=torch.float64)

    diff = (act(apply_group_action(g_o, x, 1)) - apply_group_action(g_o, act(x), 1)).abs().max()
    assert diff > 1e-2

    x_small = torch.randn(2, 2, 2, dtype=torch.float64, requires_grad=True)
    act_small = SymplecticInvariantActivation(k=1, channels=2, n=2, use_full_gram=True).double()
    assert torch.autograd.gradcheck(act_small, (x_small,), eps=1e-6, atol=1e-4)


@pytest.mark.parametrize("n,k,c_in,c_out", [(2, 1, 2, 2), (4, 1, 3, 4), (4, 2, 2, 2), (2, 3, 2, 3)])
def test_symplectic_channel_mixing_equivariance_and_gradcheck(
    n: int, k: int, c_in: int, c_out: int
) -> None:
    torch.manual_seed(321)
    act = SymplecticChannelMixingActivation(
        k=k, in_channels=c_in, n=n, out_channels=c_out
    ).double()
    gen = torch.Generator().manual_seed(654)
    x = torch.randn(3, c_in, *((n,) * k), generator=gen, dtype=torch.float64)
    g = sample_group_element("Sp", n, generator=gen, dtype=torch.float64)

    lhs = act(apply_group_action(g, x, k))
    rhs = apply_group_action(g, act(x), k)
    torch.testing.assert_close(lhs, rhs, atol=1e-10, rtol=1e-10)

    # Unbatched parity
    torch.testing.assert_close(
        act(apply_group_action(g, x[0], k)),
        apply_group_action(g, act(x[0]), k),
        atol=1e-10,
        rtol=1e-10,
    )

    # Genuine nonlinearity
    assert (act(2.0 * x) - 2.0 * act(x)).abs().max() > 1e-3

    # Not O(n)-equivariant for even n=4
    if n == 4 and k == 1:
        g_o = sample_group_element("O", 4, generator=gen, dtype=torch.float64)
        diff = (act(apply_group_action(g_o, x, k)) - apply_group_action(g_o, act(x), k)).abs().max()
        assert diff > 1e-2

    if n == 2 and k == 1 and c_in == 2 and c_out == 2:
        x_gc = torch.randn(2, 2, 2, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(act, (x_gc,), eps=1e-6, atol=1e-4)


def test_symplectic_ray_invariance_counterexample_and_c1_rigidity() -> None:
    """Verify Prop. 3b: unmixed Gram gating preserves channel rays; channel mixing breaks them."""
    torch.manual_seed(11)
    # Two linearly independent vectors in R^2 with non-zero symplectic pairing
    x = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float64)  # (1, 2, 2)

    # Unmixed SymplecticInvariantActivation maps channel 0 strictly into span(x_0) = span(e_0)
    gate_act = SymplecticInvariantActivation(k=1, channels=2, n=2, use_full_gram=True).double()
    y_gate = gate_act(x)
    assert abs(y_gate[0, 0, 1].item()) == 0.0

    # Target map f(x_1, x_2) = (sin(x_1^T Omega x_2) * x_2, 0) lies outside span(x_1)
    omega = symplectic_form(2, dtype=torch.float64)
    s12 = (x[0, 0] @ omega @ x[0, 1]).item()
    assert abs(torch.sin(torch.tensor(s12)).item() * x[0, 1, 1].item()) > 0.5

    # Channel-mixing activation DOES produce a non-zero component along x_2 in channel 0
    mix_act = SymplecticChannelMixingActivation(k=1, in_channels=2, n=2, out_channels=2).double()
    y_mix = mix_act(x)
    assert abs(y_mix[0, 0, 1].item()) > 1e-4

    # Single-channel odd k=1 rigidity: S_{0,0} = 0 identically -> output = const * input
    mix_c1 = SymplecticChannelMixingActivation(k=1, in_channels=1, n=4, out_channels=1).double()
    v1 = torch.randn(1, 1, 4, dtype=torch.float64)
    v2 = torch.randn(1, 1, 4, dtype=torch.float64)
    y1 = mix_c1(v1)
    y2 = mix_c1(v2)
    r1 = (y1 * v1).sum() / (v1 * v1).sum()
    r2 = (y2 * v2).sum() / (v2 * v2).sum()
    torch.testing.assert_close(y1, r1 * v1, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(r1, r2, atol=1e-12, rtol=1e-12)


def test_skew_pack_and_low_rank_channel_mixing() -> None:
    torch.manual_seed(77)
    # Odd k=1 with C=6: skew_pack uses 6*5/2 = 15 features vs 36 full
    m_skew = SymplecticChannelMixingActivation(k=1, in_channels=6, n=4, skew_pack=True, rank=2).double()
    m_full = SymplecticChannelMixingActivation(k=1, in_channels=6, n=4, skew_pack=False, rank=2).double()
    p_skew = sum(p.numel() for p in m_skew.parameters())
    p_full = sum(p.numel() for p in m_full.parameters())
    assert p_skew < p_full

    gen = torch.Generator().manual_seed(88)
    x = torch.randn(3, 6, 4, generator=gen, dtype=torch.float64)
    g = sample_group_element("Sp", 4, generator=gen, dtype=torch.float64)
    torch.testing.assert_close(
        m_skew(apply_group_action(g, x, 1)),
        apply_group_action(g, m_skew(x), 1),
        atol=1e-10,
        rtol=1e-10,
    )


@pytest.mark.parametrize("n,c_in,c_out", [(2, 1, 1), (4, 1, 1), (4, 2, 3), (4, 3, 3)])
def test_symplectic_algebraic_layer_equivariance_and_k2_counterexample(
    n: int, c_in: int, c_out: int
) -> None:
    torch.manual_seed(19)
    layer = SymplecticAlgebraicLayer(n=n, in_channels=c_in, out_channels=c_out, max_trace_order=3).double()
    gen = torch.Generator().manual_seed(29)
    x = torch.randn(3, c_in, n, n, generator=gen, dtype=torch.float64)
    g = sample_group_element("Sp", n, generator=gen, dtype=torch.float64)

    lhs = layer(apply_group_action(g, x, 2))
    rhs = apply_group_action(g, layer(x), 2)
    torch.testing.assert_close(lhs, rhs, atol=1e-10, rtol=1e-10)

    # Not O(n)-equivariant (use det=-1 so n=2 doesn't accidentally sample SO(2) ⊂ Sp(2)!)
    g_o = sample_group_element("O", n, generator=gen, dtype=torch.float64, with_det=-1)
    diff_o = (layer(apply_group_action(g_o, x, 2)) - apply_group_action(g_o, layer(x), 2)).abs().max()
    assert diff_o > 1e-3

    # Prop. 3c counterexample for k=2, C=1: X @ Omega @ X lies strictly outside span(X)
    if n == 4 and c_in == 1 and c_out == 1:
        omega = symplectic_form(4, dtype=torch.float64)
        xm = x[0, 0]
        xox = xm @ omega @ xm
        proj = ((xox * xm).sum() / (xm * xm).sum()) * xm
        assert (xox - proj).norm() > 1e-2
        # Verify exact gradcheck on small instance
        x_gc = torch.randn(2, 1, 2, 2, dtype=torch.float64, requires_grad=True)
        l_gc = SymplecticAlgebraicLayer(n=2, in_channels=1, out_channels=1, max_trace_order=2).double()
        assert torch.autograd.gradcheck(l_gc, (x_gc,), eps=1e-6, atol=1e-4)


def test_orthogonal_algebraic_layer_equivariance() -> None:
    torch.manual_seed(51)
    layer = OrthogonalAlgebraicLayer(n=3, in_channels=2, out_channels=3, max_trace_order=3).double()
    gen = torch.Generator().manual_seed(52)
    x = torch.randn(3, 2, 3, 3, generator=gen, dtype=torch.float64)
    g = sample_group_element("O", 3, generator=gen, dtype=torch.float64)
    torch.testing.assert_close(
        layer(apply_group_action(g, x, 2)),
        apply_group_action(g, layer(x), 2),
        atol=1e-10,
        rtol=1e-10,
    )
