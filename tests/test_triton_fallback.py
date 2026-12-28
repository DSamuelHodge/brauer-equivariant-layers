"""Tests for Triton kernels (and automatic PyTorch fallback on CPU / non-Triton hosts)."""

import pytest
import torch

from brauer_equivariant import (
    EquivariantLinear,
    compile_fused_plan,
    get_device,
    triton_available,
    triton_brauer_o_2_2,
    triton_brauer_sp_2_2,
    triton_contract_bottom_pair_ortho,
    triton_contract_bottom_pair_symp,
    triton_symplectic_gram,
)
from brauer_equivariant.algorithm import _contract_bottom_pair_ortho, _contract_bottom_pair_symp
from brauer_equivariant.layers import SymplecticInvariantActivation


def _devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    return devs


@pytest.mark.parametrize("n", [2, 4, 8])
def test_triton_ortho_and_symp_trace_parity_and_grads(n: int) -> None:
    for dev in _devices():
        torch.manual_seed(0)
        w1 = torch.randn(4, 3, n, n, device=dev, dtype=torch.float32, requires_grad=True)
        w2 = w1.detach().clone().requires_grad_(True)
        y_t = triton_contract_bottom_pair_ortho(w1)
        y_r = _contract_bottom_pair_ortho(w2, -2, -1)
        torch.testing.assert_close(y_t, y_r, atol=1e-5, rtol=1e-5)
        g_out = torch.randn_like(y_t)
        (y_t * g_out).sum().backward()
        (y_r * g_out).sum().backward()
        torch.testing.assert_close(w1.grad, w2.grad, atol=1e-5, rtol=1e-5)

        for sign in (1.0, -1.0):
            s1 = torch.randn(4, 3, n, n, device=dev, dtype=torch.float32, requires_grad=True)
            s2 = s1.detach().clone().requires_grad_(True)
            ys_t = triton_contract_bottom_pair_symp(s1, sign=sign)
            ys_r = _contract_bottom_pair_symp(s2, -2, -1, sign=sign)
            torch.testing.assert_close(ys_t, ys_r, atol=1e-5, rtol=1e-5)
            gs = torch.randn_like(ys_t)
            (ys_t * gs).sum().backward()
            (ys_r * gs).sum().backward()
            torch.testing.assert_close(s1.grad, s2.grad, atol=1e-5, rtol=1e-5)


def test_triton_symplectic_gram_parity() -> None:
    for dev in _devices():
        torch.manual_seed(1)
        x = torch.randn(5, 4, 6, device=dev, dtype=torch.float32)
        g_t = triton_symplectic_gram(x, k=1, n=6)
        ox = SymplecticInvariantActivation._apply_omega_tensor(x, 1, 6)
        g_r = torch.matmul(x, ox.transpose(-1, -2))
        torch.testing.assert_close(g_t, g_r, atol=1e-5, rtol=1e-5)


def test_triton_brauer_o_2_2_matches_equivariant_linear() -> None:
    for dev in _devices():
        torch.manual_seed(2)
        n = 6
        layer = EquivariantLinear("O", n=n, k=2, l=2, in_channels=3, out_channels=4, bias=True).to(dev)
        x = torch.randn(5, 3, n, n, device=dev, dtype=torch.float32)
        # Map layer's 3 (2,2)-Brauer diagrams into [identity, transpose, cap_cup] order
        idx_map = []
        for target_blocks in (
            ((0, 2), (1, 3)),  # identity
            ((0, 3), (1, 2)),  # transpose
            ((0, 1), (2, 3)),  # cap-cup
        ):
            for i, d in enumerate(layer.diagrams):
                if d.blocks == target_blocks:
                    idx_map.append(i)
                    break
        assert len(idx_map) == 3
        w = layer.weight.detach()[:, :, idx_map].contiguous()
        b = layer.bias_weight.detach()[:, 0].contiguous()
        with torch.no_grad():
            y_ref = layer(x)
            y_tri = triton_brauer_o_2_2(x, w, b)
        torch.testing.assert_close(y_tri, y_ref, atol=1e-5, rtol=1e-5)
        # Also verify metadata helper returns a boolean
        assert isinstance(triton_available(), bool)
        assert get_device(prefer_cuda=True).type in ("cpu", "cuda")


def test_triton_symplectic_gram_backward_and_sp_2_2_compiler() -> None:
    for dev in _devices():
        torch.manual_seed(13)
        # Forward + backward parity for fused k=1 symplectic Gram
        x1 = torch.randn(4, 5, 6, device=dev, dtype=torch.float32, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        g_t = triton_symplectic_gram(x1, k=1, n=6)
        ox = SymplecticInvariantActivation._apply_omega_tensor(x2, 1, 6)
        g_r = torch.matmul(x2, ox.transpose(-1, -2))
        torch.testing.assert_close(g_t, g_r, atol=1e-5, rtol=1e-5)
        go = torch.randn_like(g_t)
        (g_t * go).sum().backward()
        (g_r * go).sum().backward()
        torch.testing.assert_close(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)

        # Fused Sp(2m) (2,2) layer for both signed_cap modes via compile_fused_plan
        for signed_cap in (False, True):
            layer = EquivariantLinear(
                "Sp", n=6, k=2, l=2, in_channels=3, out_channels=4, bias=True, signed_cap=signed_cap
            ).to(dev)
            x = torch.randn(5, 3, 6, 6, device=dev, dtype=torch.float32)
            fused_fn = compile_fused_plan(layer)
            with torch.no_grad():
                torch.testing.assert_close(fused_fn(x), layer(x), atol=1e-5, rtol=1e-5)
