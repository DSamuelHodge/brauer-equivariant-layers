"""Optional fused Triton kernels for Brauer planar contractions and symplectic Gram ops.

On CUDA systems with Triton installed (e.g. Linux / Google Colab T4), these kernels
eliminate tiny PyTorch launch overhead and intermediate tensor allocations for:
- ``triton_contract_bottom_pair_ortho``: fused ``sum_j w[..., j, j]`` + backward
- ``triton_contract_bottom_pair_symp``: fused ``sum_p (w[..., 2p, 2p+1] - w[..., 2p+1, 2p])`` + backward
- ``triton_symplectic_gram``: fused ``S_{b,c,c'} = <X_{b,c}, Omega^{⊗k} X_{b,c'}>`` without
  allocating the intermediate ``Omega^{⊗k} X`` buffer
- ``triton_brauer_o_2_2``: fuses all 3 Brauer ``O(n)`` ``(k=2, l=2)`` basis diagrams
  (identity, transpose, and ``delta_{ij} tr(X)``) + channel weights into ONE kernel!

On CPU or environments without Triton, every function falls back transparently to
exact PyTorch equivalents so callers never need conditional boilerplate.
"""

from __future__ import annotations

import torch

from .algorithm import _contract_bottom_pair_ortho, _contract_bottom_pair_symp
from .layers import SymplecticInvariantActivation

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def triton_available() -> bool:
    """Return True iff Triton is importable and CUDA is available."""
    return bool(HAS_TRITON and torch.cuda.is_available())


if HAS_TRITON:

    @triton.jit
    def _ortho_trace_fwd_kernel(
        x_ptr, out_ptr, M, n, stride_m, BLOCK_N: tl.constexpr
    ):
        row = tl.program_id(0)
        if row >= M:
            return
        base = x_ptr + row * stride_m
        acc = 0.0
        for offs in range(0, n, BLOCK_N):
            idx = offs + tl.arange(0, BLOCK_N)
            mask = idx < n
            vals = tl.load(base + idx * (n + 1), mask=mask, other=0.0)
            acc += tl.sum(vals.to(tl.float32), axis=0)
        tl.store(out_ptr + row, acc)

    @triton.jit
    def _ortho_trace_bwd_kernel(
        grad_out_ptr, grad_x_ptr, M, n, stride_m, BLOCK_N: tl.constexpr
    ):
        row = tl.program_id(0)
        if row >= M:
            return
        g = tl.load(grad_out_ptr + row)
        base = grad_x_ptr + row * stride_m
        for offs in range(0, n, BLOCK_N):
            idx = offs + tl.arange(0, BLOCK_N)
            mask = idx < n
            tl.store(base + idx * (n + 1), g, mask=mask)

    @triton.jit
    def _symp_trace_fwd_kernel(
        x_ptr, out_ptr, M, n, half_n, sign, stride_m, BLOCK_P: tl.constexpr
    ):
        row = tl.program_id(0)
        if row >= M:
            return
        base = x_ptr + row * stride_m
        acc = 0.0
        for offs in range(0, half_n, BLOCK_P):
            p = offs + tl.arange(0, BLOCK_P)
            mask = p < half_n
            r0 = 2 * p
            r1 = r0 + 1
            eo = tl.load(base + r0 * n + r1, mask=mask, other=0.0).to(tl.float32)
            oe = tl.load(base + r1 * n + r0, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sum(eo - oe, axis=0)
        tl.store(out_ptr + row, acc * sign)

    @triton.jit
    def _symp_trace_bwd_kernel(
        grad_out_ptr, grad_x_ptr, M, n, half_n, sign, stride_m, BLOCK_P: tl.constexpr
    ):
        row = tl.program_id(0)
        if row >= M:
            return
        g = tl.load(grad_out_ptr + row) * sign
        base = grad_x_ptr + row * stride_m
        for offs in range(0, half_n, BLOCK_P):
            p = offs + tl.arange(0, BLOCK_P)
            mask = p < half_n
            r0 = 2 * p
            r1 = r0 + 1
            tl.store(base + r0 * n + r1, g, mask=mask)
            tl.store(base + r1 * n + r0, -g, mask=mask)

    @triton.jit
    def _symp_gram_k1_fwd_kernel(
        x_ptr, out_ptr, B, C, n, half_n, BLOCK_P: tl.constexpr
    ):
        # Program grid: (B * C * C,)
        pid = tl.program_id(0)
        cc = C * C
        b = pid // cc
        rem = pid % cc
        c1 = rem // C
        c2 = rem % C
        base1 = x_ptr + (b * C + c1) * n
        base2 = x_ptr + (b * C + c2) * n
        acc = 0.0
        for offs in range(0, half_n, BLOCK_P):
            p = offs + tl.arange(0, BLOCK_P)
            mask = p < half_n
            r0 = 2 * p
            r1 = r0 + 1
            x1_e = tl.load(base1 + r0, mask=mask, other=0.0).to(tl.float32)
            x1_o = tl.load(base1 + r1, mask=mask, other=0.0).to(tl.float32)
            x2_e = tl.load(base2 + r0, mask=mask, other=0.0).to(tl.float32)
            x2_o = tl.load(base2 + r1, mask=mask, other=0.0).to(tl.float32)
            # (Omega x2)_e = x2_o, (Omega x2)_o = -x2_e
            acc += tl.sum(x1_e * x2_o - x1_o * x2_e, axis=0)
        tl.store(out_ptr + pid, acc)

    @triton.jit
    def _brauer_o_2_2_fwd_kernel(
        x_ptr,
        w_ptr,   # (C_out, C_in, 3) -> [d_id, d_swap, d_cap_cup]
        tr_ptr,  # precomputed traces (B, C_in)
        out_ptr,
        B,
        C_in,
        C_out,
        n,
        BLOCK_IJ: tl.constexpr,
    ):
        # One program per (b, c_out)
        pid = tl.program_id(0)
        b = pid // C_out
        co = pid % C_out
        nn_sz = n * n
        total_ij = nn_sz
        out_base = out_ptr + (b * C_out + co) * nn_sz

        for offs in range(0, total_ij, BLOCK_IJ):
            lin = offs + tl.arange(0, BLOCK_IJ)
            mask = lin < total_ij
            i = lin // n
            j = lin % n
            t_idx = j * n + i
            is_diag = (i == j).to(tl.float32)

            acc = tl.zeros((BLOCK_IJ,), dtype=tl.float32)
            for ci in range(C_in):
                w_base = w_ptr + (co * C_in + ci) * 3
                w0 = tl.load(w_base + 0).to(tl.float32)
                w1 = tl.load(w_base + 1).to(tl.float32)
                w2 = tl.load(w_base + 2).to(tl.float32)
                x_base = x_ptr + (b * C_in + ci) * nn_sz
                x_ij = tl.load(x_base + lin, mask=mask, other=0.0).to(tl.float32)
                x_ji = tl.load(x_base + t_idx, mask=mask, other=0.0).to(tl.float32)
                tr_val = tl.load(tr_ptr + b * C_in + ci).to(tl.float32)
                acc += w0 * x_ij + w1 * x_ji + w2 * tr_val * is_diag

            tl.store(out_base + lin, acc, mask=mask)


class _TritonOrthoTraceFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w: torch.Tensor) -> torch.Tensor:
        prefix = w.shape[:-2]
        n = w.shape[-1]
        flat = w.contiguous().reshape(-1, n * n)
        M = flat.shape[0]
        out = torch.empty(M, device=w.device, dtype=w.dtype)
        block_n = min(1024, triton.next_power_of_2(n))
        _ortho_trace_fwd_kernel[(M,)](flat, out, M, n, n * n, BLOCK_N=block_n)
        ctx.n = n
        ctx.prefix = prefix
        return out.reshape(prefix)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        n = ctx.n
        g_flat = grad_out.contiguous().reshape(-1)
        M = g_flat.shape[0]
        grad_x = torch.zeros(M, n * n, device=grad_out.device, dtype=grad_out.dtype)
        block_n = min(1024, triton.next_power_of_2(n))
        _ortho_trace_bwd_kernel[(M,)](g_flat, grad_x, M, n, n * n, BLOCK_N=block_n)
        return grad_x.reshape(*ctx.prefix, n, n)


class _TritonSympTraceFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w: torch.Tensor, sign: float) -> torch.Tensor:
        prefix = w.shape[:-2]
        n = w.shape[-1]
        half_n = n // 2
        flat = w.contiguous().reshape(-1, n * n)
        M = flat.shape[0]
        out = torch.empty(M, device=w.device, dtype=w.dtype)
        block_p = min(1024, triton.next_power_of_2(half_n))
        _symp_trace_fwd_kernel[(M,)](flat, out, M, n, half_n, float(sign), n * n, BLOCK_P=block_p)
        ctx.n = n
        ctx.half_n = half_n
        ctx.sign = float(sign)
        ctx.prefix = prefix
        return out.reshape(prefix)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        n = ctx.n
        g_flat = grad_out.contiguous().reshape(-1)
        M = g_flat.shape[0]
        grad_x = torch.zeros(M, n * n, device=grad_out.device, dtype=grad_out.dtype)
        block_p = min(1024, triton.next_power_of_2(ctx.half_n))
        _symp_trace_bwd_kernel[(M,)](
            g_flat, grad_x, M, n, ctx.half_n, ctx.sign, n * n, BLOCK_P=block_p
        )
        return grad_x.reshape(*ctx.prefix, n, n), None


def triton_contract_bottom_pair_ortho(w: torch.Tensor) -> torch.Tensor:
    """Contract trailing two axes of ``w`` with delta_{i,j} (Triton on CUDA, PyTorch fallback)."""
    if triton_available() and w.is_cuda and w.dtype in (torch.float32, torch.float16, torch.bfloat16):
        return _TritonOrthoTraceFn.apply(w)
    return _contract_bottom_pair_ortho(w, -2, -1)


def triton_contract_bottom_pair_symp(w: torch.Tensor, sign: float = 1.0) -> torch.Tensor:
    """Contract trailing two axes of ``w`` with symplectic epsilon_{a,b} (Triton on CUDA)."""
    if triton_available() and w.is_cuda and w.dtype in (torch.float32, torch.float16, torch.bfloat16):
        return _TritonSympTraceFn.apply(w, float(sign))
    return _contract_bottom_pair_symp(w, -2, -1, sign=sign)


def triton_symplectic_gram(x: torch.Tensor, k: int, n: int) -> torch.Tensor:
    """Compute cross-channel symplectic Gram ``S_{..., c, c'} = <X_c, Omega^{⊗k} X_{c'}>``.

    For ``k == 1`` on CUDA with Triton, executes in a single fused kernel with zero
    allocation of ``Omega X``. Otherwise falls back cleanly to exact matrix-free PyTorch.
    """
    if (
        k == 1
        and triton_available()
        and x.is_cuda
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and x.ndim == 3
        and not x.requires_grad
    ):
        b, c, _ = x.shape
        half_n = n // 2
        out = torch.empty(b, c, c, device=x.device, dtype=x.dtype)
        block_p = min(1024, triton.next_power_of_2(half_n))
        _symp_gram_k1_fwd_kernel[(b * c * c,)](
            x.contiguous(), out, b, c, n, half_n, BLOCK_P=block_p
        )
        return out

    ox = SymplecticInvariantActivation._apply_omega_tensor(x, k, n)
    prefix = x.shape[: x.ndim - k - 1]
    c = x.shape[x.ndim - k - 1]
    return torch.matmul(x.reshape(*prefix, c, -1), ox.reshape(*prefix, c, -1).transpose(-1, -2))


def triton_brauer_o_2_2(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused ``O(n)`` ``(k=2, l=2)`` Brauer linear layer combining all 3 basis diagrams.

    ``weight`` has shape ``(C_out, C_in, 3)`` ordered as
    ``[identity, transpose, cap_cup (trace * I)]``.
    ``bias`` (optional) has shape ``(C_out,)`` scaling ``I_n``.
    Runs as a single fused Triton kernel (after trace) on CUDA; falls back cleanly to
    exact PyTorch elsewhere.
    """
    b, c_in, n, _ = x.shape
    c_out = weight.shape[0]
    if (
        triton_available()
        and x.is_cuda
        and x.dtype == torch.float32
        and weight.dtype == torch.float32
        and not (x.requires_grad or weight.requires_grad)
    ):
        tr = triton_contract_bottom_pair_ortho(x).contiguous()
        out = torch.empty(b, c_out, n, n, device=x.device, dtype=x.dtype)
        block_ij = min(1024, triton.next_power_of_2(n * n))
        _brauer_o_2_2_fwd_kernel[(b * c_out,)](
            x.contiguous(),
            weight.contiguous(),
            tr,
            out,
            b,
            c_in,
            c_out,
            n,
            BLOCK_IJ=block_ij,
        )
        if bias is not None:
            eye = torch.eye(n, device=x.device, dtype=x.dtype)
            out = out + bias.view(1, c_out, 1, 1) * eye.view(1, 1, n, n)
        return out

    # Exact PyTorch fallback (also used when autograd is required)
    d_id = x
    d_sw = x.transpose(-1, -2)
    tr = _contract_bottom_pair_ortho(x, -2, -1)
    eye = torch.eye(n, device=x.device, dtype=x.dtype)
    d_cc = tr.unsqueeze(-1).unsqueeze(-1) * eye
    out = (
        torch.einsum("oc,bcij->boij", weight[:, :, 0], d_id)
        + torch.einsum("oc,bcij->boij", weight[:, :, 1], d_sw)
        + torch.einsum("oc,bcij->boij", weight[:, :, 2], d_cc)
    )
    if bias is not None:
        out = out + bias.view(1, c_out, 1, 1) * eye.view(1, 1, n, n)
    return out
