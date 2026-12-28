"""Differentiable PyTorch nn.Module layers for Brauer's group equivariant networks.

Supports learnable linear maps:
    (R^n)^{⊗k} ⊗ R^{C_in}  --->  (R^n)^{⊗l} ⊗ R^{C_out}
equivariant to G in {O(n), Sp(n), SO(n), S_n}, with:
- Batch and channel dimensions: input shape (B, C_in, n, ..., n) -> (B, C_out, n, ..., n)
- Optional G-equivariant bias (parameterized in the G-invariant subspace Hom_G(R, (R^n)^{⊗l}))
- Choice of backend: "algorithm1" (Pearce-Crump Kronecker/diagram algorithm) or "dense"
- Optional SO(n) optimization: contract_before_chi in {False, True, "auto"}
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn

from .algorithm import CompiledDiagramPlan, compile_diagram_plan
from .basis import ReductionMethod, reduce_diagram_basis
from .dense import build_equivariant_matrix
from .diagrams import Group, PartitionDiagram, generate_diagrams


class EquivariantLinear(nn.Module):
    """General G-equivariant linear layer between tensor power spaces of R^n.

    Input shape:  ``(B, in_channels, n, ..., n)`` with ``k`` trailing dims of size ``n``.
    Output shape: ``(B, out_channels, n, ..., n)`` with ``l`` trailing dims of size ``n``.

    (If an unbatched tensor of shape ``(in_channels, n, ..., n)`` is passed, it is
    handled cleanly and returned with shape ``(out_channels, n, ..., n)``.)
    """

    def __init__(
        self,
        group: str | Group,
        n: int,
        k: int,
        l: int,
        in_channels: int = 1,
        out_channels: int = 1,
        bias: bool = True,
        backend: Literal["algorithm1", "dense"] = "algorithm1",
        signed_cap: bool = False,
        contract_before_chi: bool | Literal["auto"] = "auto",
        diagrams: list[PartitionDiagram] | None = None,
        reduce_basis: bool | ReductionMethod = False,
    ) -> None:
        super().__init__()
        self.group = Group.parse(group)
        self.n = int(n)
        self.k = int(k)
        self.l = int(l)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.backend = backend
        self.signed_cap = signed_cap
        self.contract_before_chi = contract_before_chi

        if diagrams is None:
            diagrams = generate_diagrams(self.group, self.k, self.l, self.n)
        self.full_num_basis = len(diagrams)
        self.basis_reduction = None
        if reduce_basis:
            method: ReductionMethod = "safe_svd" if reduce_basis is True else reduce_basis
            reduction = reduce_diagram_basis(
                self.group,
                self.k,
                self.l,
                self.n,
                method=method,
                signed_cap=self.signed_cap,
                diagrams=diagrams,
            )
            self.basis_reduction = reduction
            diagrams = list(reduction.selected_diagrams)
        self.diagrams: list[PartitionDiagram] = diagrams
        self.num_basis = len(self.diagrams)

        # Pre-compile Algorithm 1 plans (independent of batch/channel dims)
        self._plans: list[CompiledDiagramPlan] = [
            compile_diagram_plan(
                self.group,
                d,
                self.n,
                signed_cap=self.signed_cap,
                contract_before_chi=self.contract_before_chi,
                precompute_chi=(backend == "algorithm1"),
            )
            for d in self.diagrams
        ]

        # Learnable coefficients over the diagram spanning/basis set
        if self.num_basis > 0:
            self.weight = nn.Parameter(
                torch.empty(self.out_channels, self.in_channels, self.num_basis)
            )
        else:
            # No equivariant maps exist (e.g., O(n) with odd k + l); layer outputs zeros.
            self.register_parameter("weight", None)

        # Optional G-equivariant bias lives in Hom_G(R, (R^n)^{⊗l}), spanned by (0, l)-diagrams.
        if bias:
            self.bias_diagrams = generate_diagrams(self.group, 0, self.l, self.n)
            self.num_bias_basis = len(self.bias_diagrams)
            self._bias_plans: list[CompiledDiagramPlan] = [
                compile_diagram_plan(
                    self.group,
                    d,
                    self.n,
                    signed_cap=self.signed_cap,
                    contract_before_chi=self.contract_before_chi,
                    precompute_chi=(backend == "algorithm1"),
                )
                for d in self.bias_diagrams
            ]
            if self.num_bias_basis > 0:
                self.bias_weight = nn.Parameter(
                    torch.zeros(self.out_channels, self.num_bias_basis)
                )
            else:
                self.register_parameter("bias_weight", None)
        else:
            self.bias_diagrams = []
            self.num_bias_basis = 0
            self._bias_plans = []
            self.register_parameter("bias_weight", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.weight is not None:
            # Scale by 1 / sqrt(in_channels * num_basis * n^{max(k-1, 0)}) to keep variance controlled
            fan_in = max(1, self.in_channels * self.num_basis * (self.n ** max(0, self.k - 1)))
            std = 1.0 / math.sqrt(fan_in)
            nn.init.normal_(self.weight, mean=0.0, std=std)
        if self.bias_weight is not None:
            nn.init.zeros_(self.bias_weight)

    def _forward_algorithm1(self, x: torch.Tensor) -> torch.Tensor:
        """Apply all diagram basis elements using Pearce-Crump's Algorithm 1."""
        prefix_shape = x.shape[: x.ndim - self.k - 1]  # () or (B,)
        # Apply each diagram plan to x (shape: prefix + (in_channels,) + (n,)*k)
        # -> basis_outs: (num_basis, *prefix, in_channels, n, ..., n)
        basis_outs = torch.stack([plan(x) for plan in self._plans], dim=0)
        # Combine across in_channels and num_basis with self.weight: (out_c, in_c, num_basis)
        if prefix_shape:
            # basis_outs: (D, B, C_in, ...) -> out: (B, C_out, ...)
            out = torch.einsum("ocd,bcd...->bo...", self.weight, basis_outs.movedim(0, 2))
        else:
            # basis_outs: (D, C_in, ...) -> out: (C_out, ...)
            out = torch.einsum("ocd,cd...->o...", self.weight, basis_outs.movedim(0, 1))
        return out

    def _forward_dense(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the combined dense matrix (naive baseline for comparison)."""
        prefix_shape = x.shape[: x.ndim - self.k - 1]
        mats = torch.stack(
            [
                build_equivariant_matrix(
                    self.group,
                    d,
                    self.n,
                    device=x.device,
                    dtype=x.dtype,
                    signed_cap=self.signed_cap,
                )
                for d in self.diagrams
            ],
            dim=0,
        )  # (num_basis, n**l, n**k)
        # Combined weight matrix: (out_c, in_c, n**l, n**k)
        x_flat = x.reshape(*prefix_shape, self.in_channels, self.n**self.k)
        # Apply mats then weight
        bx = torch.einsum("bij,...cj->...cbi", mats, x_flat)
        out_flat = torch.einsum("ocb,...cbi->...oi", self.weight, bx)
        return out_flat.reshape(*prefix_shape, self.out_channels, *((self.n,) * self.l))

    def _compute_bias(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        if self.bias_weight is None:
            return None
        one = torch.ones((), device=device, dtype=dtype)
        basis_tensors = torch.stack([plan(one) for plan in self._bias_plans], dim=0)
        # basis_tensors: (num_bias_basis, n, ..., n)
        return torch.einsum("ob,b...->o...", self.bias_weight, basis_tensors)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expected_min_ndim = self.k + 1
        if x.ndim < expected_min_ndim:
            raise ValueError(
                f"Expected input with at least {expected_min_ndim} dims "
                f"(in_channels + k={self.k} tensor axes), got shape {tuple(x.shape)}."
            )
        if x.shape[x.ndim - self.k - 1] != self.in_channels:
            raise ValueError(
                f"Expected in_channels={self.in_channels} at dim {x.ndim - self.k - 1}, "
                f"got {x.shape[x.ndim - self.k - 1]}."
            )
        if self.k > 0 and x.shape[-self.k :] != (self.n,) * self.k:
            raise ValueError(
                f"Expected trailing tensor shape {(self.n,) * self.k}, "
                f"got {tuple(x.shape[-self.k:])}."
            )

        prefix_shape = x.shape[: x.ndim - self.k - 1]
        if self.weight is None:
            out = x.new_zeros(*prefix_shape, self.out_channels, *((self.n,) * self.l))
        elif self.backend == "algorithm1":
            out = self._forward_algorithm1(x)
        elif self.backend == "dense":
            out = self._forward_dense(x)
        else:
            raise ValueError(f"Unknown backend {self.backend!r}.")

        bias = self._compute_bias(device=x.device, dtype=x.dtype)
        if bias is not None:
            if prefix_shape:
                out = out + bias.unsqueeze(0)
            else:
                out = out + bias
        return out

    def extra_repr(self) -> str:
        return (
            f"group={self.group.value}, n={self.n}, k={self.k}, l={self.l}, "
            f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
            f"num_basis={self.num_basis}, bias={self.bias_weight is not None}, "
            f"backend={self.backend!r}"
        )


class OrthogonalLinear(EquivariantLinear):
    """O(n)-equivariant linear layer using Brauer diagrams."""

    def __init__(
        self,
        n: int,
        k: int,
        l: int,
        in_channels: int = 1,
        out_channels: int = 1,
        bias: bool = True,
        backend: Literal["algorithm1", "dense"] = "algorithm1",
    ) -> None:
        super().__init__(
            group=Group.O,
            n=n,
            k=k,
            l=l,
            in_channels=in_channels,
            out_channels=out_channels,
            bias=bias,
            backend=backend,
        )


class SymplecticLinear(EquivariantLinear):
    """Sp(n)-equivariant linear layer (even n >= 2) using Brauer diagrams."""

    def __init__(
        self,
        n: int,
        k: int,
        l: int,
        in_channels: int = 1,
        out_channels: int = 1,
        bias: bool = True,
        backend: Literal["algorithm1", "dense"] = "algorithm1",
        signed_cap: bool = False,
    ) -> None:
        super().__init__(
            group=Group.SP,
            n=n,
            k=k,
            l=l,
            in_channels=in_channels,
            out_channels=out_channels,
            bias=bias,
            backend=backend,
            signed_cap=signed_cap,
        )


class SpecialOrthogonalLinear(EquivariantLinear):
    """SO(n)-equivariant linear layer using Brauer and (l+k)\\n-diagrams."""

    def __init__(
        self,
        n: int,
        k: int,
        l: int,
        in_channels: int = 1,
        out_channels: int = 1,
        bias: bool = True,
        backend: Literal["algorithm1", "dense"] = "algorithm1",
        contract_before_chi: bool | Literal["auto"] = "auto",
    ) -> None:
        super().__init__(
            group=Group.SO,
            n=n,
            k=k,
            l=l,
            in_channels=in_channels,
            out_channels=out_channels,
            bias=bias,
            backend=backend,
            contract_before_chi=contract_before_chi,
        )


class SymmetricLinear(EquivariantLinear):
    """S_n-equivariant linear layer using partition diagrams (<= n blocks)."""

    def __init__(
        self,
        n: int,
        k: int,
        l: int,
        in_channels: int = 1,
        out_channels: int = 1,
        bias: bool = True,
        backend: Literal["algorithm1", "dense"] = "algorithm1",
    ) -> None:
        super().__init__(
            group=Group.SN,
            n=n,
            k=k,
            l=l,
            in_channels=in_channels,
            out_channels=out_channels,
            bias=bias,
            backend=backend,
        )


class EquivariantTensorNormActivation(nn.Module):
    """G-equivariant activation for O(n)/SO(n) tensor powers: scales each tensor by sigma(||t|| + b).

    Note: for k = 0 (scalar invariant features), applies standard SiLU directly.
    For Sp(n), standard Frobenius norm is NOT Sp(n)-invariant; use
    :class:`SymplecticInvariantActivation` instead.
    """

    def __init__(self, k: int, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.k = k
        self.eps = eps
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.k == 0:
            return torch.nn.functional.silu(x + self.bias.view((1,) * (x.ndim - 1) + (-1,)))
        dims = tuple(range(x.ndim - self.k, x.ndim))
        norm = torch.sqrt((x * x).sum(dim=dims, keepdim=True) + self.eps)
        b_shape = [1] * x.ndim
        b_shape[x.ndim - self.k - 1] = -1
        gate = torch.sigmoid(norm + self.bias.reshape(b_shape))
        return x * gate


class SymplecticInvariantActivation(nn.Module):
    """Exact Sp(n)-equivariant activation gating on symplectic Gram invariants.

    Unlike Frobenius norm (which is NOT Sp(n)-invariant), for any even ``n = 2m`` and
    tensor order ``k >= 1`` the cross-channel symplectic pairing

        S_{c, c'} = <X_c, Omega^{⊗k} X_{c'}>

    is strictly Sp(n)-invariant because ``g^T Omega g = Omega`` for all ``g in Sp(n)``.
    Applying ``Omega`` to each trailing axis is matrix-free in the basis
    ``(1, 1', ..., m, m')`` (signed swap of adjacent pairs).

    Each channel ``c`` is multiplicatively gated by a learned smooth function of its
    row in ``asinh(S)`` (optionally including the full flattened Gram matrix when
    ``use_full_gram=True``), preserving exact Sp(n)-equivariance. For ``k = 0``
    (scalar invariants), standard SiLU is applied directly.
    """

    def __init__(
        self,
        k: int,
        channels: int,
        n: int,
        use_full_gram: bool = False,
        gate_scale: float = 2.0,
    ) -> None:
        super().__init__()
        if n < 2 or n % 2 != 0:
            raise ValueError(f"Sp(n) requires even n >= 2, got n={n}.")
        self.k = int(k)
        self.channels = int(channels)
        self.n = int(n)
        self.use_full_gram = bool(use_full_gram)
        self.gate_scale = float(gate_scale)

        if self.k == 0:
            self.bias = nn.Parameter(torch.zeros(self.channels))
            self.gate_weight: nn.Parameter | None = None
            self.gate_proj: nn.Linear | None = None
        else:
            if self.use_full_gram:
                self.gate_weight = None
                self.gate_proj = nn.Linear(self.channels * self.channels, self.channels)
                nn.init.normal_(self.gate_proj.weight, mean=0.0, std=0.1 / math.sqrt(self.channels))
                nn.init.zeros_(self.gate_proj.bias)
            else:
                self.gate_weight = nn.Parameter(
                    torch.randn(self.channels, self.channels) * (0.1 / math.sqrt(self.channels))
                )
                self.gate_proj = None
                self.bias = nn.Parameter(torch.zeros(self.channels))

    @staticmethod
    def _apply_omega_tensor(x: torch.Tensor, k: int, n: int) -> torch.Tensor:
        """Apply Omega^{⊗k} to the trailing k axes without materializing Omega."""
        out = x
        m = n // 2
        for i in range(k):
            axis = x.ndim - k + i
            paired = out.unflatten(axis, (m, 2))
            even = paired.select(axis + 1, 0)
            odd = paired.select(axis + 1, 1)
            out = torch.stack((odd, -even), dim=axis + 1).flatten(axis, axis + 1)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.k == 0:
            b_shape = (1,) * (x.ndim - 1) + (self.channels,)
            return torch.nn.functional.silu(x + self.bias.view(b_shape))

        ox = self._apply_omega_tensor(x, self.k, self.n)
        prefix = x.shape[: x.ndim - self.k - 1]
        c = self.channels
        x_flat = x.reshape(*prefix, c, -1)
        ox_flat = ox.reshape(*prefix, c, -1)
        # Symplectic Gram matrix S_{..., c, c'} = <x_c, Omega^{⊗k} x_{c'}>
        gram = torch.matmul(x_flat, ox_flat.transpose(-1, -2))
        inv = torch.asinh(gram)

        if self.use_full_gram:
            assert self.gate_proj is not None
            gate_logits = self.gate_proj(inv.reshape(*prefix, c * c))
        else:
            assert self.gate_weight is not None
            gate_logits = (inv * self.gate_weight).sum(dim=-1) + self.bias

        gate = self.gate_scale * torch.sigmoid(gate_logits)
        return x * gate.reshape(*prefix, c, *((1,) * self.k))


class SymplecticChannelMixingActivation(nn.Module):
    """Weyl-FFT-inspired Sp(n)-equivariant channel-mixing activation.

    Unmixed per-channel Gram gating (``SymplecticInvariantActivation``) preserves the
    1D ray ``span(X_c)`` for every channel ``c`` individually and is therefore strictly
    incomplete for ``C >= 2`` (it cannot represent e.g. ``(sin(X_1^T Omega X_2) X_2, 0)``).

    By Weyl's First Fundamental Theorem for ``Sp(2m)``, every polynomial
    ``Sp(2m)``-equivariant map ``(R^{2m})^C -> (R^{2m})^{C'}`` has the form

        Phi_j(X) = sum_{i=1}^C p_{ji}(S(X)) X_i,   S_{ab} = <X_a, Omega^{⊗k} X_b>.

    This layer realizes that exact generating form smoothly via

        Phi_j(X) = sum_{i=1}^C Gamma_{ji}(asinh(S(X))) X_i,

    where ``Gamma`` is a small MLP initialized near ``I`` (when ``C_out == C_in``) so
    residual gradients flow cleanly from step 0. It is strictly ``Sp(n)``-equivariant
    for all even ``n = 2m``, all orders ``k >= 1``, and all channel counts.
    """

    def __init__(
        self,
        k: int,
        in_channels: int,
        n: int,
        out_channels: int | None = None,
        hidden_dim: int | None = None,
        residual: bool = True,
        mix_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if n < 2 or n % 2 != 0:
            raise ValueError(f"Sp(n) requires even n >= 2, got n={n}.")
        self.k = int(k)
        self.in_channels = int(in_channels)
        self.out_channels = int(in_channels if out_channels is None else out_channels)
        self.n = int(n)
        self.residual = bool(residual and self.in_channels == self.out_channels)
        self.mix_scale = float(mix_scale)

        if self.k == 0:
            self.bias = nn.Parameter(torch.zeros(self.out_channels))
            self.mix_net: nn.Module | None = None
            self.lin0: nn.Linear | None = (
                nn.Linear(self.in_channels, self.out_channels)
                if self.in_channels != self.out_channels
                else None
            )
        else:
            in_feat = self.in_channels * self.in_channels
            out_feat = self.out_channels * self.in_channels
            # Compact bottleneck MLP keeps parameter count modest even for C >= 8
            h = hidden_dim if hidden_dim is not None else max(8, min(16, 2 * self.in_channels))
            fc1 = nn.Linear(in_feat, h)
            fc2 = nn.Linear(h, out_feat)
            nn.init.normal_(fc1.weight, mean=0.0, std=0.2 / math.sqrt(max(1, in_feat)))
            nn.init.zeros_(fc1.bias)
            nn.init.normal_(fc2.weight, mean=0.0, std=0.1 / math.sqrt(max(1, h)))
            nn.init.zeros_(fc2.bias)
            self.mix_net = nn.Sequential(fc1, nn.SiLU(), fc2)
            self.lin0 = None
            self.register_buffer(
                "eye_mix",
                torch.eye(self.out_channels, self.in_channels),
                persistent=False,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.k == 0:
            y = self.lin0(x) if self.lin0 is not None else x
            b_shape = (1,) * (y.ndim - 1) + (self.out_channels,)
            return torch.nn.functional.silu(y + self.bias.view(b_shape))

        ox = SymplecticInvariantActivation._apply_omega_tensor(x, self.k, self.n)
        prefix = x.shape[: x.ndim - self.k - 1]
        c_in = self.in_channels
        c_out = self.out_channels
        x_flat = x.reshape(*prefix, c_in, -1)
        ox_flat = ox.reshape(*prefix, c_in, -1)
        gram = torch.matmul(x_flat, ox_flat.transpose(-1, -2))
        inv = torch.asinh(gram).reshape(*prefix, c_in * c_in)

        assert self.mix_net is not None
        # Smoothly bounded deviation prevents RK4 / deep-layer blow-up while breaking ray invariance
        raw = self.mix_net(inv).reshape(*prefix, c_out, c_in)
        gamma = (self.mix_scale / math.sqrt(c_in)) * torch.tanh(raw)
        if self.residual:
            gamma = gamma + self.eye_mix.to(dtype=gamma.dtype, device=gamma.device)

        mixed = torch.matmul(gamma, x_flat)
        return mixed.reshape(*prefix, c_out, *((self.n,) * self.k))


class EquivariantMLP(nn.Module):
    """Simple multi-layer G-equivariant neural network over tensor power orders."""

    def __init__(
        self,
        group: str | Group,
        n: int,
        orders: list[int],
        channels: list[int],
        bias: bool = True,
        backend: Literal["algorithm1", "dense"] = "algorithm1",
        sp_activation: Literal["gram_gate", "channel_mix"] = "gram_gate",
    ) -> None:
        super().__init__()
        if len(orders) != len(channels) or len(orders) < 2:
            raise ValueError("orders and channels must have matching length >= 2.")
        self.group = Group.parse(group)
        layers: list[nn.Module] = []
        for idx in range(len(orders) - 1):
            k_in, l_out = orders[idx], orders[idx + 1]
            c_in, c_out = channels[idx], channels[idx + 1]
            layers.append(
                EquivariantLinear(
                    group=self.group,
                    n=n,
                    k=k_in,
                    l=l_out,
                    in_channels=c_in,
                    out_channels=c_out,
                    bias=bias,
                    backend=backend,
                )
            )
            if idx < len(orders) - 2:
                if self.group == Group.SN:
                    layers.append(nn.SiLU())
                elif self.group in (Group.O, Group.SO):
                    layers.append(EquivariantTensorNormActivation(k=l_out, channels=c_out))
                elif self.group == Group.SP:
                    if l_out == 0:
                        layers.append(nn.SiLU())
                    elif sp_activation == "channel_mix":
                        layers.append(
                            SymplecticChannelMixingActivation(
                                k=l_out, in_channels=c_out, n=n, out_channels=c_out
                            )
                        )
                    else:
                        layers.append(
                            SymplecticInvariantActivation(
                                k=l_out, channels=c_out, n=n, use_full_gram=(c_out <= 8)
                            )
                        )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
