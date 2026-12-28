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

        # Detect canonical 0-indexed (2,2) full 3-diagram basis for closed-form fast path
        self._fast_22_mode: str | None = None
        if (
            self.k == 2
            and self.l == 2
            and self.num_basis == 3
            and self.group in (Group.O, Group.SP)
            and self.diagrams[0].blocks == ((0, 1), (2, 3))
            and self.diagrams[1].blocks == ((0, 2), (1, 3))
            and self.diagrams[2].blocks == ((0, 3), (1, 2))
        ):
            self._fast_22_mode = "O" if self.group == Group.O else "Sp"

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

    def _cached_form_22(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (device, dtype)
        cache = self.__dict__.setdefault("_form_22_cache", {})
        mat = cache.get(key)
        if mat is None:
            if self._fast_22_mode == "O":
                mat = torch.eye(self.n, device=device, dtype=dtype)
            else:
                from .groups import symplectic_form

                mat = symplectic_form(self.n, device=device, dtype=dtype)
            cache[key] = mat
        return mat

    def _forward_fast_22(self, x: torch.Tensor) -> torch.Tensor:
        """Exact closed-form O(n)/Sp(2m) (2,2) Brauer linear map via 2D BLAS ``F.linear``.

        Supports arbitrary leading batch dims ``(*prefix, C_in, n, n)``, full autograd
        (including ``create_graph=True``), ``signed_cap``, and ``torch.compile`` with
        zero diagram-plan loops and zero broadcasted ``bmm`` overhead.
        """
        w = self.weight  # (C_out, C_in, 3): [cap-cup, id, swap]
        x_ch = x.movedim(-3, -1)  # (*prefix, n, n, C_in)
        xt_ch = x.transpose(-2, -1).movedim(-3, -1)
        out_ch = torch.nn.functional.linear(x_ch, w[:, :, 1]) + torch.nn.functional.linear(xt_ch, w[:, :, 2])
        form = self._cached_form_22(x.device, x.dtype)
        if self._fast_22_mode == "O":
            tr = x.diagonal(dim1=-2, dim2=-1).sum(dim=-1)  # (*prefix, C_in)
        else:
            tr = (x * form).sum(dim=(-2, -1))
            if self.signed_cap:
                tr = -tr
        cc = torch.nn.functional.linear(tr, w[:, :, 0])  # (*prefix, C_out)
        out = out_ch.movedim(-1, -3) + cc.unsqueeze(-1).unsqueeze(-1) * form
        return out

    def _forward_algorithm1(self, x: torch.Tensor) -> torch.Tensor:
        """Apply all diagram basis elements using Pearce-Crump's Algorithm 1."""
        if self._fast_22_mode is not None:
            return self._forward_fast_22(x)
        prefix_shape = x.shape[: x.ndim - self.k - 1]  # (), (B,), or arbitrary (*prefix,)
        if len(prefix_shape) > 1:
            tail = x.shape[-self.k :] if self.k > 0 else ()
            x_in = x.reshape(-1, self.in_channels, *tail)
            basis_outs = torch.stack([plan(x_in) for plan in self._plans], dim=0)
            out = torch.einsum("ocd,bcd...->bo...", self.weight, basis_outs.movedim(0, 2))
            return out.reshape(*prefix_shape, self.out_channels, *((self.n,) * self.l))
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
        if self._fast_22_mode == "O" and self.num_bias_basis == 1:
            form = self._cached_form_22(device, dtype)
            return self.bias_weight[:, 0:1].unsqueeze(-1) * form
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
                out = out + bias.view(*((1,) * len(prefix_shape)), *bias.shape)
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
        skew_pack: bool = True,
        rank: int | None = None,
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
        self.skew_pack = bool(skew_pack)
        self.rank = None if rank is None else int(rank)

        if self.k == 0:
            self.bias = nn.Parameter(torch.zeros(self.out_channels))
            self.mix_net: nn.Module | None = None
            self.lin0: nn.Linear | None = (
                nn.Linear(self.in_channels, self.out_channels)
                if self.in_channels != self.out_channels
                else None
            )
            self.low_rank_u: nn.Parameter | None = None
            self.low_rank_v: nn.Parameter | None = None
        else:
            c_in = self.in_channels
            c_out = self.out_channels
            # Pack only unique upper-triangular entries when skew_pack=True:
            # odd k => S is skew-symmetric (C*(C-1)/2 entries); even k => symmetric (C*(C+1)/2).
            if self.skew_pack:
                offset = 1 if (self.k % 2 == 1) else 0
                tri_r, tri_c = torch.triu_indices(c_in, c_in, offset=offset)
                self.register_buffer("_tri_r", tri_r, persistent=False)
                self.register_buffer("_tri_c", tri_c, persistent=False)
                in_feat = int(tri_r.numel())
            else:
                in_feat = c_in * c_in

            if self.rank is not None:
                out_feat = self.rank
                self.low_rank_u = nn.Parameter(torch.randn(c_out, self.rank) * (0.3 / math.sqrt(max(1, self.rank))))
                self.low_rank_v = nn.Parameter(torch.randn(c_in, self.rank) * (0.3 / math.sqrt(max(1, c_in))))
            else:
                out_feat = c_out * c_in
                self.low_rank_u = None
                self.low_rank_v = None

            if in_feat == 0:
                # Single-channel odd k: S_{0,0} = 0 identically (Prop. 3b rigidity)
                self.mix_net = None
                self.const_mix = nn.Parameter(torch.zeros(out_feat))
            else:
                h = hidden_dim if hidden_dim is not None else max(8, min(16, 2 * max(c_in, 1)))
                fc1 = nn.Linear(in_feat, h)
                fc2 = nn.Linear(h, out_feat)
                nn.init.normal_(fc1.weight, mean=0.0, std=0.2 / math.sqrt(max(1, in_feat)))
                nn.init.zeros_(fc1.bias)
                nn.init.normal_(fc2.weight, mean=0.0, std=0.1 / math.sqrt(max(1, h)))
                nn.init.zeros_(fc2.bias)
                self.mix_net = nn.Sequential(fc1, nn.SiLU(), fc2)
                self.register_parameter("const_mix", None)

            self.lin0 = None
            self.register_buffer(
                "eye_mix",
                torch.eye(c_out, c_in),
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
        inv_full = torch.asinh(gram)

        if self.skew_pack:
            inv = inv_full[..., self._tri_r, self._tri_c]
        else:
            inv = inv_full.reshape(*prefix, c_in * c_in)

        if self.mix_net is None:
            raw = self.const_mix.expand(*prefix, -1)
        else:
            raw = self.mix_net(inv)

        if self.rank is not None:
            assert self.low_rank_u is not None and self.low_rank_v is not None
            g_diag = torch.tanh(raw)
            # U diag(g) V^T -> (*prefix, c_out, c_in)
            gamma = (self.mix_scale / math.sqrt(c_in)) * torch.einsum(
                "or,...r,ir->...oi", self.low_rank_u, g_diag, self.low_rank_v
            )
        else:
            gamma = (self.mix_scale / math.sqrt(c_in)) * torch.tanh(
                raw.reshape(*prefix, c_out, c_in)
            )

        if self.residual:
            gamma = gamma + self.eye_mix.to(dtype=gamma.dtype, device=gamma.device)

        mixed = torch.matmul(gamma, x_flat)
        return mixed.reshape(*prefix, c_out, *((self.n,) * self.k))


def _apply_omega_right(mat: torch.Tensor, n: int) -> torch.Tensor:
    """Compute ``mat @ Omega`` matrix-free along the last axis in basis (1, 1', ..., m, m')."""
    # (mat @ Omega)_{..., 2p} = -mat_{..., 2p+1},  (mat @ Omega)_{..., 2p+1} = mat_{..., 2p}
    m = n // 2
    paired = mat.unflatten(-1, (m, 2))
    even = paired.select(-1, 0)
    odd = paired.select(-1, 1)
    return torch.stack((-odd, even), dim=-1).flatten(-2, -1)


class SymplecticAlgebraicLayer(nn.Module):
    """Exact ``Sp(2m)``-equivariant algebraic layer for order ``k = 2`` tensors.

    Beyond linear Brauer maps and Gram gating (which cannot generate ``X Omega X``
    or degree >= 3 trace invariants from a single order-2 tensor ``X``), this layer
    augments the linear ``Sp(2m) (2,2)`` map with strictly equivariant generators:
    1. **Bilinear symplectic matrix product:** ``X_a Omega X_b`` (since
       ``(g X_a g^T) Omega (g X_b g^T) = g (X_a Omega X_b) g^T``).
    2. **Higher-degree trace invariants:** ``asinh(tr((X_c Omega)^r))`` for
       ``r in 1..max_trace_order`` (since ``g X g^T Omega = g (X Omega) g^{-1}``).

    Outputs are smoothly bounded via ``tanh`` gating so Lipschitz constants remain
    controlled during training and long-horizon ODE rollouts.
    """

    def __init__(
        self,
        n: int,
        in_channels: int,
        out_channels: int | None = None,
        max_trace_order: int = 3,
        mix_scale: float = 0.5,
        residual: bool = True,
        enable_quadratic: bool = True,
        even_traces_only: bool = False,
    ) -> None:
        super().__init__()
        if n < 2 or n % 2 != 0:
            raise ValueError(f"Sp(n) requires even n >= 2, got n={n}.")
        self.n = int(n)
        self.in_channels = int(in_channels)
        self.out_channels = int(in_channels if out_channels is None else out_channels)
        self.max_trace_order = int(max(1, max_trace_order))
        self.mix_scale = float(mix_scale)
        self.residual = bool(residual and self.in_channels == self.out_channels)
        self.enable_quadratic = bool(enable_quadratic)
        self.even_traces_only = bool(even_traces_only)

        if self.even_traces_only:
            orders = tuple(r for r in range(2, self.max_trace_order + 1, 2))
            if not orders:
                raise ValueError(
                    f"even_traces_only=True requires max_trace_order >= 2, got {self.max_trace_order}."
                )
        else:
            orders = tuple(range(1, self.max_trace_order + 1))
        self._trace_orders: tuple[int, ...] = orders

        self.linear = EquivariantLinear(
            "Sp", n=self.n, k=2, l=2, in_channels=self.in_channels, out_channels=self.out_channels, bias=True
        )
        # Learnable channel projections for the quadratic product A Omega B
        if self.enable_quadratic:
            self.proj_left = nn.Parameter(
                torch.randn(self.out_channels, self.in_channels) * (0.3 / math.sqrt(self.in_channels))
            )
            self.proj_right = nn.Parameter(
                torch.randn(self.out_channels, self.in_channels) * (0.3 / math.sqrt(self.in_channels))
            )
        else:
            self.register_parameter("proj_left", None)
            self.register_parameter("proj_right", None)
        inv_dim = self.in_channels * len(self._trace_orders)
        h = max(8, min(24, 2 * inv_dim))
        self.gate_mlp = nn.Sequential(
            nn.Linear(inv_dim, h),
            nn.SiLU(),
            nn.Linear(h, self.out_channels),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, mean=0.0, std=0.1 / math.sqrt(h))
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def _trace_invariants(self, x_omega: torch.Tensor) -> torch.Tensor:
        # x_omega: (*prefix, C_in, n, n) -> invariants: (*prefix, C_in * len(_trace_orders))
        prefix = x_omega.shape[:-3]
        feats = []
        cur = x_omega
        wanted = set(self._trace_orders)
        max_r = self._trace_orders[-1]
        for r in range(1, max_r + 1):
            if r > 1:
                cur = torch.matmul(cur, x_omega)
            if r in wanted:
                tr = cur.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
                feats.append(torch.asinh(tr))
        return torch.stack(feats, dim=-1).reshape(*prefix, self.in_channels * len(self._trace_orders))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (*prefix, C_in, n, n)
        x_omega = _apply_omega_right(x, self.n)
        invs = self._trace_invariants(x_omega)
        # Gate smoothly in (-mix_scale, +mix_scale)
        gate = self.mix_scale * torch.tanh(self.gate_mlp(invs)).unsqueeze(-1).unsqueeze(-1)

        if self.enable_quadratic:
            assert self.proj_left is not None and self.proj_right is not None
            # Bilinear symplectic product per output channel: (L X) Omega (R X)
            # Never apply elementwise nonlinearities to equivariant tensors!
            # Bound smoothly via strictly Sp(2m)-invariant scalar scaling from tr((Q Omega)^2).
            left = torch.einsum("oc,...cij->...oij", self.proj_left, x_omega)
            right = torch.einsum("oc,...cij->...oij", self.proj_right, x)
            quad = torch.matmul(left, right)
            q_om = _apply_omega_right(quad, self.n)
            q_inv = torch.sqrt(
                torch.matmul(q_om, q_om).diagonal(dim1=-2, dim2=-1).sum(dim=-1).abs() + 1e-6
            ).unsqueeze(-1).unsqueeze(-1)
            quad_bounded = quad / (1.0 + q_inv)
            out = self.linear(x) + gate * quad_bounded
        else:
            # Trace-gated linear modulation (preserves exact Sp(2m) equivariance without X Omega X)
            out = self.linear(x) * (1.0 + gate)
        if self.residual:
            out = out + x
        return out


class OrthogonalAlgebraicLayer(nn.Module):
    """Exact ``O(n)``-equivariant algebraic layer for order ``k = 2`` tensors.

    Augments linear ``O(n) (2,2)`` Brauer maps with matrix products ``(L X)(R X)^T``
    and higher-degree trace invariants ``asinh(tr(X^r))`` (``r = 1..max_trace_order``),
    bounded smoothly via ``tanh`` gating.
    """

    def __init__(
        self,
        n: int,
        in_channels: int,
        out_channels: int | None = None,
        max_trace_order: int = 3,
        mix_scale: float = 0.5,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.n = int(n)
        self.in_channels = int(in_channels)
        self.out_channels = int(in_channels if out_channels is None else out_channels)
        self.max_trace_order = int(max(1, max_trace_order))
        self.mix_scale = float(mix_scale)
        self.residual = bool(residual and self.in_channels == self.out_channels)

        self.linear = EquivariantLinear(
            "O", n=self.n, k=2, l=2, in_channels=self.in_channels, out_channels=self.out_channels, bias=True
        )
        self.proj_left = nn.Parameter(
            torch.randn(self.out_channels, self.in_channels) * (0.3 / math.sqrt(self.in_channels))
        )
        self.proj_right = nn.Parameter(
            torch.randn(self.out_channels, self.in_channels) * (0.3 / math.sqrt(self.in_channels))
        )
        inv_dim = self.in_channels * self.max_trace_order
        h = max(8, min(24, 2 * inv_dim))
        self.gate_mlp = nn.Sequential(
            nn.Linear(inv_dim, h),
            nn.SiLU(),
            nn.Linear(h, self.out_channels),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, mean=0.0, std=0.1 / math.sqrt(h))
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def _trace_invariants(self, x: torch.Tensor) -> torch.Tensor:
        prefix = x.shape[:-3]
        feats = []
        cur = x
        for r in range(1, self.max_trace_order + 1):
            if r > 1:
                cur = torch.matmul(cur, x)
            tr = cur.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            feats.append(torch.asinh(tr))
        return torch.stack(feats, dim=-1).reshape(*prefix, self.in_channels * self.max_trace_order)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        invs = self._trace_invariants(x)
        gate = self.mix_scale * torch.tanh(self.gate_mlp(invs)).unsqueeze(-1).unsqueeze(-1)
        x_ch = x.movedim(-3, -1)
        left = torch.nn.functional.linear(x_ch, self.proj_left).movedim(-1, -3)
        right = torch.nn.functional.linear(x_ch, self.proj_right).movedim(-1, -3)
        # Bound smoothly using the strictly O(n)-invariant Frobenius norm (never elementwise!).
        quad = torch.matmul(left, right.transpose(-1, -2))
        q_norm = torch.sqrt((quad * quad).sum(dim=(-2, -1), keepdim=True) + 1e-6)
        quad_bounded = quad / (1.0 + q_norm)
        out = self.linear(x) + gate * quad_bounded
        if self.residual:
            out = out + x
        return out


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
