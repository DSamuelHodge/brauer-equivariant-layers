"""Theoretical FLOPs analysis and empirical PyTorch benchmarks (CPU or CUDA).

Compares:
- Naive dense matrix-vector multiply: O(n^{l+k})
- Pearce-Crump Algorithm 1 (MATRIX-MULT)
- Optimized SO(n) contraction ordering (B before chi vs chi before B)
- torch.einsum baseline (for O(n) and S_n)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import torch

from .algorithm import compile_diagram_plan, estimate_so_flops, matrix_mult_einsum
from .dense import build_equivariant_matrix
from .diagrams import Group, PartitionDiagram
from .factor import factor


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Select CUDA if requested and available, otherwise safely fall back to CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass
class FlopsComparison:
    group: str
    n: int
    k: int
    l: int
    t: int
    d: int
    b: int
    s: int
    naive_mults: int
    naive_adds: int
    algo1_mults: int
    algo1_adds: int
    opt_so_mults: int | None = None

    @property
    def theoretical_speedup(self) -> float:
        return self.naive_mults / max(1, self.algo1_mults)


@dataclass(frozen=True)
class SOCostModel:
    """Refined SO(n) (l+k)\\n-diagram cost model: FLOPs, memory traffic, and launches.

    Extends scalar multiplication counts (Proposition 2) by accounting for:
    - Exact read/write byte traffic of each intermediate tensor across chi and B_b..B_1
    - Kernel/operator launch count (1 for chi + b for B contractions)
    - Optional roofline latency estimate:
      ``max(flops / (peak_gflops * 1e6), bytes / (bandwidth_gbps * 1e6)) + launches * tau_launch_ms``
    """

    n: int
    b: int
    d: int
    s: int
    batch_size: int
    element_bytes: int
    chi_first_mults: int
    b_first_mults: int
    chi_first_bytes: int
    b_first_bytes: int
    chi_first_peak_bytes: int
    b_first_peak_bytes: int
    chi_first_launches: int
    b_first_launches: int
    chi_first_pred_ms: float | None = None
    b_first_pred_ms: float | None = None

    @property
    def mult_winner(self) -> str:
        return "b_first" if self.b_first_mults < self.chi_first_mults else "chi_first"

    @property
    def byte_winner(self) -> str:
        return "b_first" if self.b_first_bytes < self.chi_first_bytes else "chi_first"

    @property
    def pred_winner(self) -> str | None:
        if self.chi_first_pred_ms is None or self.b_first_pred_ms is None:
            return None
        return "b_first" if self.b_first_pred_ms < self.chi_first_pred_ms else "chi_first"


def estimate_so_cost_model(
    n: int,
    b: int,
    d: int,
    s: int,
    *,
    batch_size: int = 1,
    element_bytes: int = 4,
    peak_gflops: float | None = None,
    bandwidth_gbps: float | None = None,
    tau_launch_ms: float = 0.0,
) -> SOCostModel:
    """Compute FLOPs, read/write byte traffic, peak intermediate size, and roofline time.

    Tracks the exact tensor shapes of ``_apply_chi`` and ``_contract_bottom_pair_ortho``
    for both contraction orders on an ``SO(n)`` ``(l+k)\\n``-diagram.
    """
    n_fact = math.factorial(n)
    n_minus_s = n - s
    chi_first_mults, b_first_mults = estimate_so_flops(n, b, d, s)

    # chi-first: input has (d + 2b + n - s) axes -> chi -> (d + 2b + s) axes -> b contractions
    chi_in_elems = batch_size * (n ** (d + 2 * b + n_minus_s))
    chi_out_elems = batch_size * (n ** (d + 2 * b + s))
    # _apply_chi gathers n! entries per leading tuple and index_adds into output
    chi_first_chi_bytes = (
        batch_size * (n ** (d + 2 * b)) * (n_fact * 2 + (n ** s))
    ) * element_bytes
    chi_first_b_bytes = 0
    chi_first_peak = max(chi_in_elems, chi_out_elems) * element_bytes
    for i in range(b, 0, -1):
        in_axes = d + 2 * i + s
        out_axes = d + 2 * (i - 1) + s
        in_el = batch_size * (n ** in_axes)
        out_el = batch_size * (n ** out_axes)
        # diagonal read (n^{out_axes + 1}) + write (n^{out_axes})
        chi_first_b_bytes += (batch_size * (n ** (out_axes + 1)) + out_el) * element_bytes
        chi_first_peak = max(chi_first_peak, in_el * element_bytes, out_el * element_bytes)
    chi_first_bytes = chi_first_chi_bytes + chi_first_b_bytes
    chi_first_launches = 1 + b

    # b-first: b contractions -> (d + n - s) axes -> chi -> (d + s) axes
    b_first_b_bytes = 0
    b_first_peak = chi_in_elems * element_bytes
    for i in range(b, 0, -1):
        in_axes = d + 2 * i + n_minus_s
        out_axes = d + 2 * (i - 1) + n_minus_s
        in_el = batch_size * (n ** in_axes)
        out_el = batch_size * (n ** out_axes)
        b_first_b_bytes += (batch_size * (n ** (out_axes + 1)) + out_el) * element_bytes
        b_first_peak = max(b_first_peak, in_el * element_bytes, out_el * element_bytes)
    b_first_chi_out_elems = batch_size * (n ** (d + s))
    b_first_peak = max(b_first_peak, b_first_chi_out_elems * element_bytes)
    b_first_chi_bytes = (
        batch_size * (n ** d) * (n_fact * 2 + (n ** s))
    ) * element_bytes
    b_first_bytes = b_first_b_bytes + b_first_chi_bytes
    b_first_launches = b + 1

    # Total FLOPs include batch_size * (mults + adds) ~ 2 * batch_size * mults
    chi_pred_ms = b_pred_ms = None
    if peak_gflops is not None and bandwidth_gbps is not None:
        chi_flops = 2.0 * batch_size * chi_first_mults
        b_flops = 2.0 * batch_size * b_first_mults
        chi_pred_ms = (
            max(chi_flops / (peak_gflops * 1e6), chi_first_bytes / (bandwidth_gbps * 1e6))
            + chi_first_launches * tau_launch_ms
        )
        b_pred_ms = (
            max(b_flops / (peak_gflops * 1e6), b_first_bytes / (bandwidth_gbps * 1e6))
            + b_first_launches * tau_launch_ms
        )

    return SOCostModel(
        n=n,
        b=b,
        d=d,
        s=s,
        batch_size=batch_size,
        element_bytes=element_bytes,
        chi_first_mults=chi_first_mults,
        b_first_mults=b_first_mults,
        chi_first_bytes=chi_first_bytes,
        b_first_bytes=b_first_bytes,
        chi_first_peak_bytes=chi_first_peak,
        b_first_peak_bytes=b_first_peak,
        chi_first_launches=chi_first_launches,
        b_first_launches=b_first_launches,
        chi_first_pred_ms=chi_pred_ms,
        b_first_pred_ms=b_pred_ms,
    )


def compute_flops(group: str | Group, diagram: PartitionDiagram, n: int) -> FlopsComparison:
    """Compute exact arithmetic operation counts matching Appendix C of Pearce-Crump (2023).

    Also corrects the addition-count typo in Appendix C.3 for SO(n):
        paper wrote:  n! / ((n - s)! - 1) * (n - s)!
        correct:      n! / (n - s)! * ((n - s)! - 1)
    """
    g = Group.parse(group)
    fact = factor(g, diagram, n=n)
    k, l = diagram.k, diagram.l
    naive_mults = n ** (l + k)
    naive_adds = (n**l) * max(0, (n**k) - 1)

    if g in (Group.O, Group.SP) or (g == Group.SO and not fact.is_grood):
        algo1_mults = sum(n ** (k - 2 * (fact.b - i) - 1) for i in range(1, fact.b + 1))
        algo1_adds = sum(
            (n ** (k - 2 * (fact.b - i) - 2)) * (n - 1) for i in range(1, fact.b + 1)
        )
        return FlopsComparison(
            group=g.value,
            n=n,
            k=k,
            l=l,
            t=fact.t,
            d=fact.d,
            b=fact.b,
            s=0,
            naive_mults=naive_mults,
            naive_adds=naive_adds,
            algo1_mults=algo1_mults,
            algo1_adds=algo1_adds,
        )

    if g == Group.SO and fact.is_grood:
        chi_first, b_first = estimate_so_flops(n, fact.b, fact.d, fact.s)
        n_fact = math.factorial(n)
        n_minus_s_fact = math.factorial(n - fact.s)
        step1_adds = (n ** (2 * fact.b + fact.d)) * (n_fact // n_minus_s_fact) * (n_minus_s_fact - 1)
        step2_adds = sum(
            (n ** (fact.d + fact.s + 2 * i - 2)) * (n - 1) for i in range(1, fact.b + 1)
        )
        return FlopsComparison(
            group=g.value,
            n=n,
            k=k,
            l=l,
            t=fact.t,
            d=fact.d,
            b=fact.b,
            s=fact.s,
            naive_mults=naive_mults,
            naive_adds=naive_adds,
            algo1_mults=chi_first,
            algo1_adds=step1_adds + step2_adds,
            opt_so_mults=b_first,
        )

    # S_n: bottom-block contractions sum_{i=1}^b (n^{remaining} * (n - 1) adds, n^{remaining + 1} mults)
    rem = k
    algo1_mults = 0
    algo1_adds = 0
    for blk in reversed(fact.bottom_blocks):
        rem -= len(blk)
        algo1_mults += n ** (rem + 1)
        algo1_adds += (n**rem) * (n - 1)
    return FlopsComparison(
        group=g.value,
        n=n,
        k=k,
        l=l,
        t=fact.t,
        d=fact.d,
        b=fact.b,
        s=0,
        naive_mults=naive_mults,
        naive_adds=naive_adds,
        algo1_mults=algo1_mults,
        algo1_adds=algo1_adds,
    )


def _time_callable(
    fn: Callable[[], torch.Tensor],
    device: torch.device,
    warmup: int = 5,
    repeats: int = 25,
) -> float:
    for _ in range(warmup):
        _ = fn()
    _synchronize(device)
    start = time.perf_counter()
    for _ in range(repeats):
        _ = fn()
    _synchronize(device)
    elapsed = time.perf_counter() - start
    return (elapsed / repeats) * 1000.0  # ms


def _resolve_device(device: torch.device | str | None) -> torch.device:
    if device is None:
        return get_device(prefer_cuda=True)
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


def benchmark_diagram(
    group: str | Group,
    diagram: PartitionDiagram,
    n: int,
    batch_size: int = 1,
    dtype: torch.dtype = torch.float32,
    warmup: int = 5,
    repeats: int = 30,
    device: torch.device | str | None = None,
    max_dense_elements: int = 64_000_000,
) -> dict[str, float | str]:
    """Benchmark wall-clock latency (ms) of Algorithm 1 vs naive dense (and variants).

    Uses CUDA with proper synchronization when available (unless ``device="cpu"``),
    otherwise falls back gracefully to CPU.
    """
    dev = _resolve_device(device)
    g = Group.parse(group)
    k, l = diagram.k, diagram.l
    shape = (batch_size,) + (n,) * k if batch_size > 1 else (n,) * k
    v = torch.randn(*shape, dtype=dtype, device=dev)
    results: dict[str, float | str] = {"device": str(dev)}

    # Algorithm 1 (paper order)
    plan_paper = compile_diagram_plan(
        g, diagram, n, contract_before_chi=False, precompute_chi=True, device=dev
    )
    results["algorithm1_ms"] = _time_callable(
        lambda: plan_paper(v), device=dev, warmup=warmup, repeats=repeats
    )

    # SO(n) optimized order (contract B before chi)
    if g == Group.SO and not diagram.is_brauer and plan_paper.factorization.b > 0:
        plan_opt = compile_diagram_plan(
            g, diagram, n, contract_before_chi=True, precompute_chi=True, device=dev
        )
        results["so_b_before_chi_ms"] = _time_callable(
            lambda: plan_opt(v), device=dev, warmup=warmup, repeats=repeats
        )

    # einsum baseline for O(n) / S_n / Brauer SO(n)
    if g in (Group.O, Group.SN) or (g == Group.SO and diagram.is_brauer):
        results["einsum_ms"] = _time_callable(
            lambda: matrix_mult_einsum(g, diagram, v, n),
            device=dev,
            warmup=warmup,
            repeats=repeats,
        )

    # Dense naive baseline (skip if matrix exceeds max_dense_elements to avoid OOM)
    if n ** (l + k) <= max_dense_elements:
        mat = build_equivariant_matrix(g, diagram, n, dtype=dtype, device=dev)
        v_flat = v.reshape(-1, n**k)
        results["dense_ms"] = _time_callable(
            lambda: (v_flat @ mat.T).reshape(v.shape[: v.ndim - k] + (n,) * l),
            device=dev,
            warmup=warmup,
            repeats=repeats,
        )
        results["speedup_vs_dense"] = float(results["dense_ms"]) / float(results["algorithm1_ms"])

    return results
