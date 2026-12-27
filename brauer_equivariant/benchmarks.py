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
