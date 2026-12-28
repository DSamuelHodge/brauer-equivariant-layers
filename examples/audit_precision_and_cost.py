"""Systematic audit of (1) gram_eigh squaring precision loss vs Safe-SVD, and
(2) refined SO(n) cost model (FLOPs + memory traffic + launch overhead) vs measured latency.
"""

from __future__ import annotations

import math
import time

import torch

from brauer_equivariant import (
    PartitionDiagram,
    build_equivariant_matrix,
    compile_diagram_plan,
    compute_diagram_gram,
    estimate_so_cost_model,
    generate_diagrams,
    get_device,
    reduce_diagram_basis,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_ms(fn, device: torch.device, warmup: int = 5, repeats: int = 25) -> float:
    for _ in range(warmup):
        _ = fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = fn()
    _sync(device)
    return (time.perf_counter() - t0) * 1000.0 / repeats


def audit_gram_eigh_precision() -> None:
    """Quantify squaring precision loss of gram_eigh / gram_safe_svd vs direct safe_svd."""
    print("\n[A] Gram Squaring Precision Audit (float64 & float32)")
    header = (
        f"{'Case':13s} | {'Dtype':7s} | {'D':>4s} | {'True r':>6s} | "
        f"{'safe_svd r':>10s} | {'eigh(sqrt) r':>12s} | {'eigh(eps) r':>11s} | "
        f"{'MaxSpurSV':>9s} | {'Cond':>8s} | {'SubspaceErr':>11s}"
    )
    print(header)
    print("-" * len(header))

    cases = [
        ("O", 2, 3, 3),
        ("O", 2, 4, 4),
        ("O", 3, 4, 4),
        ("Sp", 2, 2, 2),
        ("Sp", 2, 3, 3),
        ("Sp", 2, 4, 4),
        ("SO", 2, 2, 2),
        ("SO", 2, 3, 3),
        ("SO", 3, 3, 3),
    ]
    for grp, n, k, l in cases:
        # Reference exact rank from float64 safe_svd
        r_ref = reduce_diagram_basis(grp, k, l, n, method="safe_svd", dtype=torch.float64)
        true_r = r_ref.rank
        diags = generate_diagrams(grp, k, l, n)
        mats64 = torch.stack(
            [build_equivariant_matrix(grp, d, n, dtype=torch.float64).reshape(-1) for d in diags],
            dim=0,
        )

        for dt in (torch.float64, torch.float32):
            eps = torch.finfo(dt).eps
            r_safe = reduce_diagram_basis(grp, k, l, n, method="safe_svd", dtype=dt, diagrams=diags)
            gram = compute_diagram_gram(grp, diags, n, dtype=dt)
            evals, _ = torch.linalg.eigh(0.5 * (gram + gram.T))
            evals = evals.clamp(min=0.0).flip(0).to(torch.float64)
            s_from_eigh = torch.sqrt(evals)
            g_max = float(evals.max().item()) if evals.numel() > 0 else 1.0
            s_max = math.sqrt(max(g_max, 0.0))

            # Naive threshold directly on sqrt(evals) using O(eps) (WRONG: ignores squaring!)
            tol_naive = max(mats64.shape) * eps * s_max
            r_eigh_naive = int((s_from_eigh > tol_naive).sum().item())

            # Proper threshold on Gram eigenvalues (O(eps * g_max))
            tol_proper = len(diags) * eps * 10.0 * g_max
            r_eigh_proper = int((evals > tol_proper).sum().item())

            # Largest spurious singular value in tail beyond true_r
            spur = float(s_from_eigh[true_r:].max().item()) if true_r < len(diags) else 0.0

            # Subspace projection error of safe_svd's selected subset (evaluated in float64)
            sub = mats64[list(r_safe.selected_indices)]
            coeffs = torch.linalg.lstsq(sub.T, mats64.T).solution
            sub_err = float(((sub.T @ coeffs).T - mats64).norm().item() / mats64.norm().item())

            print(
                f"{f'{grp}({n}) ({k},{l})':13s} | {str(dt).replace('torch.', ''):7s} | "
                f"{len(diags):4d} | {true_r:6d} | {r_safe.rank:10d} | {r_eigh_naive:12d} | "
                f"{r_eigh_proper:11d} | {spur:9.2e} | {r_ref.condition_number:8.2e} | {sub_err:11.2e}"
            )


def audit_so_cost_model(device: torch.device) -> None:
    """Compare SO(n) scalar-mult ratio, byte-traffic ratio, and measured latency ratio."""
    print(f"\n[B] SO(n) Refined Cost Model vs Measured Latency ({device})")
    header = (
        f"{'Case':22s} | {'B':>3s} | {'MultRatio':>9s} | {'ByteRatio':>9s} | "
        f"{'chi(ms)':>8s} | {'B(ms)':>8s} | {'MeasRatio':>9s} | {'PeakMB(chi/B)':>15s}"
    )
    print(header)
    print("-" * len(header))

    # Construct concrete planar/non-planar Grood diagrams covering both regimes
    cases = [
        ("SO(3) d=1,b=1,s=1", 3, 1, 1, 1, 32,
         PartitionDiagram.from_blocks(k=5, l=4, blocks=[(0,), (1, 2), (3, 6), (4,), (5,), (7, 8)])),
        ("SO(3) d=1,b=2,s=3", 3, 1, 2, 3, 16,
         PartitionDiagram.from_blocks(k=5, l=6, blocks=[(0,), (1,), (2,), (3, 4), (5, 6), (7, 8), (9, 10)])),
        ("SO(3) d=1,b=3,s=3", 3, 1, 3, 3, 16,
         PartitionDiagram.from_blocks(k=7, l=6, blocks=[(0,), (1,), (2,), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)])),
        ("SO(4) d=0,b=1,s=0", 4, 0, 1, 0, 32,
         PartitionDiagram.from_blocks(k=6, l=2, blocks=[(0, 1), (2,), (3,), (4,), (5,), (6, 7)])),
        ("SO(4) d=1,b=1,s=2", 4, 1, 1, 2, 16,
         PartitionDiagram.from_blocks(k=5, l=5, blocks=[(0, 1), (2,), (3,), (4, 5), (6,), (7,), (8, 9)])),
    ]
    for label, n, d, b, s, batch, diag in cases:
        cm = estimate_so_cost_model(n=n, b=b, d=d, s=s, batch_size=batch, element_bytes=4)
        v = torch.randn(batch, *((n,) * diag.k), device=device, dtype=torch.float32)
        p_chi = compile_diagram_plan("SO", diag, n, contract_before_chi=False, device=device)
        p_b = compile_diagram_plan("SO", diag, n, contract_before_chi=True, device=device)
        t_chi = _time_ms(lambda: p_chi(v), device=device, warmup=5, repeats=25)
        t_b = _time_ms(lambda: p_b(v), device=device, warmup=5, repeats=25)
        print(
            f"{label:22s} | {batch:3d} | "
            f"{cm.chi_first_mults / cm.b_first_mults:8.2f}x | "
            f"{cm.chi_first_bytes / cm.b_first_bytes:8.2f}x | "
            f"{t_chi:8.3f} | {t_b:8.3f} | {t_chi / t_b:8.2f}x | "
            f"{cm.chi_first_peak_bytes/1e6:6.3f}/{cm.b_first_peak_bytes/1e6:6.3f}"
        )


def main() -> None:
    device = get_device(prefer_cuda=True)
    print(f"Precision & Cost-Model Audit on device={device} (PyTorch {torch.__version__})")
    audit_gram_eigh_precision()
    audit_so_cost_model(device)


if __name__ == "__main__":
    main()
