"""Direction #2 Benchmarks:
  1. Safe-SVD vs Standard SVD vs Analytical Gram (rank, conditioning, speed, edge cases)
  2. EquivariantLinear wall-clock speedup from minimal-basis reduction (D -> r diagrams)
  3. Sparse top-pair output memory compression & latency (avoiding n^t expansion)
  4. Eager vs torch.compile benchmark (inductor on CUDA/Linux, safe fallback on Windows CPU)

Automatically uses CUDA (e.g. Google Colab T4) when available, otherwise falls back to CPU.
"""

from __future__ import annotations

import time
import warnings

import torch

from brauer_equivariant import (
    EquivariantLinear,
    PartitionDiagram,
    compile_diagram_plan,
    get_device,
    reduce_diagram_basis,
    safe_svd,
    standard_svd,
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


def section_1_safe_svd_vs_standard(device: torch.device) -> None:
    print("\n[1] Minimal-Basis Reduction: Safe-SVD vs Standard SVD vs Analytic Gram")
    header = (
        f"{'Case':14s} | {'Full D':>6s} | {'Method':14s} | {'Rank':>4s} | "
        f"{'Comp.':>5s} | {'Cond':>8s} | {'Time(ms)':>8s} | {'Driver'}"
    )
    print(header)
    print("-" * len(header))

    cases = [
        ("O", 2, 3, 3),
        ("O", 2, 4, 4),
        ("O", 3, 4, 4),
        ("Sp", 2, 2, 2),
        ("Sp", 2, 3, 3),
        ("SO", 2, 2, 2),
    ]
    for grp, n, k, l in cases:
        label = f"{grp}({n}) ({k},{l})"
        for method in ("safe_svd", "svd", "gram_safe_svd", "gram_eigh"):
            # Skip dense n^{l+k} on O(3) (4,4) (6561 cols x 105 rows is fine, ~5MB)
            r = reduce_diagram_basis(grp, k, l, n, method=method, dtype=torch.float64)
            print(
                f"{label:14s} | {r.full_count:6d} | {method:14s} | {r.rank:4d} | "
                f"{r.compression_ratio:4.2f}x | {r.condition_number:8.2e} | "
                f"{r.elapsed_ms:8.2f} | {r.driver_used}"
            )

    print("\n[1b] Safe-SVD vs Standard SVD Numerical Stress Tests (float32 / degenerate)")
    print("-" * 80)

    # (a) Repeated & zero singular values backward pass
    a_std = torch.diag(torch.tensor([2.0, 2.0, 0.0], dtype=torch.float64)).requires_grad_(True)
    u_std, _, vh_std = standard_svd(a_std)
    ((u_std[:, 0] ** 2).sum() + (vh_std[1, :] ** 2).sum()).backward()
    std_ok = bool(torch.isfinite(a_std.grad).all().item())

    a_safe = torch.diag(torch.tensor([2.0, 2.0, 0.0], dtype=torch.float64)).requires_grad_(True)
    u_safe, _, vh_safe = safe_svd(a_safe)
    ((u_safe[:, 0] ** 2).sum() + (vh_safe[1, :] ** 2).sum()).backward()
    safe_ok = bool(torch.isfinite(a_safe.grad).all().item())
    print(f"Repeated/zero SV backward finite : standard={std_ok} | safe_svd={safe_ok}")

    # (b) Extreme scaling in float32 (1e22 and 1e-22)
    torch.manual_seed(0)
    base = torch.randn(6, 5, dtype=torch.float32)
    for scale in (1e22, 1e-22):
        mat = base * scale
        u1, s1, vh1 = standard_svd(mat)
        err_std = (((u1 * s1.unsqueeze(0)) @ vh1 - mat).norm() / mat.norm()).item()
        u2, s2, vh2 = safe_svd(mat, use_double=True)
        err_safe = (((u2 * s2.unsqueeze(0)) @ vh2 - mat).norm() / mat.norm()).item()
        print(f"float32 scale {scale:6.0e} rel recon err : standard={err_std:.2e} | safe_svd={err_safe:.2e}")

    # (c) float32 rank recovery on O(2) (4, 4) (true rank = 35 out of 105)
    r_std32 = reduce_diagram_basis("O", 4, 4, 2, method="svd", dtype=torch.float32)
    r_safe32 = reduce_diagram_basis("O", 4, 4, 2, method="safe_svd", dtype=torch.float32)
    print(
        f"float32 O(2) (4,4) rank (true=35): standard={r_std32.rank} (tol={r_std32.tol:.2e}) "
        f"| safe_svd={r_safe32.rank} (tol={r_safe32.tol:.2e})"
    )


def section_2_reduced_layer_speedup(device: torch.device) -> None:
    print(f"\n[2] EquivariantLinear Forward Speedup: Full Spanning Set vs Reduced Basis ({device})")
    header = (
        f"{'Layer':14s} | {'Full D':>6s} | {'Rank r':>6s} | {'Full(ms)':>8s} | "
        f"{'Red.(ms)':>8s} | {'Speedup':>7s} | {'Param Cut':>9s}"
    )
    print(header)
    print("-" * len(header))

    configs = [
        ("O", 2, 3, 3, 16),
        ("O", 2, 4, 4, 16),
        ("Sp", 2, 3, 3, 16),
        ("SO", 2, 2, 2, 16),
    ]
    for grp, n, k, l, batch in configs:
        method = "safe_svd" if grp == "SO" else "gram_safe_svd"
        full_mod = EquivariantLinear(grp, n, k, l, in_channels=2, out_channels=2, bias=False, reduce_basis=False).to(device)
        red_mod = EquivariantLinear(grp, n, k, l, in_channels=2, out_channels=2, bias=False, reduce_basis=method).to(device)
        x = torch.randn(batch, 2, *((n,) * k), device=device)
        t_full = _time_ms(lambda: full_mod(x), device=device, warmup=3, repeats=15)
        t_red = _time_ms(lambda: red_mod(x), device=device, warmup=3, repeats=15)
        p_cut = 1.0 - (red_mod.num_basis / full_mod.full_num_basis)
        print(
            f"{grp}({n}) ({k},{l})  | {full_mod.full_num_basis:6d} | {red_mod.num_basis:6d} | "
            f"{t_full:8.3f} | {t_red:8.3f} | {t_full/t_red:6.2f}x | {p_cut*100:8.1f}%"
        )


def section_3_sparse_top_pairs(device: torch.device) -> None:
    print(f"\n[3] Sparse Top-Pair Output: Memory & Latency ({device})")
    # Diagram (k=2, l=6) with b=1 bottom pair, t=3 top pairs -> core is scalar!
    d = PartitionDiagram.from_blocks(k=2, l=6, blocks=[(0, 1), (2, 3), (4, 5), (6, 7)])
    header = (
        f"{'n':>3s} | {'Core(B)':>9s} | {'Dense(B)':>12s} | {'MemRatio':>9s} | "
        f"{'Dense(ms)':>9s} | {'Sparse(ms)':>10s} | {'Speedup':>7s}"
    )
    print(header)
    print("-" * len(header))

    batch = 8
    for n in (4, 6, 8, 10):
        v = torch.randn(batch, n, n, device=device)
        plan = compile_diagram_plan("O", d, n, device=device)
        sp = plan(v, sparse_output=True)
        t_sparse = _time_ms(lambda: plan(v, sparse_output=True), device=device, warmup=5, repeats=25)
        if sp.dense_bytes <= 256_000_000:
            t_dense = _time_ms(lambda: plan(v, sparse_output=False), device=device, warmup=3, repeats=15)
            d_ms = f"{t_dense:9.3f}"
            spd = f"{t_dense/t_sparse:6.1f}x"
        else:
            d_ms = "   (skip)"
            spd = "      -"
        print(
            f"{n:3d} | {sp.core_bytes:9d} | {sp.dense_bytes:12d} | "
            f"{sp.compression_ratio:8.0f}x | {d_ms} | {t_sparse:10.3f} | {spd}"
        )


def section_4_torch_compile(device: torch.device) -> None:
    print(f"\n[4] Eager vs torch.compile ({device})")
    if not hasattr(torch, "compile"):
        print("torch.compile unavailable in this PyTorch version.")
        return

    mod = EquivariantLinear("O", n=6, k=2, l=2, in_channels=4, out_channels=4, bias=True).to(device).eval()
    x = torch.randn(32, 4, 6, 6, device=device)

    with torch.no_grad():
        t_eager = _time_ms(lambda: mod(x), device=device, warmup=5, repeats=30)
    print(f"O(6) (2,2) C=4->4 B=32 | eager     : {t_eager:7.3f} ms")

    for backend in ("inductor", "aot_eager"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                compiled = torch.compile(mod, backend=backend)
                with torch.no_grad():
                    # Warmup triggers compilation
                    _ = compiled(x)
                    t_comp = _time_ms(lambda: compiled(x), device=device, warmup=5, repeats=30)
            print(f"O(6) (2,2) C=4->4 B=32 | {backend:9s} : {t_comp:7.3f} ms ({t_eager/t_comp:.2f}x)")
        except Exception as exc:
            short = str(exc).splitlines()[0][:90]
            print(f"O(6) (2,2) C=4->4 B=32 | {backend:9s} : unavailable ({short})")


def main() -> None:
    device = get_device(prefer_cuda=True)
    print(f"Direction #2 benchmarks on device={device} (PyTorch {torch.__version__})")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print("=" * 84)
    section_1_safe_svd_vs_standard(device)
    section_2_reduced_layer_speedup(device)
    section_3_sparse_top_pairs(device)
    section_4_torch_compile(device)


if __name__ == "__main__":
    main()
