"""Runnable demo reproducing Pearce-Crump (2023) worked examples and benchmarks."""

from __future__ import annotations

import torch

from brauer_equivariant import (
    PartitionDiagram,
    benchmark_diagram,
    compute_flops,
    factor,
    format_perm_cycles,
    matrix_mult,
    naive_matrix_mult,
)


def main() -> None:
    print("=" * 72)
    print("Pearce-Crump (2023) arXiv:2304.14165 — PyTorch Verification & Benchmarks")
    print("=" * 72)

    # 1. Worked examples
    examples = [
        (
            "O(n)  (5,5)-Brauer  [App. D.1, Fig. 2a]",
            "O",
            3,
            PartitionDiagram.from_blocks(
                k=5, l=5, blocks=[(2, 4), (1, 10), (3, 9), (5, 8), (6, 7)], one_indexed=True
            ),
        ),
        (
            "Sp(n) (5,5)-Brauer  [App. D.2, Fig. 2a]",
            "Sp",
            2,
            PartitionDiagram.from_blocks(
                k=5, l=5, blocks=[(2, 4), (1, 10), (3, 9), (5, 8), (6, 7)], one_indexed=True
            ),
        ),
        (
            "SO(3) (4+5)\\3 Grood [App. D.3, Fig. 2b]",
            "SO",
            3,
            PartitionDiagram.from_blocks(
                k=5, l=4, blocks=[(1,), (2, 3), (4, 7), (5,), (6,), (8, 9)], one_indexed=True
            ),
        ),
        (
            "S_4   (5,4)-Part.   [App. E.0.1, Fig. 6]",
            "Sn",
            4,
            PartitionDiagram.from_blocks(
                k=5, l=4, blocks=[(1, 8), (2, 3, 7), (4,), (5, 6, 9)], one_indexed=True
            ),
        ),
    ]

    print("\n1. Worked Examples from Paper:")
    print("-" * 72)
    for label, grp, n, diag in examples:
        t_order = "top" if grp in ("O", "Sp") else "bottom"
        fact = factor(grp, diag, n=n, through_order=t_order)
        v = torch.randn((n,) * diag.k, dtype=torch.float64)
        out_a = matrix_mult(grp, diag, v, n, through_order=t_order)
        out_d = naive_matrix_mult(grp, diag, v, n)
        max_err = (out_a - out_d).abs().max().item()
        print(
            f"{label}: sigma_k={format_perm_cycles(fact.sigma_k):>8s}, "
            f"sigma_l={format_perm_cycles(fact.sigma_l):>6s}, "
            f"planar={fact.planar_diagram.is_planar()}, max_err={max_err:.2e}"
        )

    # 2. Benchmarks & Theoretical FLOPs
    bench_cases = [
        (
            "O(4) (4,4) [t=1,d=2,b=1]",
            "O",
            4,
            PartitionDiagram.from_blocks(
                k=4, l=4, blocks=[(1, 2), (3, 5), (4, 6), (7, 8)], one_indexed=True
            ),
        ),
        (
            "O(5) (4,4) [t=2,d=0,b=2]",
            "O",
            5,
            PartitionDiagram.from_blocks(
                k=4, l=4, blocks=[(1, 2), (3, 4), (5, 6), (7, 8)], one_indexed=True
            ),
        ),
        (
            "Sp(4) (4,4) [t=1,d=2,b=1]",
            "Sp",
            4,
            PartitionDiagram.from_blocks(
                k=4, l=4, blocks=[(1, 2), (3, 5), (4, 6), (7, 8)], one_indexed=True
            ),
        ),
        (
            "SO(3) (5,4) [t=1,d=1,b=1,s=1]",
            "SO",
            3,
            PartitionDiagram.from_blocks(
                k=5, l=4, blocks=[(1,), (2, 3), (4, 7), (5,), (6,), (8, 9)], one_indexed=True
            ),
        ),
        (
            "SO(3) (5,6) [t=1,d=1,b=2,s=3]",
            "SO",
            3,
            PartitionDiagram.from_blocks(
                k=5, l=6, blocks=[(1, 2), (3, 7), (4,), (5,), (6,), (8, 9), (10, 11)], one_indexed=True
            ),
        ),
        (
            "SO(4) (6,2) [t=1,d=0,b=1,s=0]",
            "SO",
            4,
            PartitionDiagram.from_blocks(
                k=6, l=2, blocks=[(1, 2), (3,), (4,), (5,), (6,), (7, 8)], one_indexed=True
            ),
        ),
        (
            "S_4 (4,4) [t=1,d=2,b=1]",
            "Sn",
            4,
            PartitionDiagram.from_blocks(
                k=4, l=4, blocks=[(1, 2), (3, 5), (4, 6), (7, 8)], one_indexed=True
            ),
        ),
    ]

    print("\n2. Theoretical FLOPs & Empirical CPU Benchmarks (batch_size=1, float32):")
    print("-" * 72)
    for label, grp, n, diag in bench_cases:
        if grp == "SO" and not diag.is_valid_for("SO", n=n):
            continue
        fl = compute_flops(grp, diag, n)
        res = benchmark_diagram(grp, diag, n, batch_size=1, warmup=5, repeats=40)
        extra = ""
        if "so_b_before_chi_ms" in res:
            extra = (
                f" | B-first={res['so_b_before_chi_ms']:.3f} ms "
                f"(muls: {fl.opt_so_mults:,} vs {fl.algo1_mults:,})"
            )
        if "einsum_ms" in res:
            extra += f" | einsum={res['einsum_ms']:.3f} ms"
        dense_str = (
            f"{res['dense_ms']:.3f} ms ({res['speedup_vs_dense']:.1f}x)"
            if "dense_ms" in res
            else "skipped (>64M)"
        )
        print(
            f"{label}\n"
            f"  FLOPs (mults): naive={fl.naive_mults:,} vs algo1={fl.algo1_mults:,} "
            f"({fl.theoretical_speedup:,.1f}x fewer)\n"
            f"  Time:          algo1={res['algorithm1_ms']:.3f} ms | dense={dense_str}{extra}"
        )

    # 3. Scaling benchmarks (larger n & batch) showing wall-clock crossover vs dense GEMM
    print("\n3. Scaling Benchmarks — O(n) (k=4, l=4, t=1, d=2, b=1), batch=32, float32:")
    print("-" * 72)
    d_scale = PartitionDiagram.from_blocks(
        k=4, l=4, blocks=[(1, 2), (3, 5), (4, 6), (7, 8)], one_indexed=True
    )
    for n in [4, 6, 8, 10]:
        fl = compute_flops("O", d_scale, n)
        res = benchmark_diagram("O", d_scale, n, batch_size=32, warmup=3, repeats=15)
        dense_str = (
            f"{res['dense_ms']:.3f} ms ({res['speedup_vs_dense']:.1f}x)"
            if "dense_ms" in res
            else "skipped (>64M)"
        )
        print(
            f"n={n:2d} | mults: {fl.naive_mults:>13,} vs {fl.algo1_mults:>5,} "
            f"({fl.theoretical_speedup:>9,.0f}x) | algo1={res['algorithm1_ms']:.3f} ms "
            f"| dense={dense_str} | einsum={res['einsum_ms']:.3f} ms"
        )

    print("\n4. Scaling Benchmarks — O(n) (k=4, l=4, t=2, d=0, b=2), batch=16, float32:")
    print("-" * 72)
    d_scale2 = PartitionDiagram.from_blocks(
        k=4, l=4, blocks=[(1, 2), (3, 4), (5, 6), (7, 8)], one_indexed=True
    )
    for n in [4, 6, 8, 12]:
        fl = compute_flops("O", d_scale2, n)
        res = benchmark_diagram("O", d_scale2, n, batch_size=16, warmup=3, repeats=15)
        dense_str = (
            f"{res['dense_ms']:.3f} ms ({res['speedup_vs_dense']:.1f}x)"
            if "dense_ms" in res
            else "skipped (>64M)"
        )
        print(
            f"n={n:2d} | mults: {fl.naive_mults:>13,} vs {fl.algo1_mults:>5,} "
            f"({fl.theoretical_speedup:>9,.0f}x) | algo1={res['algorithm1_ms']:.3f} ms "
            f"| dense={dense_str} | einsum={res['einsum_ms']:.3f} ms"
        )

    print("\n5. SO(3) Contraction Ordering — (k=7, l=6, t=1, d=1, b=3, s=3), batch=16:")
    print("-" * 72)
    d_so = PartitionDiagram.from_blocks(
        k=7,
        l=6,
        blocks=[(1, 2), (3, 7), (4,), (5,), (6,), (8, 9), (10, 11), (12, 13)],
        one_indexed=True,
    )
    fl = compute_flops("SO", d_so, 3)
    res = benchmark_diagram("SO", d_so, 3, batch_size=16, warmup=3, repeats=15)
    print(
        f"SO(3) | mults: naive={fl.naive_mults:,} | "
        f"paper(chi-first)={fl.algo1_mults:,} ({res['algorithm1_ms']:.3f} ms) | "
        f"B-first={fl.opt_so_mults:,} ({res['so_b_before_chi_ms']:.3f} ms, "
        f"{fl.algo1_mults / fl.opt_so_mults:,.1f}x fewer mults)"
    )


if __name__ == "__main__":
    main()
