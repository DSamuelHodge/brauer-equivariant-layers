"""High-Order Cartesian Tensor Benchmarks (O(n) rank 4, NO Clebsch-Gordan change of basis).

Two controlled tasks:
  1. Exact degree-4 O(n) polynomial invariant regression (n = 3, 4, 6):
       (a) Pure linear contraction:  y_lin(T) = 1.5*T_{iijj} - 0.8*T_{ijij} + 0.6*T_{ijji}
       (b) Nonlinear invariant:      y_nl(T)  = y_lin(T) / (1 + ||T||_F)
     Compares Brauer O(n) (k=4 -> l=0, minimal 3-diagram basis) vs Plain MLP
     (flattened n^4 input) across 3 seeds, reporting ID MSE, fresh O(n) g-OOD MSE,
     EquivRMSE, Params, and Wall-Clock Time.

  2. Rank-4 -> Rank-4 O(n) layer scaling, Safe-SVD basis reduction, and symmetry pruning
     (n = 2, 3, 4) — plus optional e3nn.o3 exact irrep comparison when e3nn is installed
     (dim 3^4 = 81: 3x0e + 6x1e + 6x2e + 3x3e + 1x4e).
"""

from __future__ import annotations

import statistics
import time

import torch
import torch.nn as nn

from brauer_equivariant import (
    EquivariantLinear,
    EquivariantTensorNormActivation,
    apply_group_action,
    generate_diagrams,
    get_device,
    prune_diagrams_for_symmetry,
    reduce_diagram_basis,
    sample_group_element,
)

try:
    from e3nn import o3

    HAS_E3NN = True
except ImportError:
    o3 = None  # type: ignore[assignment]
    HAS_E3NN = False


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_ms(fn, device: torch.device, warmup: int = 5, repeats: int = 20) -> float:
    for _ in range(warmup):
        _ = fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = fn()
    _sync(device)
    return (time.perf_counter() - t0) * 1000.0 / repeats


def _count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def degree4_linear_invariant(T: torch.Tensor) -> torch.Tensor:
    """Exact linear O(n)-invariant polynomial on rank-4 tensor T: (B, n, n, n, n) -> (B, 1)."""
    t1 = torch.einsum("biijj->b", T)
    t2 = torch.einsum("bijij->b", T)
    t3 = torch.einsum("bijji->b", T)
    return (1.5 * t1 - 0.8 * t2 + 0.6 * t3).unsqueeze(-1)


def degree4_nonlinear_invariant(T: torch.Tensor) -> torch.Tensor:
    lin = degree4_linear_invariant(T)
    frob = torch.sqrt((T * T).sum(dim=(-4, -3, -2, -1), keepdim=False) + 1e-8).unsqueeze(-1)
    return lin / (1.0 + frob)


class BrauerDeg4Nonlinear(nn.Module):
    """Brauer O(n) rank-4 -> scalar invariant network with norm gating."""

    def __init__(self, n: int, hidden: int = 8) -> None:
        super().__init__()
        self.lin = EquivariantLinear("O", n=n, k=4, l=0, in_channels=1, out_channels=hidden, bias=True)
        self.norm_mlp = nn.Sequential(
            nn.Linear(hidden + 1, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, n, n, n, n)
        inv = self.lin(x)  # (B, hidden)
        # Exact O(n)-invariant Frobenius norm of raw rank-4 input
        frob = torch.sqrt((x * x).sum(dim=(-4, -3, -2, -1)) + 1e-8)  # (B, 1)
        return self.norm_mlp(torch.cat((inv, frob), dim=-1))


class PlainDeg4MLP(nn.Module):
    def __init__(self, n: int, hidden: int = 64) -> None:
        super().__init__()
        in_dim = n**4
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.reshape(x.shape[0], -1))


def run_degree4_invariant_regression(device: torch.device, seeds: tuple[int, ...] = (0, 1, 2)) -> None:
    print(f"\n[1] Degree-4 O(n) Polynomial Invariant Regression (seeds={seeds}, device={device})")
    hdr = (
        f"{'n':>2s} | {'Task':9s} | {'Model':19s} | {'Params':>7s} | {'Time(s)':>7s} | "
        f"{'ID MSE':>10s} | {'g-OOD MSE':>10s} | {'EquivRMSE':>10s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for n in (3, 4, 6):
        n_train, n_test = 160, 80
        # Scale entries by 1/n to keep contraction magnitudes O(1) across dimensions
        scale = 1.0 / float(n)
        g_data = torch.Generator().manual_seed(100 + n)
        x_tr = (torch.randn(n_train, 1, n, n, n, n, generator=g_data) * scale).to(device)
        x_te = (torch.randn(n_test, 1, n, n, n, n, generator=g_data) * scale).to(device)
        g_rot = sample_group_element("O", n, generator=torch.Generator().manual_seed(200 + n), dtype=torch.float32).to(device)
        gx_te = apply_group_action(g_rot, x_te, k=4)

        for task_name, fn in [("linear", degree4_linear_invariant), ("nonlinear", degree4_nonlinear_invariant)]:
            y_tr = fn(x_tr[:, 0])
            y_te = fn(x_te[:, 0])
            specs = (
                [
                    ("Brauer O(n) [4->0]", lambda: EquivariantLinear("O", n=n, k=4, l=0, in_channels=1, out_channels=1, bias=False), 0.05, 300),
                    ("Plain MLP", lambda: PlainDeg4MLP(n, hidden=64), 0.01, 300),
                ]
                if task_name == "linear"
                else [
                    ("Brauer O(n) + norm", lambda: BrauerDeg4Nonlinear(n, hidden=4), 0.03, 350),
                    ("Plain MLP", lambda: PlainDeg4MLP(n, hidden=64), 0.01, 350),
                ]
            )
            for name, factory, lr, epochs in specs:
                id_ms, ood_ms, eq_ms, t_ms = [], [], [], []
                params = 0
                for sd in seeds:
                    torch.manual_seed(sd)
                    m = factory().to(device)
                    params = _count_params(m)
                    opt = torch.optim.Adam(m.parameters(), lr=lr)
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
                    t0 = time.perf_counter()
                    for _ in range(epochs):
                        opt.zero_grad()
                        loss = ((m(x_tr) - y_tr) ** 2).mean()
                        loss.backward()
                        opt.step()
                        sched.step()
                    _sync(device)
                    t_ms.append(time.perf_counter() - t0)
                    m.eval()
                    with torch.no_grad():
                        p_id = m(x_te)
                        p_g = m(gx_te)
                        id_ms.append(((p_id - y_te) ** 2).mean().item())
                        ood_ms.append(((p_g - y_te) ** 2).mean().item())
                        eq_ms.append((p_g - p_id).pow(2).mean().sqrt().item())
                print(
                    f"{n:2d} | {task_name:9s} | {name:19s} | {params:7d} | {statistics.mean(t_ms):7.2f} | "
                    f"{statistics.mean(id_ms):10.2e} | {statistics.mean(ood_ms):10.2e} | {statistics.mean(eq_ms):10.2e}"
                )


def run_rank4_operator_scaling(device: torch.device) -> None:
    print(f"\n[2] Rank-4 -> Rank-4 O(n) Operator: Full vs Safe-SVD vs Symmetry-Pruned vs Dense ({device})")
    hdr = f"{'n':>2s} | {'Full D':>6s} | {'Red r':>5s} | {'Sym r':>5s} | {'Full(ms)':>8s} | {'Red(ms)':>8s} | {'Dense(ms)':>9s} | {'e3nn(ms)':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for n in (2, 3):
        diags = generate_diagrams("O", 4, 4, n)
        red = reduce_diagram_basis("O", 4, 4, n, method="gram_safe_svd", diagrams=diags)
        sym_kept = prune_diagrams_for_symmetry("O", diags, n, input_symmetry="sym", output_symmetry="sym")
        sym_red = reduce_diagram_basis("O", 4, 4, n, method="gram_safe_svd", diagrams=sym_kept)

        m_full = EquivariantLinear("O", n=n, k=4, l=4, in_channels=1, out_channels=1, bias=False, diagrams=diags).to(device).eval()
        m_red = EquivariantLinear("O", n=n, k=4, l=4, in_channels=1, out_channels=1, bias=False, diagrams=list(red.selected_diagrams)).to(device).eval()
        m_dns = EquivariantLinear("O", n=n, k=4, l=4, in_channels=1, out_channels=1, bias=False, backend="dense", diagrams=list(red.selected_diagrams)).to(device).eval()
        x = torch.randn(4, 1, n, n, n, n, device=device)
        with torch.no_grad():
            t_full = _time_ms(lambda: m_full(x), device, warmup=2, repeats=8)
            t_red = _time_ms(lambda: m_red(x), device, warmup=2, repeats=8)
            t_dns = _time_ms(lambda: m_dns(x), device, warmup=2, repeats=8)

        e3_s = "   (n/a)"
        if n == 3 and HAS_E3NN:
            # Exact O(3) rank-4 decomposition of (1o)^⊗4: 3x0e + 6x1e + 6x2e + 3x3e + 1x4e (dim=81)
            ir = o3.Irreps("3x0e + 6x1e + 6x2e + 3x3e + 1x4e")
            assert ir.dim == 81
            lin = o3.Linear(ir, ir).to(device).eval()
            xe = torch.randn(4, ir.dim, device=device)
            with torch.no_grad():
                t_e3 = _time_ms(lambda: lin(xe), device, warmup=3, repeats=15)
            e3_s = f"{t_e3:8.3f}"

        print(f"{n:2d} | {len(diags):6d} | {red.rank:5d} | {sym_red.rank:5d} | {t_full:8.2f} | {t_red:8.2f} | {t_dns:9.2f} | {e3_s}")


def main() -> None:
    device = get_device(prefer_cuda=True)
    print(f"High-Order Cartesian Benchmarks on device={device} (PyTorch {torch.__version__}, e3nn={HAS_E3NN})")
    run_degree4_invariant_regression(device)
    run_rank4_operator_scaling(device)


if __name__ == "__main__":
    main()
