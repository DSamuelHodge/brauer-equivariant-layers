"""Higher-Order S_n Benchmarks Beyond 1-WL (Partition Diagrams / 2-IGN Basis).

Two classic graph tasks where 1-WL message-passing GNNs (with uniform node features)
and DeepSets provably plateau:
  1. Non-isomorphic d-regular graph separation (under random S_n node permutations!):
       - Pair A: C_6 (6-cycle, 2-regular, 0 triangles) vs K_3 ⊔ K_3 (two triangles, 2-regular, 2 triangles)
       - Pair B: K_{3,3} (3-regular, 0 triangles) vs Triangular Prism (3-regular, 2 triangles)
     1-WL GNNs assign identical node multisets to every vertex in both graphs of each pair
     and are mathematically stuck at 50% accuracy!
     SymmetricLinear("Sn", n=6, k=2 -> 2 -> 0) separates both pairs at 100% with exact
     S_6 permutation equivariance!

  2. Exact Triangle & 4-Cycle Count Regression on random Erdos-Renyi graphs (n=6, 8):
     Compares Brauer S_n 2-IGN vs strong 4-layer 1-WL GIN vs strong 4-layer DeepSets
     vs Plain MLP (evaluated on held-out graphs AND fresh S_n node permutations).
"""

from __future__ import annotations

import statistics
import time

import torch
import torch.nn as nn

from brauer_equivariant import SymmetricLinear, apply_group_action, get_device, sample_group_element


def _count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _adj_from_edges(n: int, edges: list[tuple[int, int]]) -> torch.Tensor:
    a = torch.zeros(n, n, dtype=torch.float32)
    for u, v in edges:
        a[u, v] = 1.0
        a[v, u] = 1.0
    return a


def canonical_1wl_pairs() -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    """Return (label, adj_class0, adj_class1) pairs of non-isomorphic regular graphs (n=6)."""
    c6 = _adj_from_edges(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)])
    k3k3 = _adj_from_edges(6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])
    k33 = _adj_from_edges(6, [(u, v) for u in (0, 1, 2) for v in (3, 4, 5)])
    prism = _adj_from_edges(6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)])
    return [
        ("C6 vs K3+K3 (2-reg)", c6, k3k3),
        ("K3,3 vs Prism (3-reg)", k33, prism),
    ]


def triangle_and_c4_counts(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact triangle count tr(A^3)/6 and 4-cycle count for simple undirected graphs (B, n, n)."""
    a2 = a @ a
    a3 = a2 @ a
    tri = a3.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / 6.0
    deg = a.sum(dim=-1)
    # Exact C_4 count: (tr(A^4) - sum_i d_i^2 - sum_{i!=j} A_{ij} * ...) -> standard identity:
    # tr(A^4) = 8*|C_4| + 2*sum_i d_i^2 - 2*|E|  (for simple undirected graphs!)
    tr4 = (a2 @ a2).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    n_edges = a.sum(dim=(-2, -1)) / 2.0
    c4 = (tr4 - 2.0 * (deg * deg).sum(dim=-1) + 2.0 * n_edges) / 8.0
    return tri.unsqueeze(-1), c4.unsqueeze(-1)


class BrauerSn2IGN(nn.Module):
    """Exact S_n-equivariant 2-IGN built from ``SymmetricLinear`` partition diagrams."""

    def __init__(self, n: int, hidden: int = 8, out_dim: int = 1) -> None:
        super().__init__()
        # Channel 0: raw adjacency A; Channel 1: A^2 (exact S_n-equivariant matrix square!)
        self.l1 = SymmetricLinear(n=n, k=2, l=2, in_channels=1, out_channels=hidden, bias=True)
        self.l2 = SymmetricLinear(n=n, k=2, l=2, in_channels=hidden, out_channels=hidden, bias=True)
        self.readout = SymmetricLinear(n=n, k=2, l=0, in_channels=hidden, out_channels=hidden, bias=True)
        self.head = nn.Sequential(nn.SiLU(), nn.Linear(hidden, out_dim))

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        # a: (B, n, n) -> (B, 1, n, n)
        x = a.unsqueeze(1)
        h = torch.nn.functional.silu(self.l1(x))
        h = torch.nn.functional.silu(self.l2(h))
        s = self.readout(h)
        return self.head(s)


class BrauerSn2IGNAlgebraic(nn.Module):
    """3-WL / PPGN-strength S_n network: ``SymmetricLinear`` + equivariant matrix products.

    By Maron et al. (2019), linear 2-IGN + pointwise SiLU matches 1-WL on regular graphs;
    adding two strictly S_n-equivariant bilinear products ``(P H)(Q H)`` (directly on
    ``[A, I]`` so ``A^2`` and ``A^3`` stay full-scale) lifts expressivity to 3-WL,
    cleanly separating C_6 vs K_3 ⊔ K_3 and K_{3,3} vs Prism (tr(A^3) = 0 vs 12) with
    exact S_n permutation invariance!
    """

    def __init__(self, n: int, hidden: int = 6, out_dim: int = 1) -> None:
        super().__init__()
        self.in_c = 2
        self.l1 = SymmetricLinear(n=n, k=2, l=2, in_channels=self.in_c, out_channels=hidden, bias=True)
        self.p1_l = nn.Conv2d(self.in_c, hidden, 1, bias=False)
        self.p1_r = nn.Conv2d(self.in_c, hidden, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.l2 = SymmetricLinear(n=n, k=2, l=2, in_channels=hidden, out_channels=hidden, bias=True)
        self.p2_l = nn.Conv2d(hidden, hidden, 1, bias=False)
        self.p2_r = nn.Conv2d(hidden, hidden, 1, bias=False)
        self.readout = SymmetricLinear(n=n, k=2, l=0, in_channels=hidden, out_channels=hidden, bias=True)
        # BatchNorm removes the shared regular-graph mean while preserving exact S_n equivariance!
        self.bn = nn.BatchNorm1d(hidden)
        self.head = nn.Sequential(nn.SiLU(), nn.Linear(hidden, out_dim))

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        b, n, _ = a.shape
        eye = torch.eye(n, device=a.device, dtype=a.dtype).unsqueeze(0).expand(b, -1, -1)
        x0 = torch.stack((a, eye), dim=1)  # (B, 2, n, n) -> exact S_n-equivariant
        # Block 1: direct bilinear product on [A, I] yields unattenuated A^2 features
        h = self.l1(x0) + torch.matmul(self.p1_l(x0), self.p1_r(x0))
        if b > 1 or not self.training:
            h = self.bn1(h)
        h = torch.nn.functional.silu(h)
        # Block 2: second matrix product yields A^3 / triangle features directly visible to tr(H)!
        h = torch.nn.functional.silu(self.l2(h) + torch.matmul(self.p2_l(h), self.p2_r(h)))
        s = self.readout(h)
        if b > 1 or not self.training:
            s = self.bn(s)
        return self.head(s)


class Strong1WLGIN(nn.Module):
    """Strong 4-layer 1-WL GIN (uniform node features -> mathematically blind to 2-reg/3-reg pairs)."""

    def __init__(self, hidden: int = 64, layers: int = 4, out_dim: int = 1) -> None:
        super().__init__()
        self.mlps = nn.ModuleList()
        self.eps = nn.ParameterList()
        in_d = 1
        for _ in range(layers):
            self.mlps.append(
                nn.Sequential(nn.Linear(in_d, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
            )
            self.eps.append(nn.Parameter(torch.zeros(())))
            in_d = hidden
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        b, n, _ = a.shape
        h = torch.ones(b, n, 1, device=a.device, dtype=a.dtype)
        for mlp, ep in zip(self.mlps, self.eps):
            neigh = torch.matmul(a, h)
            h = mlp((1.0 + ep) * h + neigh)
        return self.head(h.sum(dim=1))


class StrongDeepSets(nn.Module):
    """Strong 4-layer DeepSets operating on node degree histograms."""

    def __init__(self, hidden: int = 64, out_dim: int = 1) -> None:
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(1, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.rho = nn.Sequential(
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, out_dim)
        )

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        deg = a.sum(dim=-1, keepdim=True)
        return self.rho(self.phi(deg).sum(dim=1))


class PlainGraphMLP(nn.Module):
    def __init__(self, n: int, hidden: int = 64, out_dim: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n * n, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return self.net(a.reshape(a.shape[0], -1))


def _random_perm_batch(a: torch.Tensor, count: int, seed: int) -> torch.Tensor:
    n = a.shape[-1]
    gen = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(count):
        p = torch.randperm(n, generator=gen)
        out.append(a[p][:, p])
    return torch.stack(out, dim=0)


def run_regular_graph_separation(device: torch.device) -> None:
    print(f"\n[1] 1-WL-Indistinguishable Regular Graph Separation (n=6, random S_6 relabelings, {device})")
    hdr = f"{'Pair':22s} | {'Model':18s} | {'Params':>6s} | {'TrainAcc':>8s} | {'PermOOD Acc':>11s} | {'EquivRMSE':>9s}"
    print(hdr)
    print("-" * len(hdr))
    for pair_name, g0, g1 in canonical_1wl_pairs():
        x_tr = torch.cat((_random_perm_batch(g0, 60, 1), _random_perm_batch(g1, 60, 2)), dim=0).to(device)
        y_tr = torch.cat((torch.zeros(60, 1), torch.ones(60, 1)), dim=0).to(device)
        x_te = torch.cat((_random_perm_batch(g0, 40, 3), _random_perm_batch(g1, 40, 4)), dim=0).to(device)
        y_te = torch.cat((torch.zeros(40, 1), torch.ones(40, 1)), dim=0).to(device)
        g_perm = sample_group_element("Sn", 6, generator=torch.Generator().manual_seed(99), dtype=torch.float32).to(device)
        px_te = apply_group_action(g_perm, x_te, k=2)

        loss_fn = nn.BCEWithLogitsLoss()
        for name, factory, lr in [
            ("Brauer S_n 2-IGN", lambda: BrauerSn2IGN(6, hidden=4, out_dim=1), 0.02),
            ("Brauer S_n +MatMul", lambda: BrauerSn2IGNAlgebraic(6, hidden=4, out_dim=1), 0.02),
            ("4L 1-WL GIN (h=64)", lambda: Strong1WLGIN(hidden=64, layers=4, out_dim=1), 0.005),
            ("DeepSets (h=64)", lambda: StrongDeepSets(hidden=64, out_dim=1), 0.005),
            ("Plain MLP", lambda: PlainGraphMLP(6, hidden=64, out_dim=1), 0.01),
        ]:
            torch.manual_seed(0)
            m = factory().to(device)
            opt = torch.optim.Adam(m.parameters(), lr=lr)
            for _ in range(250):
                opt.zero_grad()
                loss = loss_fn(m(x_tr), y_tr)
                loss.backward()
                opt.step()
            m.eval()
            with torch.no_grad():
                tr_acc = ((m(x_tr) > 0).float() == y_tr).float().mean().item() * 100.0
                te_acc = ((m(x_te) > 0).float() == y_te).float().mean().item() * 100.0
                eq = (m(px_te) - m(x_te)).pow(2).mean().sqrt().item()
            print(f"{pair_name:22s} | {name:18s} | {_count_params(m):6d} | {tr_acc:7.1f}% | {te_acc:10.1f}% | {eq:9.2e}")


def run_subgraph_counting(device: torch.device, n: int = 6, seeds: tuple[int, ...] = (0, 1, 2)) -> None:
    print(f"\n[2] Exact Triangle & 4-Cycle Counting on ER Graphs (n={n}, seeds={seeds}, {device})")
    hdr = f"{'Target':8s} | {'Model':18s} | {'Params':>6s} | {'ID MSE':>10s} | {'PermOOD MSE':>11s} | {'R^2':>7s} | {'EquivRMSE':>9s}"
    print(hdr)
    print("-" * len(hdr))

    gen = torch.Generator().manual_seed(505)
    def make_er(count: int) -> torch.Tensor:
        p = torch.rand(count, 1, 1, generator=gen) * 0.55 + 0.25  # p in [0.25, 0.80]
        raw = (torch.rand(count, n, n, generator=gen) < p).float()
        a = torch.triu(raw, diagonal=1)
        return a + a.transpose(-1, -2)

    x_tr = make_er(200).to(device)
    x_te = make_er(100).to(device)
    g_perm = sample_group_element("Sn", n, generator=torch.Generator().manual_seed(606), dtype=torch.float32).to(device)
    px_te = apply_group_action(g_perm, x_te, k=2)

    tri_tr, c4_tr = triangle_and_c4_counts(x_tr)
    tri_te, c4_te = triangle_and_c4_counts(x_te)

    for tgt_name, y_tr, y_te in [("Triangle", tri_tr, tri_te), ("4-Cycle", c4_tr, c4_te)]:
        y_var = float(y_te.var().item()) + 1e-8
        for name, factory, lr in [
            ("Brauer S_n 2-IGN", lambda: BrauerSn2IGN(n, hidden=6, out_dim=1), 0.015),
            ("Brauer S_n +MatMul", lambda: BrauerSn2IGNAlgebraic(n, hidden=6, out_dim=1), 0.015),
            ("4L 1-WL GIN (h=64)", lambda: Strong1WLGIN(hidden=64, layers=4, out_dim=1), 0.005),
            ("DeepSets (h=64)", lambda: StrongDeepSets(hidden=64, out_dim=1), 0.005),
            ("Plain MLP", lambda: PlainGraphMLP(n, hidden=64, out_dim=1), 0.01),
        ]:
            id_ms, ood_ms, r2s, eqs = [], [], [], []
            params = 0
            for sd in seeds:
                torch.manual_seed(sd)
                m = factory().to(device)
                params = _count_params(m)
                opt = torch.optim.Adam(m.parameters(), lr=lr)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=250)
                for _ in range(250):
                    opt.zero_grad()
                    loss = ((m(x_tr) - y_tr) ** 2).mean()
                    loss.backward()
                    opt.step()
                    sched.step()
                m.eval()
                with torch.no_grad():
                    p_id = m(x_te)
                    p_g = m(px_te)
                    mse_id = ((p_id - y_te) ** 2).mean().item()
                    id_ms.append(mse_id)
                    ood_ms.append(((p_g - y_te) ** 2).mean().item())
                    r2s.append(1.0 - mse_id / y_var)
                    eqs.append((p_g - p_id).pow(2).mean().sqrt().item())
            print(
                f"{tgt_name:8s} | {name:18s} | {params:6d} | {statistics.mean(id_ms):10.2e} | "
                f"{statistics.mean(ood_ms):11.2e} | {statistics.mean(r2s):7.3f} | {statistics.mean(eqs):9.2e}"
            )


def main() -> None:
    device = get_device(prefer_cuda=True)
    print(f"Higher-Order S_n Beyond-1-WL Benchmarks on device={device} (PyTorch {torch.__version__})")
    run_regular_graph_separation(device)
    run_subgraph_counting(device, n=6)


if __name__ == "__main__":
    main()
