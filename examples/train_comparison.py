"""Local training comparison: Brauer/Partition Equivariant Networks vs Plain MLPs.

Compares parameter count, training time, in-distribution MSE, out-of-distribution
group-transformed MSE, and equivariance error across all four classical groups:
    1. O(3)  - Invariant matrix functional:  f(A) = 2*tr(A) + 0.5*||A||_F^2 - 1
    2. SO(3) - Cross product (equivariant):  f(u ⊗ v) = u × v   (vs O(3) & plain MLP)
    3. Sp(4) - Symplectic bilinear form:     f(u ⊗ v) = u^T Ω v
    4. S_4   - Permutation-equivariant map:  y_i = 2*A_ii + sum_j A_ij - 0.5*sum_j A_ji

Uses CUDA automatically if available, otherwise falls back cleanly to CPU.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn as nn

from brauer_equivariant import (
    EquivariantMLP,
    OrthogonalLinear,
    SpecialOrthogonalLinear,
    SymmetricLinear,
    SymplecticLinear,
    apply_group_action,
    get_device,
    sample_group_element,
    symplectic_form,
)


class PlainMLP(nn.Module):
    """Simple unconstrained MLP baseline operating on flattened tensor inputs."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, out_shape: tuple[int, ...]) -> None:
        super().__init__()
        self.out_shape = out_shape
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.reshape(x.shape[0], -1)).reshape(x.shape[0], *self.out_shape)


@dataclass
class TaskResult:
    task: str
    model_name: str
    n_train: int
    params: int
    train_sec: float
    id_mse: float
    ood_group_mse: float
    equiv_err: float


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_and_eval(
    *,
    task: str,
    model_name: str,
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    group: str,
    n: int,
    k_in: int,
    l_out: int,
    epochs: int,
    lr: float,
    device: torch.device,
    seed: int = 42,
) -> TaskResult:
    model = model.to(device)
    x_train, y_train = x_train.to(device), y_train.to(device)
    x_test, y_test = x_test.to(device), y_test.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(x_train), y_train)
        loss.backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        pred_id = model(x_test)
        id_mse = loss_fn(pred_id, y_test).item()

        # Evaluate under 8 fresh random group transformations g in G
        gen = torch.Generator(device="cpu").manual_seed(seed + 999)
        ood_mses = []
        eq_errs = []
        for _ in range(8):
            g = sample_group_element(group, n, generator=gen, dtype=x_test.dtype).to(device)
            gx = apply_group_action(g, x_test, k_in)
            gy = apply_group_action(g, y_test, l_out)
            gpred_expected = apply_group_action(g, pred_id, l_out)
            gpred_actual = model(gx)
            ood_mses.append(loss_fn(gpred_actual, gy).item())
            eq_errs.append((gpred_actual - gpred_expected).pow(2).mean().sqrt().item())

    return TaskResult(
        task=task,
        model_name=model_name,
        n_train=x_train.shape[0],
        params=count_params(model),
        train_sec=elapsed,
        id_mse=id_mse,
        ood_group_mse=sum(ood_mses) / len(ood_mses),
        equiv_err=sum(eq_errs) / len(eq_errs),
    )


def print_results(results: list[TaskResult]) -> None:
    header = (
        f"{'Task':18s} | {'Model':16s} | {'N':>3s} | {'Params':>6s} | "
        f"{'Time(s)':>7s} | {'ID MSE':>10s} | {'g-OOD MSE':>10s} | {'Equiv RMSE':>10s}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.task:18s} | {r.model_name:16s} | {r.n_train:3d} | {r.params:6d} | "
            f"{r.train_sec:7.2f} | {r.id_mse:10.2e} | {r.ood_group_mse:10.2e} | {r.equiv_err:10.2e}"
        )


def run_all() -> None:
    device = get_device(prefer_cuda=True)
    print(f"Running local training comparison on device: {device} (PyTorch {torch.__version__})")
    print("=" * 102)

    all_results: list[TaskResult] = []
    n_test = 200

    # ------------------------------------------------------------------
    # Task 1: O(3) invariant matrix functional: 2*tr(A) + 0.5*||A||_F^2 - 1
    # ------------------------------------------------------------------
    def make_o3_data(num: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator().manual_seed(seed)
        a = torch.randn(num, 1, 3, 3, generator=gen)
        tr = torch.einsum("bii->b", a[:, 0])
        frob2 = (a[:, 0] ** 2).sum(dim=(-2, -1))
        y = (2.0 * tr + 0.5 * frob2 - 1.0).unsqueeze(1)
        return a, y

    x_te, y_te = make_o3_data(n_test, seed=101)
    for n_tr in [24, 128]:
        x_tr, y_tr = make_o3_data(n_tr, seed=1)
        torch.manual_seed(10)
        eq_mod = EquivariantMLP("O", n=3, orders=[2, 2, 0], channels=[1, 4, 1], bias=True)
        all_results.append(
            train_and_eval(
                task="O(3) invariant", model_name="Brauer O(3) MLP",
                model=eq_mod, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te,
                group="O", n=3, k_in=2, l_out=0, epochs=250, lr=0.04, device=device,
            )
        )
        torch.manual_seed(10)
        plain = PlainMLP(in_dim=9, hidden=32, out_dim=1, out_shape=(1,))
        all_results.append(
            train_and_eval(
                task="O(3) invariant", model_name="Plain MLP",
                model=plain, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te,
                group="O", n=3, k_in=2, l_out=0, epochs=250, lr=0.02, device=device,
            )
        )

    # ------------------------------------------------------------------
    # Task 2: SO(3) equivariant cross product: u ⊗ v -> u × v
    # ------------------------------------------------------------------
    def make_so3_data(num: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator().manual_seed(seed)
        u = torch.randn(num, 3, generator=gen)
        v = torch.randn(num, 3, generator=gen)
        x = torch.einsum("bi,bj->bij", u, v).unsqueeze(1)
        y = torch.linalg.cross(u, v).unsqueeze(1)
        return x, y

    x_te, y_te = make_so3_data(n_test, seed=202)
    for n_tr in [8, 64]:
        x_tr, y_tr = make_so3_data(n_tr, seed=2)
        torch.manual_seed(20)
        so_mod = SpecialOrthogonalLinear(n=3, k=2, l=1, in_channels=1, out_channels=1, bias=False)
        all_results.append(
            train_and_eval(
                task="SO(3) cross prod", model_name="Brauer SO(3)",
                model=so_mod, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te,
                group="SO", n=3, k_in=2, l_out=1, epochs=200, lr=0.08, device=device,
            )
        )
        torch.manual_seed(20)
        plain = PlainMLP(in_dim=9, hidden=32, out_dim=3, out_shape=(1, 3))
        all_results.append(
            train_and_eval(
                task="SO(3) cross prod", model_name="Plain MLP",
                model=plain, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te,
                group="SO", n=3, k_in=2, l_out=1, epochs=200, lr=0.02, device=device,
            )
        )

    # Note: O(3) CANNOT represent u × v (no (2,1)-Brauer diagrams exist!)
    o3_no_map = OrthogonalLinear(n=3, k=2, l=1, in_channels=1, out_channels=1, bias=False)
    x_tr, y_tr = make_so3_data(64, seed=2)
    all_results.append(
        train_and_eval(
            task="SO(3) cross prod", model_name="Brauer O(3)*",
            model=o3_no_map, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te,
            group="O", n=3, k_in=2, l_out=1, epochs=1, lr=0.0, device=device,
        )
        if o3_no_map.num_basis > 0
        else TaskResult(
            task="SO(3) cross prod",
            model_name="Brauer O(3)*",
            n_train=64,
            params=0,
            train_sec=0.0,
            id_mse=(y_te ** 2).mean().item(),
            ood_group_mse=(y_te ** 2).mean().item(),
            equiv_err=0.0,
        )
    )

    # ------------------------------------------------------------------
    # Task 3: Sp(4) invariant symplectic bilinear form: u^T Ω v + 0.5
    # ------------------------------------------------------------------
    omega4 = symplectic_form(4, dtype=torch.float32)

    def make_sp4_data(num: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator().manual_seed(seed)
        x = torch.randn(num, 1, 4, 4, generator=gen)
        y = (torch.einsum("bij,ij->b", x[:, 0], omega4) + 0.5).unsqueeze(1)
        return x, y

    x_te, y_te = make_sp4_data(n_test, seed=303)
    for n_tr in [8, 64]:
        x_tr, y_tr = make_sp4_data(n_tr, seed=3)
        torch.manual_seed(30)
        sp_mod = SymplecticLinear(n=4, k=2, l=0, in_channels=1, out_channels=1, bias=True)
        all_results.append(
            train_and_eval(
                task="Sp(4) bilinear", model_name="Brauer Sp(4)",
                model=sp_mod, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te,
                group="Sp", n=4, k_in=2, l_out=0, epochs=200, lr=0.08, device=device,
            )
        )
        torch.manual_seed(30)
        plain = PlainMLP(in_dim=16, hidden=32, out_dim=1, out_shape=(1,))
        all_results.append(
            train_and_eval(
                task="Sp(4) bilinear", model_name="Plain MLP",
                model=plain, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te,
                group="Sp", n=4, k_in=2, l_out=0, epochs=200, lr=0.02, device=device,
            )
        )

    # ------------------------------------------------------------------
    # Task 4: S_4 permutation-equivariant map: y_i = 2*A_ii + sum_j A_ij - 0.5*sum_j A_ji
    # ------------------------------------------------------------------
    def make_s4_data(num: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator().manual_seed(seed)
        a = torch.randn(num, 1, 4, 4, generator=gen)
        diag = a[:, 0].diagonal(dim1=-2, dim2=-1)
        row_sum = a[:, 0].sum(dim=-1)
        col_sum = a[:, 0].sum(dim=-2)
        y = (2.0 * diag + row_sum - 0.5 * col_sum).unsqueeze(1)
        return a, y

    x_te, y_te = make_s4_data(n_test, seed=404)
    for n_tr in [8, 64]:
        x_tr, y_tr = make_s4_data(n_tr, seed=4)
        torch.manual_seed(40)
        sn_mod = SymmetricLinear(n=4, k=2, l=1, in_channels=1, out_channels=1, bias=True)
        all_results.append(
            train_and_eval(
                task="S_4 node equivar", model_name="Partition S_4",
                model=sn_mod, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te,
                group="Sn", n=4, k_in=2, l_out=1, epochs=200, lr=0.08, device=device,
            )
        )
        torch.manual_seed(40)
        plain = PlainMLP(in_dim=16, hidden=32, out_dim=4, out_shape=(1, 4))
        all_results.append(
            train_and_eval(
                task="S_4 node equivar", model_name="Plain MLP",
                model=plain, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te,
                group="Sn", n=4, k_in=2, l_out=1, epochs=200, lr=0.02, device=device,
            )
        )

    print_results(all_results)
    print("-" * 102)
    print("* Brauer O(3) has 0 diagrams for (k=2, l=1) because k+l is odd — proving mathematically")
    print("  why SO(3)'s (l+k)\\n Levi-Civita diagrams are strictly required for chirality/cross products.")


if __name__ == "__main__":
    run_all()
