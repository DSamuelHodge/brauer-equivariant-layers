"""Stage 3 multi-molecule, multi-seed validation & robustness suite.

Provides reusable CUDA Graph force-training utilities (with automatic shape/dtype
recapture, exact partial-batch handling via eager fallback, and checkpoint/restart
support) plus five focused validation suites:

  1. ``aspirin``      - Same-split, same-seed, same-schedule Aspirin (N=21) validation
                        for BrauerAlg vs e3nn-Gate (lmax=2, 2L).
  2. ``scaling``      - Multi-molecule validation on ethanol (N=9), uracil (N=12),
                        salicylic (N=16), aspirin (N=21), and synthetic sparse scaling
                        at N=36, 48, 64 (reporting VRAM separately from graph pools).
  3. ``neighbor``     - Multi-cutoff densities, empty/partially-isolated neighborhoods,
                        exact float64 parity vs all-pairs, and C1/C2 force+Hessian
                        continuity sweeps across r = rcut +/- delta.
  4. ``cudagraph``    - Batch sizes B in {16,32,64,128}, final partial-batch epoch
                        parity vs eager, dynamic shape recapture, and checkpoint/restart.
  5. ``ablation``     - Controlled 2x2 factorial ablation of cutoff_type in
                        {cosine, polynomial} x edge_asinh in {True, False} across
                        multiple molecules (3 seeds each).

Every suite writes incremental JSON to ``--json-out`` so nothing is lost on long runs.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(_ROOT / "examples"))

from bench_molecular_o3 import (
    HAS_E3NN,
    BrauerAlgMD17EnergyForce,
    load_md17,
    sample_group_element,
)
from brauer_equivariant import get_device

if HAS_E3NN:
    from bench_molecular_o3 import E3NNGatedMD17EnergyForce


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


class CUDAGraphForceTrainer:
    """Static-shape CUDA Graph trainer for conservative force potentials (create_graph=True).

    Handles:
      - Automatic graph capture & recapture when ``(device, dtype, R.shape)`` changes.
      - Exact final partial batches via eager fallback (zero dropped samples, zero padding bias).
      - Exact checkpoint/restart via ``state_dict()`` / ``load_state_dict()`` on model+optimizer.
      - Graceful CPU fallback (runs identical eager ``backward_step``).
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        force_weight: float = 10.0,
        grad_clip: float = 10.0,
        use_cuda_graph: bool = True,
        warmup_iters: int = 3,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.force_weight = float(force_weight)
        self.grad_clip = float(grad_clip)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.warmup_iters = int(warmup_iters)

        self._sig: tuple | None = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._stream: torch.cuda.Stream | None = None
        self._s_R: torch.Tensor | None = None
        self._s_Et: torch.Tensor | None = None
        self._s_Ft: torch.Tensor | None = None
        self._s_loss: torch.Tensor | None = None
        self._primary_bs: int | None = None
        self.n_captures: int = 0
        self.n_replays: int = 0
        self.n_eager_steps: int = 0

    def _get_capture_stream(self, device: torch.device) -> torch.cuda.Stream:
        """Return a persistent non-default stream so AccumulateGrad stays stream-consistent.

        Warmup, capture, recapture, and eager partial-batch fallback must all execute
        ``backward()`` on the same stream; otherwise PyTorch caches ``AccumulateGrad``
        on one stream and emits a cross-stream mismatch warning on subsequent steps.
        """
        if self._stream is None or self._stream.device != device:
            self._stream = torch.cuda.Stream(device=device)
        return self._stream

    def reset_graph(self) -> None:
        self._graph = None
        self._sig = None
        self._s_R = None
        self._s_Et = None
        self._s_Ft = None
        self._s_loss = None
        self.n_captures = 0

    def _backward_step(self, R: torch.Tensor, Et: torch.Tensor, Ft: torch.Tensor) -> torch.Tensor:
        self.optimizer.zero_grad(set_to_none=False)
        Rr = R.detach().requires_grad_(True)
        E = self.model.energy(Rr)
        g = torch.autograd.grad(
            E.sum(), Rr, create_graph=True, retain_graph=True, allow_unused=True
        )[0]
        F = torch.zeros_like(Rr) if g is None else -g
        loss = (E - Et).pow(2).mean() + self.force_weight * (F - Ft).pow(2).mean()
        loss.backward()
        return loss

    def _capture(self, R: torch.Tensor, Et: torch.Tensor, Ft: torch.Tensor) -> None:
        assert R.device.type == "cuda"
        self._s_R = R.detach().clone()
        self._s_Et = Et.detach().clone()
        self._s_Ft = Ft.detach().clone()
        # Warm up AND capture on the exact same persistent side stream so every
        # parameter's AccumulateGrad node matches across warmup, capture, recapture,
        # and eager partial-batch fallback.
        stream = self._get_capture_stream(R.device)
        cur = torch.cuda.current_stream(R.device)
        stream.wait_stream(cur)
        with torch.cuda.stream(stream):
            for _ in range(self.warmup_iters):
                self._backward_step(self._s_R, self._s_Et, self._s_Ft)
        cur.wait_stream(stream)
        torch.cuda.synchronize(R.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self._s_loss = self._backward_step(self._s_R, self._s_Et, self._s_Ft)
        cur.wait_stream(stream)
        torch.cuda.synchronize(R.device)
        self._graph = graph
        self._sig = (R.device, R.dtype, tuple(R.shape))
        self.n_captures += 1

    def step(
        self,
        R: torch.Tensor,
        Et: torch.Tensor,
        Ft: torch.Tensor,
        *,
        is_partial: bool = False,
    ) -> tuple[float, float]:
        """Run one forward + force-grad + backward + clip + optimizer step.

        If ``is_partial=True`` and a graph is already captured for the primary batch size,
        falls back to eager on the same persistent capture stream (zero dropped samples,
        zero padding bias, and zero AccumulateGrad stream mismatch).
        Returns ``(loss_value, pre_clip_grad_norm)``.
        """
        can_cg = self.use_cuda_graph and R.device.type == "cuda" and not is_partial
        if can_cg:
            sig = (R.device, R.dtype, tuple(R.shape))
            if self._graph is None or self._sig != sig:
                self._capture(R, Et, Ft)
                self._primary_bs = R.shape[0]
            assert self._s_R is not None and self._s_Et is not None and self._s_Ft is not None
            assert self._graph is not None and self._s_loss is not None
            self._s_R.copy_(R)
            self._s_Et.copy_(Et)
            self._s_Ft.copy_(Ft)
            self._graph.replay()
            loss_val = float(self._s_loss.detach().item())
            self.n_replays += 1
        elif self.use_cuda_graph and R.device.type == "cuda":
            # Execute eager partial-batch backward on the persistent capture stream so
            # AccumulateGrad stays bound to a single stream across full and partial batches.
            stream = self._get_capture_stream(R.device)
            cur = torch.cuda.current_stream(R.device)
            stream.wait_stream(cur)
            with torch.cuda.stream(stream):
                loss = self._backward_step(R, Et, Ft)
                loss_val = float(loss.detach().item())
            cur.wait_stream(stream)
            self.n_eager_steps += 1
        else:
            loss = self._backward_step(R, Et, Ft)
            loss_val = float(loss.detach().item())
            self.n_eager_steps += 1

        gn = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip).item())
        self.optimizer.step()
        return loss_val, gn


def _eval_potential(
    model: nn.Module,
    R_te: torch.Tensor,
    E_te: torch.Tensor,
    F_te: torch.Tensor,
    e_std: float,
    g_rot: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    E_id, F_id = model(R_te, create_graph=False)
    e_mae = (E_id.detach() - E_te).abs().mean().item() * e_std
    f_mae = (F_id.detach() - F_te).abs().mean().item() * e_std
    R_rot = torch.einsum("ij,bnj->bni", g_rot, R_te)
    F_true_rot = torch.einsum("ij,bnj->bni", g_rot, F_te)
    F_exp_rot = torch.einsum("ij,bnj->bni", g_rot, F_id.detach())
    _, F_pred_rot = model(R_rot, create_graph=False)
    g_mae = (F_pred_rot.detach() - F_true_rot).abs().mean().item() * e_std
    eq_rmse = (F_pred_rot.detach() - F_exp_rot).pow(2).mean().sqrt().item() * e_std
    return {"e_mae": e_mae, "f_mae": f_mae, "good_f_mae": g_mae, "equiv_rmse": eq_rmse}


def _train_eval_model(
    name: str,
    ctor: Callable[[], nn.Module],
    data: tuple,
    *,
    device: torch.device,
    lr: float,
    epochs: int,
    batch_size: int,
    seeds: tuple[int, ...],
    use_cuda_graph: bool = True,
    force_weight: float = 10.0,
    grad_clip: float = 10.0,
    measure_single_step_vram: bool = True,
) -> dict:
    R_tr, E_tr, F_tr, R_te, E_te, F_te, _, e_std = data
    n_train = R_tr.shape[0]
    g_rot = sample_group_element("SO", 3, generator=torch.Generator().manual_seed(77), dtype=torch.float32).to(device)

    e_list, f_list, g_list, eq_list, t_list, gn_list = [], [], [], [], [], []
    step_alloc_mb = 0.0
    n_params = 0

    for idx_s, sd in enumerate(seeds):
        _cleanup_cuda(device)
        torch.manual_seed(sd)
        model = ctor().to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Measure clean single-step eager peak VRAM BEFORE capturing any CUDA Graph pool
        if idx_s == 0 and measure_single_step_vram and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            opt_tmp = torch.optim.Adam(model.parameters(), lr=lr)
            Rr = R_tr[:batch_size].detach().requires_grad_(True)
            E0 = model.energy(Rr)
            F0 = -torch.autograd.grad(E0.sum(), Rr, create_graph=True, retain_graph=True)[0]
            ((E0 - E_tr[:batch_size]).pow(2).mean() + force_weight * (F0 - F_tr[:batch_size]).pow(2).mean()).backward()
            _sync(device)
            step_alloc_mb = torch.cuda.max_memory_allocated(device) / 1e6
            del opt_tmp, Rr, E0, F0
            model.zero_grad(set_to_none=True)
            _cleanup_cuda(device)
            # Re-seed so training starts from identical state
            torch.manual_seed(sd)
            model = ctor().to(device)

        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        trainer = CUDAGraphForceTrainer(
            model, opt, force_weight=force_weight, grad_clip=grad_clip, use_cuda_graph=use_cuda_graph
        )

        # Warmup capture outside training clock if using CUDA Graph.
        # CRITICAL: never call zero_grad(set_to_none=True) after capture — that frees
        # the .grad buffers whose pointers are baked into the CUDA Graph replay kernels!
        if use_cuda_graph and device.type == "cuda":
            trainer._capture(R_tr[:batch_size], E_tr[:batch_size], F_tr[:batch_size])
            opt.zero_grad(set_to_none=False)

        t0 = time.perf_counter()
        model.train()
        tail_gns = []
        for ep in range(epochs):
            perm = torch.randperm(n_train, device=device)
            for i in range(0, n_train, batch_size):
                bi = perm[i : i + batch_size]
                is_partial = bi.shape[0] != batch_size
                _, gn = trainer.step(R_tr[bi], E_tr[bi], F_tr[bi], is_partial=is_partial)
                if ep >= max(0, epochs - 10):
                    tail_gns.append(gn)
            sched.step()
        _sync(device)
        t_list.append(time.perf_counter() - t0)
        gn_list.append(statistics.mean(tail_gns) if tail_gns else 0.0)

        ev = _eval_potential(model, R_te, E_te, F_te, e_std, g_rot)
        e_list.append(ev["e_mae"])
        f_list.append(ev["f_mae"])
        g_list.append(ev["good_f_mae"])
        eq_list.append(ev["equiv_rmse"])

        trainer.reset_graph()
        del trainer, opt, sched, model
        _cleanup_cuda(device)

    def _ms(xs: list[float]) -> tuple[float, float]:
        return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)

    em, es = _ms(e_list)
    fm, fs = _ms(f_list)
    gm, gs = _ms(g_list)
    eqm = statistics.mean(eq_list)
    tm = statistics.mean(t_list)
    gnm = statistics.mean(gn_list)
    fmt_e = f"{em:.3f}±{es:.3f}" if len(seeds) > 1 else f"{em:.3f}"
    fmt_f = f"{fm:.3f}±{fs:.3f}" if len(seeds) > 1 else f"{fm:.3f}"
    fmt_g = f"{gm:.3f}±{gs:.3f}" if len(seeds) > 1 else f"{gm:.3f}"
    print(
        f"  {name:30s} | P={n_params:5d} | {tm:5.1f}s | stepMB={step_alloc_mb:5.1f} | "
        f"E={fmt_e:>11s} | F={fmt_f:>11s} | gOOD={fmt_g:>11s} | Eq={eqm:.2e} | gn={gnm:4.1f}",
        flush=True,
    )
    return {
        "model": name,
        "params": n_params,
        "seeds": list(seeds),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "time_s_mean": tm,
        "single_step_alloc_mb": step_alloc_mb,
        "e_mae_mean": em,
        "e_mae_std": es,
        "f_mae_mean": fm,
        "f_mae_std": fs,
        "good_f_mae_mean": gm,
        "good_f_mae_std": gs,
        "equiv_rmse_mean": eqm,
        "tail_grad_norm_mean": gnm,
        "per_seed": {"e_mae": e_list, "f_mae": f_list, "good_f_mae": g_list, "time_s": t_list},
    }


def _load_on_device(mol: str, n_train: int, n_test: int, device: torch.device, split_seed: int = 2026) -> tuple:
    R_tr, E_tr, F_tr, R_te, E_te, F_te, z, e_std = load_md17(
        mol, n_train=n_train, n_test=n_test, split_seed=split_seed
    )
    return (
        R_tr.to(device), E_tr.to(device), F_tr.to(device),
        R_te.to(device), E_te.to(device), F_te.to(device),
        z.to(device), e_std,
    )


def suite_aspirin(args, device: torch.device) -> dict:
    seeds = tuple(int(s) for s in args.seeds.split(","))
    data = _load_on_device("aspirin", args.n_train, args.n_test, device)
    z = data[6]
    print(f"\n[Suite 1: Aspirin Multi-Seed] N=21, {args.n_train}/{args.n_test}, ep={args.epochs}, bs={args.batch_size}, seeds={seeds}, {device}")
    rows = []
    rows.append(_train_eval_model(
        "1h-undir (poly C2, asinh)",
        lambda: BrauerAlgMD17EnergyForce(z, n_hops=1, readout="undirected_edge", cutoff_type="polynomial", edge_asinh=True),
        data, device=device, lr=0.01, epochs=args.epochs, batch_size=args.batch_size, seeds=seeds,
    ))
    rows.append(_train_eval_model(
        "1h-undir (cos, asinh)",
        lambda: BrauerAlgMD17EnergyForce(z, n_hops=1, readout="undirected_edge", cutoff_type="cosine", edge_asinh=True),
        data, device=device, lr=0.01, epochs=args.epochs, batch_size=args.batch_size, seeds=seeds,
    ))
    if HAS_E3NN:
        rows.append(_train_eval_model(
            "e3nn-Gate (lmax=2, 2L)",
            lambda: E3NNGatedMD17EnergyForce(z, hidden_s=12, hidden_g=4),
            data, device=device, lr=0.008, epochs=args.epochs, batch_size=args.batch_size, seeds=seeds,
        ))
    return {"molecule": "aspirin", "rows": rows}


def suite_scaling(args, device: torch.device) -> dict:
    seeds = tuple(int(s) for s in args.seeds.split(","))
    mols = [m.strip() for m in args.molecules.split(",")]
    out_mols: dict[str, list[dict]] = {}
    for mol in mols:
        data = _load_on_device(mol, args.n_train, args.n_test, device)
        z = data[6]
        print(f"\n[Suite 2: MD17 {mol} (N={len(z)})] {args.n_train}/{args.n_test}, ep={args.epochs}, bs={args.batch_size}, seeds={seeds}, {device}")
        rows = [
            _train_eval_model(
                "1h-undir (poly C2, asinh)",
                lambda z=z: BrauerAlgMD17EnergyForce(z, n_hops=1, readout="undirected_edge", cutoff_type="polynomial", edge_asinh=True),
                data, device=device, lr=0.01, epochs=args.epochs, batch_size=args.batch_size, seeds=seeds,
            )
        ]
        if HAS_E3NN and not args.skip_e3nn:
            rows.append(_train_eval_model(
                "e3nn-Gate (lmax=2, 2L)",
                lambda z=z: E3NNGatedMD17EnergyForce(z, hidden_s=12, hidden_g=4),
                data, device=device, lr=0.008, epochs=args.epochs, batch_size=args.batch_size, seeds=seeds,
            ))
        out_mols[mol] = rows

    # Synthetic larger sparse molecular scaling (N=36, 48, 64)
    synth_rows = []
    print(f"\n[Suite 2b: Large Sparse Systems Scaling] float32, {device}")
    for N, B, sc, rcut in ((36, 16, 2.5, 4.0), (48, 8, 3.0, 4.0), (64, 4, 3.6, 4.0)):
        torch.manual_seed(0)
        z = torch.tensor([6] * (N // 2) + [1] * (N - N // 2), dtype=torch.long, device=device)
        R = torch.randn(B, N, 3, device=device) * sc
        R = R - R.mean(dim=1, keepdim=True)
        Et = torch.randn(B, device=device)
        Ft = torch.randn_like(R)
        for lbl, nl in (("1h-undir (all-pairs)", False), ("1h-undir (nl, poly)", True)):
            _cleanup_cuda(device)
            m = BrauerAlgMD17EnergyForce(
                z, n_hops=1, readout="undirected_edge", cutoff_type="polynomial", rcut=rcut, neighbor_list=nl
            ).to(device)
            st = m.neighbor_stats(R)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            opt = torch.optim.Adam(m.parameters(), lr=1e-2)
            tr = CUDAGraphForceTrainer(m, opt, use_cuda_graph=(not nl and device.type == "cuda"))
            for _ in range(3):
                tr.step(R, Et, Ft, is_partial=nl)
            _sync(device)
            t0 = time.perf_counter()
            for _ in range(10):
                tr.step(R, Et, Ft, is_partial=nl)
            _sync(device)
            ms = (time.perf_counter() - t0) / 10 * 1000.0
            alloc_mb = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
            print(f"  N={N:2d} B={B:2d} dens={st['density']:5.1%} (nbr={st['avg_neighbors']:4.1f}) | {lbl:20s} | {ms:6.2f} ms | alloc={alloc_mb:6.1f} MB", flush=True)
            synth_rows.append({"N": N, "B": B, "rcut": rcut, "density": st["density"], "avg_neighbors": st["avg_neighbors"], "variant": lbl, "step_ms": ms, "peak_alloc_mb": alloc_mb})
            tr.reset_graph()
            del tr, opt, m
            _cleanup_cuda(device)
    return {"md17": out_mols, "synthetic_large": synth_rows}


def suite_neighbor(args, device: torch.device) -> dict:
    print(f"\n[Suite 3: Neighbor-List Validation] {device}")
    # 3a. Multi-cutoff real molecule densities + float64 parity check on Aspirin
    dens_table: dict[str, dict] = {}
    for mol in ("ethanol", "uracil", "salicylic", "aspirin"):
        R_tr, _, _, R_te, _, _, z, _ = load_md17(mol, n_train=32, n_test=32)
        dens_table[mol] = {}
        line = []
        for rc in (2.5, 3.0, 3.5, 4.0, 5.0, 6.0):
            m = BrauerAlgMD17EnergyForce(z, rcut=rc, neighbor_list=True)
            st = m.neighbor_stats(R_te)
            dens_table[mol][f"{rc:.1f}"] = st
            line.append(f"{rc:.1f}:{st['density']*100:4.1f}%")
        print(f"  {mol:10s} (N={len(z):2d}) densities -> " + " | ".join(line))

    # 3b. Empty & partially isolated neighborhoods (atom 2 far away while 0-1 bonded)
    z3 = torch.tensor([6, 8, 1], dtype=torch.long)
    m_nl = BrauerAlgMD17EnergyForce(z3, rcut=2.0, cutoff_type="polynomial", readout="undirected_edge", neighbor_list=True).double().eval()
    m_all = BrauerAlgMD17EnergyForce(z3, rcut=2.0, cutoff_type="polynomial", readout="undirected_edge", neighbor_list=False).double().eval()
    m_all.load_state_dict(m_nl.state_dict())

    R_empty = torch.tensor([[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]]], dtype=torch.float64)
    E_emp, F_emp = m_nl(R_empty, create_graph=False)
    E_emp_a, F_emp_a = m_all(R_empty, create_graph=False)
    emp_err = max((E_emp - E_emp_a).abs().max().item(), (F_emp - F_emp_a).abs().max().item())

    R_iso = torch.tensor([[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [12.0, 5.0, 0.0]]], dtype=torch.float64)
    E_iso, F_iso = m_nl(R_iso, create_graph=False)
    E_iso_a, F_iso_a = m_all(R_iso, create_graph=False)
    iso_err = max((E_iso - E_iso_a).abs().max().item(), (F_iso - F_iso_a).abs().max().item())
    iso_atom_f = F_iso[0, 2].abs().max().item()
    print(f"  Empty graph max err vs all-pairs={emp_err:.2e} | Partial-iso max err={iso_err:.2e} | isolated atom |F|={iso_atom_f:.2e}")

    # 3c. Force & Hessian continuity sweep across deltas
    cont_rows = []
    z2 = torch.tensor([6, 8], dtype=torch.long)
    for ct in ("cosine", "polynomial"):
        torch.manual_seed(53)
        md = BrauerAlgMD17EnergyForce(z2, c_s=8, c_v=4, c_m=3, rcut=2.0, cutoff_type=ct, readout="undirected_edge", hidden=16, neighbor_list=True).double().eval()
        for delta in (1e-3, 1e-4, 1e-5, 1e-6):
            vals = []
            for r in (2.0 - delta, 2.0 + delta):
                R = torch.tensor([[[0.0, 0.0, 0.0], [r, 0.0, 0.0]]], dtype=torch.float64, requires_grad=True)
                E, F = md(R, create_graph=True)
                dF = torch.autograd.grad(F[0, 1, 0], R)[0][0, 1, 0].item() if F.requires_grad else 0.0
                vals.append((E.item(), F[0, 1, 0].item(), dF))
            dE, dF_v, ddF = abs(vals[0][0] - vals[1][0]), abs(vals[0][1] - vals[1][1]), abs(vals[0][2] - vals[1][2])
            print(f"  continuity {ct:10s} delta={delta:.0e} -> dE={dE:.2e} | dF={dF_v:.2e} | ddF={ddF:.2e}")
            cont_rows.append({"cutoff_type": ct, "delta": delta, "dE": dE, "dF": dF_v, "ddF": ddF})
    return {"densities": dens_table, "empty_err": emp_err, "partial_iso_err": iso_err, "iso_atom_f": iso_atom_f, "continuity": cont_rows}


def suite_cudagraph(args, device: torch.device) -> dict:
    print(f"\n[Suite 4: CUDA Graph Robustness] device={device}")
    ze = torch.tensor([6, 6, 8, 1, 1, 1, 1, 1, 1], dtype=torch.long, device=device)
    za = torch.tensor([6] * 9 + [8] * 4 + [1] * 8, dtype=torch.long, device=device)

    # 4a. Multiple batch sizes B in {16, 32, 64, 128}
    bs_rows = []
    for B in (16, 32, 64, 128):
        torch.manual_seed(0)
        m_e = BrauerAlgMD17EnergyForce(ze, n_hops=1, readout="undirected_edge", cutoff_type="polynomial").to(device)
        m_g = BrauerAlgMD17EnergyForce(ze, n_hops=1, readout="undirected_edge", cutoff_type="polynomial").to(device)
        m_g.load_state_dict(m_e.state_dict())
        opt_e = torch.optim.Adam(m_e.parameters(), lr=1e-3)
        opt_g = torch.optim.Adam(m_g.parameters(), lr=1e-3)
        tr_e = CUDAGraphForceTrainer(m_e, opt_e, use_cuda_graph=False)
        tr_g = CUDAGraphForceTrainer(m_g, opt_g, use_cuda_graph=True)

        R = torch.randn(B, 9, 3, device=device) * 0.8
        Et = torch.randn(B, device=device)
        Ft = torch.randn_like(R)
        le, _ = tr_e.step(R, Et, Ft)
        lg, _ = tr_g.step(R, Et, Ft)
        p_err = max((pe - pg).abs().max().item() for pe, pg in zip(m_e.parameters(), m_g.parameters()))
        print(f"  B={B:3d} | loss_err={abs(le-lg):.2e} | param_err={p_err:.2e} | captures={tr_g.n_captures}")
        bs_rows.append({"batch_size": B, "loss_err": abs(le - lg), "param_err": p_err, "captures": tr_g.n_captures})
        tr_g.reset_graph()

    # 4b. Final partial batch parity (N_train=1000, bs=64 -> 15 full + 1 partial of 40)
    torch.manual_seed(3)
    R_all = torch.randn(1000, 9, 3, device=device) * 0.8
    Et_all = torch.randn(1000, device=device)
    Ft_all = torch.randn_like(R_all)
    m_e = BrauerAlgMD17EnergyForce(ze, n_hops=1, readout="undirected_edge", cutoff_type="polynomial").to(device)
    m_g = BrauerAlgMD17EnergyForce(ze, n_hops=1, readout="undirected_edge", cutoff_type="polynomial").to(device)
    m_g.load_state_dict(m_e.state_dict())
    tr_e = CUDAGraphForceTrainer(m_e, torch.optim.Adam(m_e.parameters(), lr=1e-3), use_cuda_graph=False)
    tr_g = CUDAGraphForceTrainer(m_g, torch.optim.Adam(m_g.parameters(), lr=1e-3), use_cuda_graph=True)
    for i in range(0, 1000, 64):
        sl = slice(i, min(1000, i + 64))
        is_p = (sl.stop - sl.start) != 64
        tr_e.step(R_all[sl], Et_all[sl], Ft_all[sl], is_partial=is_p)
        tr_g.step(R_all[sl], Et_all[sl], Ft_all[sl], is_partial=is_p)
    partial_p_err = max((pe - pg).abs().max().item() for pe, pg in zip(m_e.parameters(), m_g.parameters()))
    print(f"  Partial batch epoch (1000, bs=64 -> 15 full + 1x40) | param_err={partial_p_err:.2e} | captures={tr_g.n_captures} | replays={tr_g.n_replays} | eager={tr_g.n_eager_steps}")

    # 4c. Dynamic shape recapture: B=32 -> B=64 -> B=16
    m_r = BrauerAlgMD17EnergyForce(ze, n_hops=1, readout="undirected_edge", cutoff_type="polynomial").to(device)
    tr_r = CUDAGraphForceTrainer(m_r, torch.optim.Adam(m_r.parameters(), lr=1e-3), use_cuda_graph=True)
    for B in (32, 32, 64, 64, 16, 16):
        R = torch.randn(B, 9, 3, device=device) * 0.8
        tr_r.step(R, torch.randn(B, device=device), torch.randn_like(R))
    recap_ok = (tr_r.n_captures == 3 and tr_r.n_replays == 6) if device.type == "cuda" else True
    print(f"  Recapture (32,32,64,64,16,16) | captures={tr_r.n_captures} | replays={tr_r.n_replays} | ok={recap_ok}")

    # 4d. Checkpoint & restart parity across 10+10 steps (including Aspirin N=21)
    torch.manual_seed(9)
    m_full = BrauerAlgMD17EnergyForce(za, n_hops=1, readout="undirected_edge", cutoff_type="polynomial").to(device)
    opt_full = torch.optim.Adam(m_full.parameters(), lr=1e-3)
    tr_full = CUDAGraphForceTrainer(m_full, opt_full, use_cuda_graph=True)
    batches = [(torch.randn(16, 21, 3, device=device) * 1.1, torch.randn(16, device=device), torch.randn(16, 21, 3, device=device)) for _ in range(12)]
    for t in range(6):
        tr_full.step(*batches[t])
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as fp:
        ckpt_path = fp.name
    torch.save({"model": m_full.state_dict(), "opt": opt_full.state_dict()}, ckpt_path)
    for t in range(6, 12):
        tr_full.step(*batches[t])

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    Path(ckpt_path).unlink(missing_ok=True)
    m_res = BrauerAlgMD17EnergyForce(za, n_hops=1, readout="undirected_edge", cutoff_type="polynomial").to(device)
    m_res.load_state_dict(ckpt["model"])
    opt_res = torch.optim.Adam(m_res.parameters(), lr=1e-3)
    opt_res.load_state_dict(ckpt["opt"])
    tr_res = CUDAGraphForceTrainer(m_res, opt_res, use_cuda_graph=True)
    for t in range(6, 12):
        tr_res.step(*batches[t])
    ckpt_err = max((pf - pr).abs().max().item() for pf, pr in zip(m_full.parameters(), m_res.parameters()))
    print(f"  Checkpoint/restart (Aspirin N=21, B=16, 6+6 steps) | max_param_err={ckpt_err:.2e}")
    return {"batch_sizes": bs_rows, "partial_epoch_param_err": partial_p_err, "recapture_ok": recap_ok, "ckpt_restart_param_err": ckpt_err}


def suite_ablation(args, device: torch.device) -> dict:
    seeds = tuple(int(s) for s in args.seeds.split(","))
    mols = [m.strip() for m in args.molecules.split(",")]
    out = {}
    for mol in mols:
        data = _load_on_device(mol, args.n_train, args.n_test, device)
        z = data[6]
        print(f"\n[Suite 5: 2x2 Ablation (C2 x asinh) on {mol}] {args.n_train}/{args.n_test}, ep={args.epochs}, bs={args.batch_size}, seeds={seeds}")
        rows = []
        for ct in ("cosine", "polynomial"):
            for ea in (True, False):
                lbl = f"1h-undir ({ct[:4]}, asinh={int(ea)})"
                rows.append(_train_eval_model(
                    lbl,
                    lambda z=z, ct=ct, ea=ea: BrauerAlgMD17EnergyForce(
                        z, n_hops=1, readout="undirected_edge", cutoff_type=ct, edge_asinh=ea
                    ),
                    data, device=device, lr=0.01, epochs=args.epochs, batch_size=args.batch_size, seeds=seeds,
                ))
        out[mol] = rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=("aspirin", "scaling", "neighbor", "cudagraph", "ablation", "all"), default="all")
    ap.add_argument("--molecules", type=str, default="ethanol,uracil,salicylic")
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seeds", type=str, default="0,1,2")
    ap.add_argument("--skip-e3nn", action="store_true")
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args()

    device = get_device(prefer_cuda=True)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== Stage 3 Validation | Device={device} ({gpu}) | PyTorch={torch.__version__} | HAS_E3NN={HAS_E3NN} ===")

    suites = ("neighbor", "cudagraph", "aspirin", "scaling", "ablation") if args.suite == "all" else (args.suite,)
    results: dict = {"device": str(device), "gpu": gpu, "pytorch": torch.__version__, "suites": {}}
    fn_map = {
        "aspirin": suite_aspirin,
        "scaling": suite_scaling,
        "neighbor": suite_neighbor,
        "cudagraph": suite_cudagraph,
        "ablation": suite_ablation,
    }
    for s in suites:
        results["suites"][s] = fn_map[s](args, device)
        if args.json_out:
            p = Path(args.json_out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
