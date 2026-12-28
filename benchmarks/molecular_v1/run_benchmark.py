"""Reproducible runner for Brauer Molecular Benchmark v1.

Reads the frozen specification in ``config.json`` and produces auditable,
machine-readable artifacts under ``--out-dir`` (default:
``benchmarks/molecular_v1/results``):

  - ``environment.json``          Hardware, CUDA/driver, Python/PyTorch/e3nn versions, git SHA.
  - ``invariants_and_parity.json`` Exact float64 parity & physical/group invariant audit
                                  (separating architectural guarantees from numerical checks).
  - ``splits/<molecule>.json``    Deterministic train/test indices, e_mean, e_std, and .npz SHA-256.
  - ``metrics/<molecule>.json``   Aggregate + per-seed metrics, timings, memory, and CG counters.
  - ``predictions/<mol>__<model>__seed<s>.npz`` Per-seed test-set E/F/gOOD predictions (kcal/mol).
  - ``summary.json``              Consolidated snapshot with SHA-256 of frozen config.

Usage from a clean checkout:
  # Fast CPU invariant & gradient-parity verification only (no MD17 download):
  python benchmarks/molecular_v1/run_benchmark.py --invariants-only

  # Full frozen 4-molecule, 3-seed GPU benchmark + per-seed predictions:
  python benchmarks/molecular_v1/run_benchmark.py --save-predictions

  # Optional 2x2 ablation (cutoff_type x edge_asinh):
  python benchmarks/molecular_v1/run_benchmark.py --include-ablation --save-predictions
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

_BENCH_DIR = Path(__file__).resolve().parent
_ROOT = _BENCH_DIR.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(_ROOT / "examples"))

from bench_molecular_o3 import (
    HAS_E3NN,
    BrauerAlgMD17EnergyForce,
    load_md17,
)
from bench_stage3_validation import CUDAGraphForceTrainer
from brauer_equivariant import get_device, sample_group_element

if HAS_E3NN:
    from bench_molecular_o3 import E3NNGatedMD17EnergyForce


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_info() -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        try:
            out = subprocess.check_output(args, cwd=_ROOT, stderr=subprocess.DEVNULL, text=True)
            return out.strip()
        except Exception:
            return "unknown"

    sha = _run(["git", "rev-parse", "HEAD"])
    short_sha = _run(["git", "rev-parse", "--short", "HEAD"])
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    dirty_out = _run(["git", "status", "--porcelain"])
    return {
        "commit": sha,
        "short_commit": short_sha,
        "branch": branch,
        "dirty": bool(dirty_out) if dirty_out != "unknown" else None,
    }


def _collect_environment(device: torch.device) -> dict[str, Any]:
    env: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": _git_info(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "has_e3nn": HAS_E3NN,
        "e3nn_version": None,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "gpu": None,
    }
    if HAS_E3NN:
        try:
            import e3nn  # type: ignore[import-not-found]

            env["e3nn_version"] = getattr(e3nn, "__version__", "unknown")
        except Exception:
            env["e3nn_version"] = "unknown"
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        env["gpu"] = {
            "name": props.name,
            "total_vram_gb": round(props.total_memory / (1024**3), 3),
            "compute_capability": f"{props.major}.{props.minor}",
            "multi_processor_count": props.multi_processor_count,
        }
    return env


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cleanup(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _measure_single_step_memory(
    ctor: Callable[[], nn.Module],
    R_b: torch.Tensor,
    E_b: torch.Tensor,
    F_b: torch.Tensor,
    force_weight: float,
    device: torch.device,
) -> tuple[float, float]:
    """Return (saved_mb, peak_alloc_mb) for one clean eager forward+force-grad+backward step."""
    saved_bytes = 0
    seen: set[int] = set()

    def _pack(t: torch.Tensor) -> torch.Tensor:
        nonlocal saved_bytes
        key = t.untyped_storage().data_ptr()
        if key not in seen:
            seen.add(key)
            saved_bytes += t.untyped_storage().nbytes()
        return t

    def _unpack(t: torch.Tensor) -> torch.Tensor:
        return t

    _cleanup(device)
    model = ctor().to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    Rr = R_b.detach().requires_grad_(True)
    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        E0 = model.energy(Rr)
        g0 = torch.autograd.grad(E0.sum(), Rr, create_graph=True, retain_graph=True, allow_unused=True)[0]
        F0 = torch.zeros_like(Rr) if g0 is None else -g0
        loss = (E0 - E_b).pow(2).mean() + force_weight * (F0 - F_b).pow(2).mean()
    loss.backward()
    _sync(device)
    alloc_mb = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
    saved_mb = saved_bytes / 1e6
    del model, Rr, E0, g0, F0, loss
    _cleanup(device)
    return saved_mb, alloc_mb


def run_invariants_and_parity(cfg: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Run exact float64 parity and physical/group invariant checks."""
    tols = cfg["invariant_tolerances_float64"]
    z = torch.tensor([6, 6, 8, 1, 1, 1, 1, 1, 1], dtype=torch.long, device=device)
    perm = torch.tensor([1, 0, 2, 5, 3, 8, 4, 7, 6], dtype=torch.long, device=device)
    assert torch.equal(z[perm], z)

    gen = torch.Generator().manual_seed(101)
    g_so3 = sample_group_element("SO", 3, generator=gen, dtype=torch.float64).to(device)
    g_ref = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64, device=device))
    g_o3 = g_ref @ g_so3

    torch.manual_seed(23)
    R0 = (torch.randn(3, 9, 3, dtype=torch.float64, device=device) * 0.85)
    R0 = R0 - R0.mean(dim=1, keepdim=True)
    t_shift = torch.randn(3, 1, 3, dtype=torch.float64, device=device) * 10.0
    Et = torch.randn(3, dtype=torch.float64, device=device)
    Ft = torch.randn_like(R0)

    def _audit_model(model: nn.Module, *, expect_chiral: bool = False) -> dict[str, Any]:
        model.eval()
        E0, F0 = model(R0, create_graph=False)

        # SO(3)
        R_s = torch.einsum("ij,bnj->bni", g_so3, R0)
        E_s, F_s = model(R_s, create_graph=False)
        so3_e = (E_s - E0).abs().max().item()
        so3_f = (F_s - torch.einsum("ij,bnj->bni", g_so3, F0)).abs().max().item()

        # O(3) improper reflection (det = -1)
        R_o = torch.einsum("ij,bnj->bni", g_o3, R0)
        E_o, F_o = model(R_o, create_graph=False)
        o3_e = (E_o - E0).abs().max().item()
        o3_f = (F_o - torch.einsum("ij,bnj->bni", g_o3, F0)).abs().max().item()

        # Translation T(3)
        E_t, F_t = model(R0 + t_shift, create_graph=False)
        t3_e = (E_t - E0).abs().max().item()
        t3_f = (F_t - F0).abs().max().item()

        # Same-species permutation S_N
        E_p, F_p = model(R0[:, perm, :], create_graph=False)
        sn_e = (E_p - E0).abs().max().item()
        sn_f = (F_p - F0[:, perm, :]).abs().max().item()

        # Noether conservation
        sum_f = F0.sum(dim=1).abs().max().item()
        sum_tau = torch.linalg.cross(R0, F0, dim=-1).sum(dim=1).abs().max().item()

        # Central finite-difference check F == -dE/dR
        eps = float(tols["central_fd_eps"])
        fd_max = 0.0
        for i in (0, 2, 5):
            for a in range(3):
                Rp = R0.clone()
                Rm = R0.clone()
                Rp[:, i, a] += eps
                Rm[:, i, a] -= eps
                fd = -(model.energy(Rp) - model.energy(Rm)) / (2.0 * eps)
                fd_max = max(fd_max, (fd - F0[:, i, a]).abs().max().item())

        ok = (
            so3_e <= tols["so3_o3_energy_atol"]
            and so3_f <= tols["so3_o3_force_atol"]
            and t3_e <= tols["translation_energy_atol"]
            and t3_f <= tols["translation_force_atol"]
            and sn_e <= tols["permutation_energy_atol"]
            and sn_f <= tols["permutation_force_atol"]
            and sum_f <= tols["total_force_conservation_atol"]
            and sum_tau <= tols["total_torque_conservation_atol"]
            and fd_max <= tols["central_fd_force_atol"]
            and (
                (o3_e > float(tols["chiral_reflection_min_energy_diff"]))
                if expect_chiral
                else (o3_e <= tols["so3_o3_energy_atol"] and o3_f <= tols["so3_o3_force_atol"])
            )
        )
        return {
            "so3_e": so3_e,
            "so3_f": so3_f,
            "o3_e": o3_e,
            "o3_f": o3_f,
            "expect_chiral": expect_chiral,
            "t3_e": t3_e,
            "t3_f": t3_f,
            "sn_e": sn_e,
            "sn_f": sn_f,
            "sum_f": sum_f,
            "sum_tau": sum_tau,
            "central_fd_f": fd_max,
            "passed": ok,
        }

    def _audit_parity(kwargs: dict[str, Any]) -> dict[str, Any]:
        torch.manual_seed(17)
        kw_ref = dict(kwargs, impl="reference", neighbor_list=False)
        kw_fast = dict(kwargs, impl="fast")
        m_ref = BrauerAlgMD17EnergyForce(z, **kw_ref).double().to(device)
        with torch.no_grad():
            for alg in m_ref.alg_layers:
                alg.linear.bias_weight.normal_(0.0, 0.2)
        m_fast = BrauerAlgMD17EnergyForce(z, **kw_fast).double().to(device)
        m_fast.load_state_dict(m_ref.state_dict())

        Ra = R0.clone().requires_grad_(True)
        Er, Fr = m_ref(Ra, create_graph=True)
        ((Er - Et).pow(2).mean() + 10.0 * (Fr - Ft).pow(2).mean()).backward()

        Rb = R0.clone().requires_grad_(True)
        Ef, Ff = m_fast(Rb, create_graph=True)
        ((Ef - Et).pow(2).mean() + 10.0 * (Ff - Ft).pow(2).mean()).backward()

        e_err = (Ef - Er).abs().max().item()
        f_err = (Ff - Fr).abs().max().item()
        pg_err = 0.0
        for pf, pr in zip(m_fast.parameters(), m_ref.parameters()):
            if pr.grad is not None and pf.grad is not None:
                pg_err = max(pg_err, (pf.grad - pr.grad).abs().max().item())
        ok = (
            e_err <= tols["ref_parity_energy_atol"]
            and f_err <= tols["ref_parity_force_atol"]
            and pg_err <= tols["ref_parity_param_grad_atol"]
        )
        return {"energy_err": e_err, "force_err": f_err, "param_grad_err": pg_err, "passed": ok}

    variants = [
        ("1h-edge (cos, asinh)", {"readout": "edge", "cutoff_type": "cosine", "edge_asinh": True, "chiral": False, "neighbor_list": False}),
        ("1h-undir (poly C2, asinh) [default]", {"readout": "undirected_edge", "cutoff_type": "polynomial", "edge_asinh": True, "chiral": False, "neighbor_list": False}),
        ("1h-undir (nl, poly C2, asinh)", {"readout": "undirected_edge", "cutoff_type": "polynomial", "edge_asinh": True, "chiral": False, "neighbor_list": True}),
        ("1h-undir (nl, poly C2, chiral)", {"readout": "undirected_edge", "cutoff_type": "polynomial", "edge_asinh": True, "chiral": True, "neighbor_list": True}),
    ]

    report: dict[str, Any] = {
        "dtype": "float64",
        "device": str(device),
        "tolerances": tols,
        "architectural_guarantees": [
            "SO(3) rotational equivariance (O(3) when chiral=False) from Brauer tensor contractions",
            "T(3) translation invariance from relative displacement vectors r_ij = R_j - R_i",
            "Same-species S_N permutation equivariance from symmetric aggregation over atoms/pairs",
            "Conservative force field F = -dE/dR yielding sum(F_i) = 0 and sum(r_i x F_i) = 0",
        ],
        "note_on_distinction": (
            "Architectural guarantees hold in exact arithmetic under the stated construction assumptions. "
            "The entries below record numerically verified properties in IEEE-754 float64 against explicit tolerances."
        ),
        "variants": {},
        "all_passed": True,
    }

    for label, kw in variants:
        base_kw = dict(c_s=8, c_v=4, c_m=3, n_hops=1, hidden=16, rcut=5.0, **kw)
        torch.manual_seed(23)
        m_inv = BrauerAlgMD17EnergyForce(z, impl="fast", **base_kw).double().to(device)
        inv = _audit_model(m_inv, expect_chiral=bool(kw["chiral"]))
        par = _audit_parity(base_kw)
        report["variants"][label] = {"invariants": inv, "parity_vs_reference": par}
        report["all_passed"] = bool(report["all_passed"] and inv["passed"] and par["passed"])
        print(
            f"  [audit] {label:38s} | SO3={inv['so3_f']:.2e} O3={inv['o3_e']:.2e} T3={inv['t3_f']:.2e} "
            f"SN={inv['sn_f']:.2e} dF={inv['sum_f']:.2e} dL={inv['sum_tau']:.2e} FD={inv['central_fd_f']:.2e} "
            f"| parE={par['energy_err']:.2e} parF={par['force_err']:.2e} parG={par['param_grad_err']:.2e} "
            f"| {'PASS' if (inv['passed'] and par['passed']) else 'FAIL'}",
            flush=True,
        )

    if HAS_E3NN:
        torch.manual_seed(23)
        m_e3 = E3NNGatedMD17EnergyForce(z, hidden_s=12, hidden_g=4).double().to(device)
        inv_e3 = _audit_model(m_e3, expect_chiral=False)
        report["variants"]["e3nn-Gate (lmax=2, 2L)"] = {"invariants": inv_e3, "parity_vs_reference": None}
        report["all_passed"] = bool(report["all_passed"] and inv_e3["passed"])
        print(
            f"  [audit] {'e3nn-Gate (lmax=2, 2L)':38s} | SO3={inv_e3['so3_f']:.2e} O3={inv_e3['o3_e']:.2e} "
            f"T3={inv_e3['t3_f']:.2e} SN={inv_e3['sn_f']:.2e} dF={inv_e3['sum_f']:.2e} dL={inv_e3['sum_tau']:.2e} "
            f"FD={inv_e3['central_fd_f']:.2e} | {'PASS' if inv_e3['passed'] else 'FAIL'}",
            flush=True,
        )

    return report


def _save_split_metadata(mol: str, cfg: dict[str, Any], cache_dir: str, out_dir: Path) -> dict[str, Any]:
    sp = cfg["split"]
    npz_path = Path(cache_dir) / f"md17_{mol}.npz"
    if not npz_path.exists():
        # Trigger download via load_md17
        load_md17(mol, cache_dir=cache_dir, n_train=sp["n_train"], n_test=sp["n_test"], split_seed=sp["split_seed"])
    raw = np.load(npz_path)
    E = raw["E"].astype(np.float32).reshape(-1)
    rng = np.random.default_rng(sp["split_seed"])
    idx = rng.choice(len(E), size=sp["n_train"] + sp["n_test"], replace=False)
    tr_idx, te_idx = idx[: sp["n_train"]], idx[sp["n_train"] :]
    e_mean = float(E[tr_idx].mean())
    e_std = float(E[tr_idx].std()) + 1e-8
    meta = {
        "molecule": mol,
        "npz_filename": npz_path.name,
        "npz_sha256": _sha256_file(npz_path),
        "n_total_frames": int(len(E)),
        "n_atoms": int(len(raw["z"])),
        "atomic_numbers": [int(x) for x in raw["z"].tolist()],
        "split_seed": int(sp["split_seed"]),
        "n_train": int(sp["n_train"]),
        "n_test": int(sp["n_test"]),
        "e_mean_train": e_mean,
        "e_std_train": e_std,
        "train_indices": [int(x) for x in tr_idx.tolist()],
        "test_indices": [int(x) for x in te_idx.tolist()],
    }
    split_file = out_dir / "splits" / f"{mol}.json"
    split_file.parent.mkdir(parents=True, exist_ok=True)
    split_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _build_model(model_key: str, z: torch.Tensor, cfg: dict[str, Any]) -> nn.Module:
    spec = cfg["models"][model_key]
    if spec["class"] == "BrauerAlgMD17EnergyForce":
        return BrauerAlgMD17EnergyForce(z, **spec["kwargs"])
    if spec["class"] == "E3NNGatedMD17EnergyForce":
        if not HAS_E3NN:
            raise RuntimeError("e3nn is not installed.")
        return E3NNGatedMD17EnergyForce(z, **spec["kwargs"])
    raise ValueError(f"Unknown model class {spec['class']!r}")


def _train_and_record(
    mol: str,
    model_key: str,
    display_name: str,
    ctor: Callable[[], nn.Module],
    lr: float,
    data: tuple,
    cfg: dict[str, Any],
    device: torch.device,
    out_dir: Path,
    save_predictions: bool,
) -> dict[str, Any]:
    R_tr, E_tr, F_tr, R_te, E_te, F_te, _, e_std = data
    tr_cfg = cfg["training"]
    epochs = int(tr_cfg["epochs"])
    bs = int(tr_cfg["batch_size"])
    fw = float(tr_cfg["force_weight"])
    gc_max = float(tr_cfg["grad_clip_max_norm"])
    seeds = [int(s) for s in tr_cfg["seeds"]]
    rot_seed = int(tr_cfg["rotation_eval_generator_seed"])
    tail_k = int(tr_cfg["tail_grad_norm_window_epochs"])
    n_train = R_tr.shape[0]
    g_rot = sample_group_element("SO", 3, generator=torch.Generator().manual_seed(rot_seed), dtype=torch.float32).to(device)

    saved_mb, alloc_mb = _measure_single_step_memory(ctor, R_tr[:bs], E_tr[:bs], F_tr[:bs], fw, device)

    per_seed: list[dict[str, Any]] = []
    n_params = 0
    for sd in seeds:
        _cleanup(device)
        torch.manual_seed(sd)
        model = ctor().to(device)
        n_params = _count_params(model)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        use_cg = bool(tr_cfg["cuda_graph"]["enabled_on_cuda"]) and device.type == "cuda"
        trainer = CUDAGraphForceTrainer(
            model, opt, force_weight=fw, grad_clip=gc_max,
            use_cuda_graph=use_cg, warmup_iters=int(tr_cfg["cuda_graph"]["warmup_iters"]),
        )
        # Warmup capture outside training clock; CRITICAL: zero_grad(set_to_none=False)
        # preserves baked .grad buffer addresses inside the captured CUDA Graph.
        if use_cg:
            trainer._capture(R_tr[:bs], E_tr[:bs], F_tr[:bs])
            opt.zero_grad(set_to_none=False)

        t0 = time.perf_counter()
        model.train()
        tail_gns: list[float] = []
        for ep in range(epochs):
            perm = torch.randperm(n_train, device=device)
            for i in range(0, n_train, bs):
                bi = perm[i : i + bs]
                is_partial = int(bi.shape[0]) != bs
                _, gn = trainer.step(R_tr[bi], E_tr[bi], F_tr[bi], is_partial=is_partial)
                if ep >= max(0, epochs - tail_k):
                    tail_gns.append(gn)
            sched.step()
        _sync(device)
        train_s = time.perf_counter() - t0
        tail_gn = statistics.mean(tail_gns) if tail_gns else 0.0

        # Evaluation (in kcal/mol and kcal/(mol*Angstrom))
        model.eval()
        E_id, F_id = model(R_te, create_graph=False)
        E_id_np = (E_id.detach() * e_std).cpu().numpy()
        F_id_np = (F_id.detach() * e_std).cpu().numpy()
        E_true_np = (E_te * e_std).cpu().numpy()
        F_true_np = (F_te * e_std).cpu().numpy()

        R_rot = torch.einsum("ij,bnj->bni", g_rot, R_te)
        F_true_rot = torch.einsum("ij,bnj->bni", g_rot, F_te) * e_std
        F_exp_rot = torch.einsum("ij,bnj->bni", g_rot, F_id.detach()) * e_std
        _, F_pred_rot = model(R_rot, create_graph=False)
        F_pred_rot = F_pred_rot.detach() * e_std

        e_mae = float(np.abs(E_id_np - E_true_np).mean())
        f_mae = float(np.abs(F_id_np - F_true_np).mean())
        good_f_mae = float((F_pred_rot - F_true_rot).abs().mean().item())
        equiv_rmse = float((F_pred_rot - F_exp_rot).pow(2).mean().sqrt().item())

        pred_relpath = None
        if save_predictions:
            pred_dir = out_dir / "predictions"
            pred_dir.mkdir(parents=True, exist_ok=True)
            pred_file = pred_dir / f"{mol}__{model_key}__seed{sd}.npz"
            np.savez_compressed(
                pred_file,
                E_pred=E_id_np.astype(np.float32),
                E_true=E_true_np.astype(np.float32),
                F_pred=F_id_np.astype(np.float32),
                F_true=F_true_np.astype(np.float32),
                F_pred_rot=F_pred_rot.cpu().numpy().astype(np.float32),
                F_true_rot=F_true_rot.cpu().numpy().astype(np.float32),
                F_exp_rot=F_exp_rot.cpu().numpy().astype(np.float32),
            )
            pred_relpath = str(pred_file.relative_to(out_dir)).replace("\\", "/")

        per_seed.append({
            "seed": sd,
            "e_mae": e_mae,
            "f_mae": f_mae,
            "good_f_mae": good_f_mae,
            "equiv_rmse": equiv_rmse,
            "tail_grad_norm": tail_gn,
            "train_time_s": train_s,
            "n_captures": trainer.n_captures,
            "n_replays": trainer.n_replays,
            "n_eager_steps": trainer.n_eager_steps,
            "predictions_file": pred_relpath,
        })
        print(
            f"    seed={sd} | {train_s:5.1f}s | E={e_mae:.3f} | F={f_mae:.3f} | "
            f"gOOD={good_f_mae:.3f} | Eq={equiv_rmse:.2e} | gn={tail_gn:5.1f}",
            flush=True,
        )
        trainer.reset_graph()
        del trainer, opt, sched, model
        _cleanup(device)

    def _agg(key: str) -> tuple[float, float]:
        vals = [row[key] for row in per_seed]
        return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)

    em, es = _agg("e_mae")
    fm, fs = _agg("f_mae")
    gm, gs = _agg("good_f_mae")
    eqm, _ = _agg("equiv_rmse")
    tm, ts = _agg("train_time_s")
    gnm, _ = _agg("tail_grad_norm")
    rec = {
        "model_key": model_key,
        "display_name": display_name,
        "params": n_params,
        "lr": lr,
        "single_step_saved_mb": saved_mb,
        "single_step_alloc_mb": alloc_mb,
        "e_mae_mean": em,
        "e_mae_std": es,
        "f_mae_mean": fm,
        "f_mae_std": fs,
        "good_f_mae_mean": gm,
        "good_f_mae_std": gs,
        "equiv_rmse_mean": eqm,
        "tail_grad_norm_mean": gnm,
        "train_time_s_mean": tm,
        "train_time_s_std": ts,
        "per_seed": per_seed,
    }
    print(
        f"  => {display_name:36s} | P={n_params:5d} | {tm:5.1f}s | saved={saved_mb:5.1f}MB alloc={alloc_mb:5.1f}MB | "
        f"E={em:.3f}+/-{es:.3f} | F={fm:.3f}+/-{fs:.3f} | gOOD={gm:.3f}+/-{gs:.3f}",
        flush=True,
    )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Brauer Molecular Benchmark v1.")
    ap.add_argument("--config", type=str, default=str(_BENCH_DIR / "config.json"))
    ap.add_argument("--out-dir", type=str, default=str(_BENCH_DIR / "results"))
    ap.add_argument("--cache-dir", type=str, default=".cache_md17")
    ap.add_argument("--molecules", type=str, default=None, help="Comma-separated subset (default: all 4 frozen molecules).")
    ap.add_argument("--skip-e3nn", action="store_true")
    ap.add_argument("--invariants-only", action="store_true")
    ap.add_argument("--include-ablation", action="store_true")
    ap.add_argument("--save-predictions", action="store_true")
    ap.add_argument("--invariants-out", type=str, default=None, help="Optional override path for invariants JSON.")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_sha = _sha256_file(cfg_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = get_device(prefer_cuda=True)
    env = _collect_environment(device)
    print(f"=== {cfg['benchmark_name']} | config_sha256={cfg_sha[:12]}... | device={device} | torch={torch.__version__} ===")

    inv = run_invariants_and_parity(cfg, device)
    inv_path = Path(args.invariants_out) if args.invariants_out else (out_dir / "invariants_and_parity.json")
    inv_path.parent.mkdir(parents=True, exist_ok=True)
    inv_payload = {"environment": env, "config_sha256": cfg_sha, "report": inv}
    inv_path.write_text(json.dumps(inv_payload, indent=2), encoding="utf-8")

    if args.invariants_only:
        print(f"Wrote invariant & parity report to {inv_path}")
        if not inv["all_passed"]:
            raise SystemExit(1)
        return

    (out_dir / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    mols = [m.strip() for m in args.molecules.split(",")] if args.molecules else list(cfg["datasets"].keys())
    sp = cfg["split"]
    summary: dict[str, Any] = {
        "benchmark_id": cfg["benchmark_id"],
        "schema_version": cfg["schema_version"],
        "config_sha256": cfg_sha,
        "environment": env,
        "invariants_all_passed": inv["all_passed"],
        "molecules": {},
        "ablation": {},
    }

    for mol in mols:
        print(f"\n[Molecule: {mol}]", flush=True)
        _save_split_metadata(mol, cfg, args.cache_dir, out_dir)
        R_tr, E_tr, F_tr, R_te, E_te, F_te, z, e_std = load_md17(
            mol, cache_dir=args.cache_dir, n_train=sp["n_train"], n_test=sp["n_test"], split_seed=sp["split_seed"]
        )
        data = (
            R_tr.to(device), E_tr.to(device), F_tr.to(device),
            R_te.to(device), E_te.to(device), F_te.to(device),
            z.to(device), e_std,
        )
        z_dev = data[6]
        mol_rows = []
        for model_key, spec in cfg["models"].items():
            if spec.get("optional_dependency") == "e3nn" and (args.skip_e3nn or not HAS_E3NN):
                continue
            print(f"  [model: {spec['display_name']}]", flush=True)
            rec = _train_and_record(
                mol, model_key, spec["display_name"],
                lambda mk=model_key, zd=z_dev: _build_model(mk, zd, cfg),
                float(spec["lr"]), data, cfg, device, out_dir, args.save_predictions,
            )
            mol_rows.append(rec)

        mol_path = out_dir / "metrics" / f"{mol}.json"
        mol_path.parent.mkdir(parents=True, exist_ok=True)
        mol_path.write_text(json.dumps({"molecule": mol, "rows": mol_rows}, indent=2), encoding="utf-8")
        summary["molecules"][mol] = mol_rows

        if args.include_ablation and mol in cfg["ablation_grid"]["molecules"]:
            print(f"  [2x2 ablation: {mol}]", flush=True)
            ab_rows = []
            base_kw = dict(cfg["models"]["brauer_alg_1h_undir_poly_asinh"]["kwargs"])
            for ct in cfg["ablation_grid"]["cutoff_types"]:
                for ea in cfg["ablation_grid"]["edge_asinh_values"]:
                    akey = f"brauer_1h_undir_{ct[:4]}_asinh{int(ea)}"
                    label = f"1h-undir ({ct[:4]}, asinh={int(ea)})"
                    kw = dict(base_kw, cutoff_type=ct, edge_asinh=ea)
                    ab_rows.append(_train_and_record(
                        mol, akey, label,
                        lambda kw=kw, zd=z_dev: BrauerAlgMD17EnergyForce(zd, **kw),
                        float(cfg["models"]["brauer_alg_1h_undir_poly_asinh"]["lr"]),
                        data, cfg, device, out_dir, args.save_predictions,
                    ))
            ab_path = out_dir / "metrics" / f"{mol}_ablation.json"
            ab_path.write_text(json.dumps({"molecule": mol, "rows": ab_rows}, indent=2), encoding="utf-8")
            summary["ablation"][mol] = ab_rows

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote summary to {summary_path}")


if __name__ == "__main__":
    main()
