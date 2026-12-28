"""Reproducible runner for Brauer Periodic Materials Benchmark v1."""

from __future__ import annotations

import argparse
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
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from brauer_equivariant import (
    BrauerPeriodicCrystalPotential,
    apply_cutoff,
    audit_periodic_crystal,
    energy_force_stress,
    format_audit_markdown,
    get_device,
    measure_single_step_memory,
    periodic_radius_graph,
    sample_group_element,
)
from stillinger_weber import (
    diamond_silicon_unit_cell,
    generate_sw_si_dataset,
    load_external_crystal_npz,
)

try:
    from e3nn import o3
    from e3nn.nn import Gate

    HAS_E3NN = True
except ImportError:
    o3 = None  # type: ignore[assignment]
    Gate = None  # type: ignore[assignment]
    HAS_E3NN = False


class PlainPBCMLP(nn.Module):
    """Non-equivariant control MLP on wrapped fractional coordinates + lattice matrix."""

    def __init__(self, n_atoms: int, hidden: int = 64) -> None:
        super().__init__()
        self.n_atoms = int(n_atoms)
        in_dim = 3 * self.n_atoms + 9
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def energy(self, R: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
        inv_L = torch.linalg.inv(cell)
        frac = torch.matmul(R, inv_L) % 1.0
        feat = torch.cat((frac.reshape(R.shape[0], -1), cell.reshape(R.shape[0], -1)), dim=-1)
        return self.net(feat).squeeze(-1)

    def forward(
        self,
        R: torch.Tensor,
        cell: torch.Tensor,
        *,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return energy_force_stress(self.energy, R, cell, create_graph=create_graph)


if HAS_E3NN:

    class E3NNPeriodicGate(nn.Module):
        """Same-harness periodic ``e3nn`` ``o3.Gate`` baseline using ``periodic_radius_graph``."""

        def __init__(
            self,
            z_types: torch.Tensor,
            *,
            hidden_s: int = 12,
            hidden_g: int = 4,
            n_rbf: int = 12,
            rcut: float = 4.2,
            num_species: int = 119,
        ) -> None:
            super().__init__()
            self.register_buffer("z_types", z_types.long(), persistent=False)
            self.rcut = float(rcut)
            self.register_buffer("rbf_centers", torch.linspace(0.5, max(1.0, rcut - 0.5), n_rbf))
            self.rbf_gamma = float(2.0 * (n_rbf / max(1.0, rcut)) ** 2 / max(1.0, 2.88))

            self.z_emb = nn.Embedding(num_species, hidden_s)
            self.irreps_in = o3.Irreps(f"{hidden_s}x0e")
            self.irreps_sh = o3.Irreps.spherical_harmonics(2)
            irreps_s = o3.Irreps(f"{hidden_s}x0e")
            irreps_g = o3.Irreps(f"{hidden_g}x1o + {hidden_g}x2e")
            irreps_gates = o3.Irreps(f"{2 * hidden_g}x0e")
            self.gate1 = Gate(irreps_s, [torch.nn.functional.silu], irreps_gates, [torch.sigmoid], irreps_g)
            self.tp1 = o3.FullyConnectedTensorProduct(
                self.irreps_in, self.irreps_sh, self.gate1.irreps_in, shared_weights=False
            )
            self.fc1 = nn.Sequential(nn.Linear(n_rbf, 32), nn.SiLU(), nn.Linear(32, self.tp1.weight_numel))
            self.tp2 = o3.FullyConnectedTensorProduct(
                self.gate1.irreps_out, self.irreps_sh, o3.Irreps(f"{hidden_s}x0e"), shared_weights=False
            )
            self.fc2 = nn.Sequential(nn.Linear(n_rbf, 32), nn.SiLU(), nn.Linear(32, self.tp2.weight_numel))
            self.head = nn.Sequential(nn.Linear(hidden_s, 32), nn.SiLU(), nn.Linear(32, 1))

        def energy(self, R: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
            b_size, n_atoms, _ = R.shape
            b_idx, src, dst, rij = periodic_radius_graph(R, cell, self.rcut)
            h0 = self.z_emb(self.z_types).unsqueeze(0).expand(b_size, -1, -1)
            if int(b_idx.numel()) == 0:
                return self.head(h0).sum(dim=(-2, -1)) + (R * 0.0).sum() + (cell * 0.0).sum()

            r_len = torch.sqrt((rij * rij).sum(dim=-1, keepdim=True) + 1e-18)
            u = rij / r_len
            env = apply_cutoff(r_len, self.rcut, "polynomial")
            centers = self.rbf_centers.to(dtype=R.dtype, device=R.device)
            rbf = torch.exp(-((r_len - centers) ** 2) * self.rbf_gamma) * env
            sh = o3.spherical_harmonics(self.irreps_sh, u, normalize=False, normalization="component")

            dst_flat = b_idx * n_atoms + src
            h_flat = h0.reshape(b_size * n_atoms, -1)
            m1 = self.tp1(h0[b_idx, dst], sh, self.fc1(rbf)) * env
            a1 = torch.zeros((b_size * n_atoms, self.gate1.irreps_in.dim), dtype=R.dtype, device=R.device)
            a1.index_add_(0, dst_flat, m1)
            h1 = self.gate1(a1 / 4.0)

            h1_b = h1.view(b_size, n_atoms, -1)
            m2 = self.tp2(h1_b[b_idx, dst], sh, self.fc2(rbf)) * env
            a2 = torch.zeros((b_size * n_atoms, h0.shape[-1]), dtype=R.dtype, device=R.device)
            a2.index_add_(0, dst_flat, m2)
            h2 = h0 + a2.view(b_size, n_atoms, -1) / 4.0
            return self.head(h2).sum(dim=(-2, -1))

        def forward(
            self,
            R: torch.Tensor,
            cell: torch.Tensor,
            *,
            create_graph: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return energy_force_stress(self.energy, R, cell, create_graph=create_graph)


def _git_info() -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        try:
            return subprocess.check_output(args, cwd=_ROOT, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return "unknown"

    dirty = _run(["git", "status", "--porcelain"])
    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "short_commit": _run(["git", "rev-parse", "--short", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(dirty) if dirty != "unknown" else None,
    }


def _collect_environment(device: torch.device) -> dict[str, Any]:
    env: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": _git_info(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "has_e3nn": HAS_E3NN,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        env["gpu"] = {"name": props.name, "total_vram_gb": round(props.total_memory / (1024**3), 3)}
    return env


def run_invariants_and_parity(cfg: dict[str, Any], device: torch.device) -> dict[str, Any]:
    tols = cfg["invariant_tolerances_float64"]
    R0, L0, z = diamond_silicon_unit_cell(dtype=torch.float64)
    rng = np.random.default_rng(17)
    frac0 = torch.matmul(R0, torch.linalg.inv(L0))
    deform = torch.tensor([[1.02, 0.015, -0.01], [0.015, 0.99, 0.02], [-0.01, 0.02, 1.01]], dtype=torch.float64)
    L_b = torch.matmul(L0, deform).unsqueeze(0).to(device)
    disp = torch.from_numpy(rng.normal(0.0, 0.12, size=(1, 8, 3))).to(device)
    R_b = (torch.matmul(frac0, L_b[0]).unsqueeze(0).to(device)) + disp
    perm = torch.tensor([1, 0, 3, 2, 5, 4, 7, 6], dtype=torch.long, device=device)

    reports: dict[str, dict[str, Any]] = {}
    b_spec = cfg["models"]["brauer_periodic_poly_asinh"]["kwargs"]
    reports["BrauerPeriodic (O3, poly C2, asinh)"] = audit_periodic_crystal(
        lambda zz: BrauerPeriodicCrystalPotential(zz, **b_spec),
        R_b,
        L_b,
        z.to(device),
        perm=perm,
        expect_chiral=False,
        tolerances=tols,
    )
    if HAS_E3NN:
        e_spec = cfg["models"]["e3nn_periodic_gate"]["kwargs"]
        reports["e3nn-Gate Periodic (lmax=2, 2L)"] = audit_periodic_crystal(
            lambda zz: E3NNPeriodicGate(zz, **e_spec),
            R_b,
            L_b,
            z.to(device),
            perm=perm,
            expect_chiral=False,
            tolerances=tols,
        )
    all_passed = all(r["passed"] for r in reports.values())
    return {"all_passed": all_passed, "reports": reports}


def _eval_split(
    model: nn.Module,
    R: torch.Tensor,
    L: torch.Tensor,
    E: torch.Tensor,
    F: torch.Tensor,
    S: torch.Tensor,
    e_mean: float,
    e_std: float,
    device: torch.device,
    *,
    g_eval: torch.Tensor | None = None,
) -> dict[str, float]:
    model.eval()
    n_atoms = float(R.shape[1])
    Rd = R.to(device)
    Ld = L.to(device)
    if g_eval is not None:
        Rd = torch.matmul(Rd, g_eval.T)
        Ld = torch.matmul(Ld, g_eval.T)

    e_errs, f_errs, s_errs = [], [], []
    bs = 8 if n_atoms >= 32 else 16
    for i in range(0, Rd.shape[0], bs):
        j = min(Rd.shape[0], i + bs)
        Ep, Fp, Sp = model(Rd[i:j], Ld[i:j], create_graph=False)
        Ep_phys = (Ep * e_std + e_mean) * n_atoms
        Fp_phys = Fp * e_std
        Sp_phys = Sp * e_std
        Ft_j = F[i:j].to(device)
        St_j = S[i:j].to(device)
        if g_eval is not None:
            Ft_j = torch.matmul(Ft_j, g_eval.T)
            St_j = g_eval @ St_j @ g_eval.T
        e_errs.append(((Ep_phys - E[i:j].to(device)) / n_atoms).abs().detach())
        f_errs.append((Fp_phys - Ft_j).abs().detach())
        s_errs.append((Sp_phys - St_j).abs().detach())

    return {
        "e_mae": float(torch.cat(e_errs).mean().item()),
        "f_mae": float(torch.cat(f_errs).mean().item()),
        "s_mae": float(torch.cat(s_errs).mean().item()),
    }


def _eval_equiv_rmse(model: nn.Module, R: torch.Tensor, L: torch.Tensor, e_std: float, g_eval: torch.Tensor, device: torch.device) -> float:
    model.eval()
    Rd = R[: min(16, R.shape[0])].to(device)
    Ld = L[: min(16, L.shape[0])].to(device)
    _, F0, _ = model(Rd, Ld, create_graph=False)
    _, Fg, _ = model(torch.matmul(Rd, g_eval.T), torch.matmul(Ld, g_eval.T), create_graph=False)
    diff = (Fg - torch.matmul(F0, g_eval.T)) * e_std
    return float(torch.sqrt((diff * diff).mean()).item())


def _train_and_eval(
    name: str,
    spec: dict[str, Any],
    ctor: Callable[[torch.Tensor], nn.Module],
    dataset: dict[str, Any],
    cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    tr_cfg = cfg["training"]
    epochs = int(tr_cfg["epochs"])
    bs = int(tr_cfg["batch_size"])
    fw = float(tr_cfg["force_weight"])
    sw = float(tr_cfg["stress_weight"])
    seeds = [int(s) for s in tr_cfg["seeds"]]

    z_unit = dataset["z_unit"].to(device)
    e_mean = float(dataset["e_mean_per_atom"])
    e_std = float(dataset["e_std_per_atom"])
    R_tr, L_tr, E_tr, F_tr, S_tr = dataset["train"]
    R_te, L_te, E_te, F_te, S_te = dataset["test"]
    n_atoms = float(z_unit.shape[0])

    E_tr_n = ((E_tr / n_atoms) - e_mean) / e_std
    F_tr_n = F_tr / e_std
    S_tr_n = S_tr / e_std

    gen_r = torch.Generator().manual_seed(int(tr_cfg["rotation_eval_generator_seed"]))
    g_eval = sample_group_element("O", 3, generator=gen_r, dtype=torch.float32).to(device)

    saved_mb, alloc_mb = measure_single_step_memory(
        lambda m: (
            (lambda Ep, Fp, Sp: (Ep - E_tr_n[:bs].to(device)).pow(2).mean()
             + fw * (Fp - F_tr_n[:bs].to(device)).pow(2).mean()
             + sw * (Sp - S_tr_n[:bs].to(device)).pow(2).mean())(
                *m(R_tr[:bs].to(device), L_tr[:bs].to(device), create_graph=True)
            )
        ),
        lambda: ctor(z_unit),
        device,
    )

    per_seed = []
    n_params = 0
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = ctor(z_unit).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = torch.optim.Adam(model.parameters(), lr=float(spec["lr"]))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        model.train()
        for _ep in range(epochs):
            perm = torch.randperm(R_tr.shape[0])
            for i in range(0, R_tr.shape[0], bs):
                idx = perm[i : i + bs]
                opt.zero_grad(set_to_none=False)
                Ep, Fp, Sp = model(R_tr[idx].to(device), L_tr[idx].to(device), create_graph=True)
                loss = (
                    (Ep - E_tr_n[idx].to(device)).pow(2).mean()
                    + fw * (Fp - F_tr_n[idx].to(device)).pow(2).mean()
                    + sw * (Sp - S_tr_n[idx].to(device)).pow(2).mean()
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr_cfg["grad_clip_max_norm"]))
                opt.step()
            sched.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0

        id_m = _eval_split(model, R_te, L_te, E_te, F_te, S_te, e_mean, e_std, device)
        good_m = _eval_split(model, R_te, L_te, E_te, F_te, S_te, e_mean, e_std, device, g_eval=g_eval)
        equiv = _eval_equiv_rmse(model, R_te, L_te, e_std, g_eval, device)

        shear_f = None
        if "shear_gl3z_ood" in dataset:
            R_sh, L_sh, E_sh, F_sh, S_sh = dataset["shear_gl3z_ood"]
            shear_f = _eval_split(model, R_sh, L_sh, E_sh, F_sh, S_sh, e_mean, e_std, device)["f_mae"]

        sup_f = None
        if "supercell_2x2x2_ood" in dataset and spec["class"] != "PlainPBCMLP":
            R_sp, L_sp, E_sp, F_sp, S_sp = dataset["supercell_2x2x2_ood"]
            sup_model = ctor(dataset["z_supercell"].to(device)).to(device)
            sup_model.load_state_dict(model.state_dict())
            sup_f = _eval_split(sup_model, R_sp, L_sp, E_sp, F_sp, S_sp, e_mean, e_std, device)["f_mae"]

        per_seed.append(
            {
                "seed": seed,
                "train_time_s": elapsed,
                "e_mae": id_m["e_mae"],
                "f_mae": id_m["f_mae"],
                "s_mae": id_m["s_mae"],
                "good_f_mae": good_m["f_mae"],
                "shear_f_mae": shear_f,
                "sup_f_mae": sup_f,
                "equiv_rmse": equiv,
            }
        )

    def _ms(key: str) -> tuple[float | None, float | None]:
        vals = [p[key] for p in per_seed if p[key] is not None]
        if not vals:
            return None, None
        return float(statistics.mean(vals)), float(statistics.stdev(vals) if len(vals) > 1 else 0.0)

    em, es = _ms("e_mae")
    fm, fs = _ms("f_mae")
    sm, ss = _ms("s_mae")
    gm, gs = _ms("good_f_mae")
    shm, shs = _ms("shear_f_mae")
    spm, sps = _ms("sup_f_mae")
    eqm, _ = _ms("equiv_rmse")
    tm, _ = _ms("train_time_s")
    return {
        "model_key": name,
        "display_name": spec["display_name"],
        "params": n_params,
        "train_time_s_mean": tm,
        "single_step_saved_mb": saved_mb,
        "single_step_alloc_mb": alloc_mb,
        "e_mae_mean": em, "e_mae_std": es,
        "f_mae_mean": fm, "f_mae_std": fs,
        "s_mae_mean": sm, "s_mae_std": ss,
        "good_f_mae_mean": gm, "good_f_mae_std": gs,
        "shear_f_mae_mean": shm, "shear_f_mae_std": shs,
        "sup_f_mae_mean": spm, "sup_f_mae_std": sps,
        "equiv_rmse_mean": eqm,
        "per_seed": per_seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=_BENCH_DIR / "config.json")
    parser.add_argument("--out-dir", type=Path, default=_BENCH_DIR / "results")
    parser.add_argument("--invariants-only", action="store_true")
    parser.add_argument("--data-npz", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    args = parser.parse_args()

    cfg_bytes = args.config.read_bytes().replace(b"\r\n", b"\n")
    cfg = json.loads(cfg_bytes.decode("utf-8"))
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.seeds is not None:
        cfg["training"]["seeds"] = args.seeds

    device = torch.device(args.device) if args.device else get_device("auto")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = _collect_environment(device)
    (args.out_dir / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    audit = run_invariants_and_parity(cfg, device)
    (args.out_dir / "invariants_and_parity.json").write_text(
        json.dumps({"environment": env, "reports": audit["reports"], "all_passed": audit["all_passed"]}, indent=2),
        encoding="utf-8",
    )
    (args.out_dir / "INVARIANTS.md").write_text(
        format_audit_markdown("Brauer Periodic Materials v1 — float64 Invariant & FD Audit", audit["reports"]),
        encoding="utf-8",
    )
    print(f"Periodic float64 audit: all_passed={audit['all_passed']} (device={device})")
    if args.invariants_only:
        return

    if args.data_npz is not None:
        dd = cfg["default_dataset"]
        dataset = load_external_crystal_npz(
            args.data_npz, n_train=dd["n_train"], n_test=dd["n_test"], split_seed=dd["split_seed"]
        )
    else:
        dd = cfg["default_dataset"]
        dataset = generate_sw_si_dataset(
            n_train=dd["n_train"],
            n_test=dd["n_test"],
            n_shear_ood=dd["n_shear_gl3z_ood"],
            n_supercell_ood=dd["n_supercell_2x2x2_ood"],
            split_seed=dd["split_seed"],
        )

    rows = []
    for key, spec in cfg["models"].items():
        if spec["class"] == "BrauerPeriodicCrystalPotential":
            ctor = lambda zz, kw=spec["kwargs"]: BrauerPeriodicCrystalPotential(zz, **kw)
        elif spec["class"] == "E3NNPeriodicGate":
            if not HAS_E3NN:
                print(f"Skipping {key} (e3nn not installed)")
                continue
            ctor = lambda zz, kw=spec["kwargs"]: E3NNPeriodicGate(zz, **kw)
        elif spec["class"] == "PlainPBCMLP":
            ctor = lambda zz, kw=spec["kwargs"]: PlainPBCMLP(len(zz), **kw)
        else:
            continue
        print(f"Training {spec['display_name']} ...")
        rows.append(_train_and_eval(key, spec, ctor, dataset, cfg, device))

    summary = {
        "benchmark_id": cfg["benchmark_id"],
        "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
        "dataset_source": dataset["source"],
        "environment": env,
        "models": rows,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    from render_tables import render_from_dir

    (args.out_dir / "TABLES.md").write_text(render_from_dir(args.out_dir), encoding="utf-8")
    print(f"Wrote summary.json and TABLES.md to {args.out_dir}")


if __name__ == "__main__":
    main()
