"""Reproducible runner for Brauer Rigid-Body Robotics Benchmark v1."""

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
    BrauerRigidBodyPotential,
    apply_cutoff,
    audit_rigid_body,
    energy_force_torque,
    format_audit_markdown,
    get_device,
    measure_single_step_memory,
    sample_group_element,
)
from rigid_body_sim import (
    coupled_rigid_body_energy,
    generate_rigid_body_dataset,
    make_full_spd_inertias,
    rollout_rigid_bodies,
)

try:
    from e3nn import o3
    from e3nn.nn import Gate

    HAS_E3NN = True
except ImportError:
    o3 = None  # type: ignore[assignment]
    Gate = None  # type: ignore[assignment]
    HAS_E3NN = False


class PlainRigidBodyMLP(nn.Module):
    """Non-equivariant control MLP on flattened ``(p, R_body, I_world)``."""

    def __init__(self, n_bodies: int, hidden: int = 64) -> None:
        super().__init__()
        self.n_bodies = int(n_bodies)
        in_dim = n_bodies * (3 + 9 + 9)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def energy(
        self,
        p: torch.Tensor,
        R_body: torch.Tensor,
        I_body: torch.Tensor,
        *,
        gravity: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = p.shape[0]
        I_w = torch.matmul(torch.matmul(R_body, I_body), R_body.transpose(-1, -2))
        feat = torch.cat((p.reshape(b, -1), R_body.reshape(b, -1), I_w.reshape(b, -1)), dim=-1)
        return self.net(feat).squeeze(-1)

    def forward(
        self,
        p: torch.Tensor,
        R_body: torch.Tensor,
        I_body: torch.Tensor,
        *,
        gravity: torch.Tensor | None = None,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        def _fn(pi: torch.Tensor, Ri: torch.Tensor) -> torch.Tensor:
            return self.energy(pi, Ri, I_body, gravity=gravity)

        return energy_force_torque(_fn, p, R_body, create_graph=create_graph)


if HAS_E3NN:

    class E3NNRigidBodyGate(nn.Module):
        """Same-harness ``e3nn`` ``o3.Gate`` SO(3) rigid-body potential baseline."""

        def __init__(
            self,
            *,
            hidden_s: int = 12,
            hidden_g: int = 4,
            n_rbf: int = 10,
            rcut: float = 8.0,
        ) -> None:
            super().__init__()
            self.rcut = float(rcut)
            self.register_buffer("rbf_centers", torch.linspace(0.5, max(1.0, rcut - 0.5), n_rbf))
            self.rbf_gamma = float(2.0 * (n_rbf / max(1.0, rcut)) ** 2 / max(1.0, 2.88))
            self.irreps_in = o3.Irreps("3x1o + 1x0e + 1x2e")
            self.irreps_sh = o3.Irreps.spherical_harmonics(2)
            self.gate = Gate(
                o3.Irreps(f"{hidden_s}x0e"),
                [torch.nn.functional.silu],
                o3.Irreps(f"{2 * hidden_g}x0e"),
                [torch.sigmoid],
                o3.Irreps(f"{hidden_g}x1o + {hidden_g}x2e"),
            )
            self.tp1 = o3.FullyConnectedTensorProduct(
                self.irreps_in, self.irreps_sh, self.gate.irreps_in, shared_weights=False
            )
            self.fc1 = nn.Sequential(nn.Linear(n_rbf, 32), nn.SiLU(), nn.Linear(32, self.tp1.weight_numel))
            self.tp2 = o3.FullyConnectedTensorProduct(
                self.gate.irreps_out, self.irreps_sh, o3.Irreps(f"{hidden_s}x0e"), shared_weights=False
            )
            self.fc2 = nn.Sequential(nn.Linear(n_rbf, 32), nn.SiLU(), nn.Linear(32, self.tp2.weight_numel))
            self.head = nn.Sequential(nn.Linear(hidden_s, 32), nn.SiLU(), nn.Linear(32, 1))

        def energy(
            self,
            p: torch.Tensor,
            R_body: torch.Tensor,
            I_body: torch.Tensor,
            *,
            gravity: torch.Tensor | None = None,
        ) -> torch.Tensor:
            b, n, _ = p.shape
            I_w = torch.matmul(torch.matmul(R_body, I_body), R_body.transpose(-1, -2))
            tr = I_w.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True)
            I_tl = I_w - (tr.unsqueeze(-1) / 3.0) * torch.eye(3, dtype=p.dtype, device=p.device)
            # Pack 3 body axes (3x1o), trace (1x0e), and traceless symmetric quadrupole (1x2e via cart_to_sh)
            axes = R_body.transpose(-1, -2).reshape(b, n, 9)
            q5 = torch.stack(
                (
                    I_tl[..., 0, 1],
                    I_tl[..., 1, 2],
                    (2.0 * I_tl[..., 2, 2] - I_tl[..., 0, 0] - I_tl[..., 1, 1]) / (2.0 * 3.0**0.5),
                    I_tl[..., 0, 2],
                    0.5 * (I_tl[..., 0, 0] - I_tl[..., 1, 1]),
                ),
                dim=-1,
            )
            h0 = torch.cat((axes, tr, q5), dim=-1)

            diff = p.unsqueeze(1) - p.unsqueeze(2)
            with torch.no_grad():
                eye = torch.eye(n, dtype=torch.bool, device=p.device).unsqueeze(0)
                active = (torch.linalg.norm(diff.detach(), dim=-1) < self.rcut) & (~eye)
                bi, si, di = active.nonzero(as_tuple=True)
            if int(bi.numel()) == 0:
                return (p * 0.0).sum() + (R_body * 0.0).sum()

            rij = p[bi, di] - p[bi, si]
            r_len = torch.sqrt((rij * rij).sum(dim=-1, keepdim=True) + 1e-18)
            u = rij / r_len
            env = apply_cutoff(r_len, self.rcut, "polynomial")
            centers = self.rbf_centers.to(dtype=p.dtype, device=p.device)
            rbf = torch.exp(-((r_len - centers) ** 2) * self.rbf_gamma) * env
            sh = o3.spherical_harmonics(self.irreps_sh, u, normalize=False, normalization="component")

            dst_flat = bi * n + si
            m1 = self.tp1(h0[bi, di], sh, self.fc1(rbf)) * env
            a1 = torch.zeros((b * n, self.gate.irreps_in.dim), dtype=p.dtype, device=p.device)
            a1.index_add_(0, dst_flat, m1)
            h1 = self.gate(a1 / 3.0).view(b, n, -1)

            m2 = self.tp2(h1[bi, di], sh, self.fc2(rbf)) * env
            a2 = torch.zeros((b * n, self.head[0].in_features), dtype=p.dtype, device=p.device)
            a2.index_add_(0, dst_flat, m2)
            return self.head(a2.view(b, n, -1) / 3.0).sum(dim=(-2, -1))

        def forward(
            self,
            p: torch.Tensor,
            R_body: torch.Tensor,
            I_body: torch.Tensor,
            *,
            gravity: torch.Tensor | None = None,
            create_graph: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            def _fn(pi: torch.Tensor, Ri: torch.Tensor) -> torch.Tensor:
                return self.energy(pi, Ri, I_body, gravity=gravity)

            return energy_force_torque(_fn, p, R_body, create_graph=create_graph)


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
    gen = torch.Generator().manual_seed(41)
    torch.manual_seed(43)
    p = torch.randn((2, 4, 3), dtype=torch.float64, device=device) * 1.4
    R = torch.stack(
        [
            torch.stack([sample_group_element("SO", 3, generator=gen, dtype=torch.float64) for _ in range(4)])
            for _ in range(2)
        ]
    ).to(device)
    _m_id, I_id = make_full_spd_inertias(4, seed=9, identical=True, dtype=torch.float64)
    I_b = I_id.unsqueeze(0).expand(2, 4, 3, 3).clone().to(device)
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long, device=device)

    reports: dict[str, dict[str, Any]] = {}
    b_spec = cfg["models"]["brauer_rigid_body_so3"]["kwargs"]
    reports["BrauerRigidBody (chiral SO3, free)"] = audit_rigid_body(
        BrauerRigidBodyPotential(**b_spec),
        p, R, I_b, perm=perm, expect_chiral=True, tolerances=tols,
    )
    g_vec = torch.tensor([[0.0, 0.0, -0.5], [0.0, 0.0, -0.5]], dtype=torch.float64, device=device)
    reports["BrauerRigidBody (chiral SO3, fixed gravity g)"] = audit_rigid_body(
        BrauerRigidBodyPotential(**b_spec, with_gravity=True),
        p, R, I_b, gravity=g_vec, perm=perm, expect_chiral=True, tolerances=tols,
    )

    # Exact float64 2,000-step Lie-Poisson conservation audit on ground-truth systems
    ref_rollouts: dict[str, dict[str, float]] = {}
    for sys_cfg in cfg["systems"]:
        ds = generate_rigid_body_dataset(sys_cfg["n_bodies"], n_train=8, n_test=4, split_seed=cfg["split_seed"])
        nb = sys_cfg["n_bodies"]
        ri = ds["rollout_init"]
        m_b = ds["masses"].unsqueeze(0).expand(2, nb).to(device)
        I_sys = ds["I_body"].unsqueeze(0).expand(2, nb, 3, 3).to(device)
        out = rollout_rigid_bodies(
            lambda pi, Ri, Ib=I_sys, mb=m_b: energy_force_torque(
                lambda x, y: coupled_rigid_body_energy(x, y, Ib, masses=mb), pi, Ri
            ),
            m_b, I_sys,
            ri["p0"].to(device), ri["P0"].to(device), ri["R0"].to(device), ri["pi0"].to(device),
            n_steps=int(sys_cfg["rollout_steps"]),
            dt=float(sys_cfg["rollout_dt"]),
            sample_every=50,
        )
        # Also test exact free-rotor (tau=0) Casimir ||pi_i||^2 preservation
        free_out = rollout_rigid_bodies(
            lambda pi, Ri: (
                torch.zeros(pi.shape[0], dtype=pi.dtype, device=pi.device),
                torch.zeros_like(pi),
                torch.zeros_like(pi),
            ),
            m_b, I_sys,
            ri["p0"].to(device), ri["P0"].to(device), ri["R0"].to(device), ri["pi0"].to(device),
            n_steps=int(sys_cfg["rollout_steps"]),
            dt=float(sys_cfg["rollout_dt"]),
            sample_every=50,
        )
        ref_rollouts[sys_cfg["name"]] = {
            **{k: v for k, v in out.items() if isinstance(v, float)},
            "free_rotor_casimir_drift": free_out["max_casimir_drift"],
        }
        rt = cfg["rollout_conservation_tolerances_float64"]
        ok_r = (
            out["max_rel_e_drift"] <= rt["max_rel_e_drift"]
            and out["max_p_drift"] <= rt["max_p_drift"]
            and out["max_l_drift"] <= rt["max_l_drift"]
            and free_out["max_casimir_drift"] <= rt["free_rotor_casimir_drift"]
            and out["max_so3_orth_err"] <= rt["max_so3_orth_err"]
            and out["max_so3_det_err"] <= rt["max_so3_det_err"]
        )
        if not ok_r:
            raise RuntimeError(f"Ground-truth rollout conservation failed for {sys_cfg['name']}: {ref_rollouts[sys_cfg['name']]}")

    all_passed = all(r["passed"] for r in reports.values())
    return {"all_passed": all_passed, "reports": reports, "reference_rollout_float64": ref_rollouts}


def _train_and_eval_system(
    sys_cfg: dict[str, Any],
    cfg: dict[str, Any],
    device: torch.device,
) -> list[dict[str, Any]]:
    nb = int(sys_cfg["n_bodies"])
    ds = generate_rigid_body_dataset(
        nb, n_train=int(sys_cfg["n_train"]), n_test=int(sys_cfg["n_test"]), split_seed=int(cfg["split_seed"])
    )
    tr_cfg = cfg["training"]
    epochs = int(tr_cfg["epochs"])
    bs = int(tr_cfg["batch_size"])
    fw = float(tr_cfg["force_weight"])
    tw = float(tr_cfg["torque_weight"])
    seeds = [int(s) for s in tr_cfg["seeds"]]

    u_mean, u_std = ds["u_mean"], ds["u_std"]
    tr, te = ds["train"], ds["test"]
    U_tr_n = (tr["U"] - u_mean) / u_std
    F_tr_n = tr["F"] / u_std
    T_tr_n = tr["tau"] / u_std
    I_b = ds["I_body"].to(device=device, dtype=torch.float32)
    m_b = ds["masses"].to(device=device, dtype=torch.float32)

    gen_r = torch.Generator().manual_seed(int(tr_cfg["se3_eval_generator_seed"]))
    g_eval = sample_group_element("SO", 3, generator=gen_r, dtype=torch.float32).to(device)
    t_eval = torch.tensor([[[4.2, -3.1, 2.7]]], dtype=torch.float32, device=device)

    rows = []
    for key, spec in cfg["models"].items():
        if spec["class"] == "BrauerRigidBodyPotential":
            ctor: Callable[[], nn.Module] = lambda kw=spec["kwargs"]: BrauerRigidBodyPotential(**kw)
        elif spec["class"] == "E3NNRigidBodyGate":
            if not HAS_E3NN:
                print(f"Skipping {key} (e3nn not installed)")
                continue
            ctor = lambda kw=spec["kwargs"]: E3NNRigidBodyGate(**kw)
        elif spec["class"] == "PlainRigidBodyMLP":
            ctor = lambda kw=spec["kwargs"]: PlainRigidBodyMLP(nb, **kw)
        else:
            continue

        I_bs = I_b.unsqueeze(0).expand(bs, nb, 3, 3)
        saved_mb, alloc_mb = measure_single_step_memory(
            lambda m: (
                (lambda Up, Fp, Tp: (Up - U_tr_n[:bs].to(device)).pow(2).mean()
                 + fw * (Fp - F_tr_n[:bs].to(device)).pow(2).mean()
                 + tw * (Tp - T_tr_n[:bs].to(device)).pow(2).mean())(
                    *m(tr["p"][:bs].to(device), tr["R"][:bs].to(device), I_bs, create_graph=True)
                )
            ),
            ctor,
            device,
        )

        per_seed = []
        n_params = 0
        roll_metrics = {}
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = ctor().to(device)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            opt = torch.optim.Adam(model.parameters(), lr=float(spec["lr"]))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            t0 = time.perf_counter()
            model.train()
            for _ep in range(epochs):
                perm = torch.randperm(tr["p"].shape[0])
                for i in range(0, tr["p"].shape[0], bs):
                    idx = perm[i : i + bs]
                    cur_b = idx.shape[0]
                    opt.zero_grad(set_to_none=False)
                    Up, Fp, Tp = model(
                        tr["p"][idx].to(device),
                        tr["R"][idx].to(device),
                        I_b.unsqueeze(0).expand(cur_b, nb, 3, 3),
                        create_graph=True,
                    )
                    loss = (
                        (Up - U_tr_n[idx].to(device)).pow(2).mean()
                        + fw * (Fp - F_tr_n[idx].to(device)).pow(2).mean()
                        + tw * (Tp - T_tr_n[idx].to(device)).pow(2).mean()
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr_cfg["grad_clip_max_norm"]))
                    opt.step()
                sched.step()
            elapsed = time.perf_counter() - t0

            model.eval()
            pt, Rt = te["p"].to(device), te["R"].to(device)
            It = I_b.unsqueeze(0).expand(pt.shape[0], nb, 3, 3)
            Up, Fp, Tp = model(pt, Rt, It, create_graph=False)
            u_mae = float(((Up * u_std + u_mean) - te["U"].to(device)).abs().mean().item())
            f_mae = float((Fp * u_std - te["F"].to(device)).abs().mean().item())
            t_mae = float((Tp * u_std - te["tau"].to(device)).abs().mean().item())

            pt_g = torch.einsum("ij,bnj->bni", g_eval, pt) + t_eval
            Rt_g = torch.einsum("ij,bnjk->bnik", g_eval, Rt)
            _Ug, Fg, Tg = model(pt_g, Rt_g, It, create_graph=False)
            Ft_g = torch.einsum("ij,bnj->bni", g_eval, te["F"].to(device))
            good_f = float((Fg * u_std - Ft_g).abs().mean().item())
            good_t = float((Tg * u_std - te["tau"].to(device)).abs().mean().item())
            eq_diff = (Fg - torch.einsum("ij,bnj->bni", g_eval, Fp)) * u_std
            equiv = float(torch.sqrt((eq_diff * eq_diff).mean()).item())

            if seed == seeds[0]:
                ri = ds["rollout_init"]
                m_r = m_b.unsqueeze(0).expand(2, nb).to(dtype=torch.float32)
                I_r = I_b.unsqueeze(0).expand(2, nb, 3, 3).to(dtype=torch.float32)
                rm = rollout_rigid_bodies(
                    lambda pi, Ri, mod=model, Ir=I_r, s=u_std: (
                        (lambda u_v, f_v, t_v: (u_v * s, f_v * s, t_v * s))(*mod(pi, Ri, Ir, create_graph=False))
                    ),
                    m_r, I_r,
                    ri["p0"].to(device=device, dtype=torch.float32),
                    ri["P0"].to(device=device, dtype=torch.float32),
                    ri["R0"].to(device=device, dtype=torch.float32),
                    ri["pi0"].to(device=device, dtype=torch.float32),
                    n_steps=int(sys_cfg["rollout_steps"]),
                    dt=float(sys_cfg["rollout_dt"]),
                    sample_every=50,
                )
                roll_metrics = {k: v for k, v in rm.items() if isinstance(v, float)}

            per_seed.append(
                {
                    "seed": seed, "train_time_s": elapsed,
                    "u_mae": u_mae, "f_mae": f_mae, "t_mae": t_mae,
                    "good_f_mae": good_f, "good_t_mae": good_t, "equiv_rmse": equiv,
                }
            )

        def _ms(col: str) -> tuple[float, float]:
            vals = [x[col] for x in per_seed]
            return float(statistics.mean(vals)), float(statistics.stdev(vals) if len(vals) > 1 else 0.0)

        um, us = _ms("u_mae")
        fm, fs = _ms("f_mae")
        tm_, ts = _ms("t_mae")
        gfm, gfs = _ms("good_f_mae")
        gtm, gts = _ms("good_t_mae")
        eqm, _ = _ms("equiv_rmse")
        ttm, _ = _ms("train_time_s")
        rows.append(
            {
                "model_key": key, "display_name": spec["display_name"],
                "params": n_params, "train_time_s_mean": ttm,
                "single_step_saved_mb": saved_mb, "single_step_alloc_mb": alloc_mb,
                "u_mae_mean": um, "u_mae_std": us,
                "f_mae_mean": fm, "f_mae_std": fs,
                "t_mae_mean": tm_, "t_mae_std": ts,
                "good_f_mae_mean": gfm, "good_f_mae_std": gfs,
                "good_t_mae_mean": gtm, "good_t_mae_std": gts,
                "equiv_rmse_mean": eqm,
                **roll_metrics,
                "per_seed": per_seed,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=_BENCH_DIR / "config.json")
    parser.add_argument("--out-dir", type=Path, default=_BENCH_DIR / "results")
    parser.add_argument("--invariants-only", action="store_true")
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
        json.dumps({"environment": env, **audit}, indent=2),
        encoding="utf-8",
    )
    (args.out_dir / "INVARIANTS.md").write_text(
        format_audit_markdown("Brauer Rigid-Body Robotics v1 — float64 Invariant & Lie-FD Audit", audit["reports"]),
        encoding="utf-8",
    )
    print(f"Robotics float64 audit: all_passed={audit['all_passed']} (device={device})")
    if args.invariants_only:
        from render_tables import render_from_dir

        (args.out_dir / "TABLES.md").write_text(render_from_dir(args.out_dir), encoding="utf-8")
        return

    systems_out = {}
    for sys_cfg in cfg["systems"]:
        print(f"Running system {sys_cfg['name']} (N={sys_cfg['n_bodies']}) ...")
        systems_out[sys_cfg["name"]] = _train_and_eval_system(sys_cfg, cfg, device)

    summary = {
        "benchmark_id": cfg["benchmark_id"],
        "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
        "environment": env,
        "systems": systems_out,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    from render_tables import render_from_dir

    (args.out_dir / "TABLES.md").write_text(render_from_dir(args.out_dir), encoding="utf-8")
    print(f"Wrote summary.json and TABLES.md to {args.out_dir}")


if __name__ == "__main__":
    main()
