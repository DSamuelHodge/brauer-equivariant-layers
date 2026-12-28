"""Tests for Rigid-Body Robotics Benchmark v1 (SE(3), chiral SO(3), Lie-Poisson)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent.parent
_BENCH_DIR = _ROOT / "benchmarks" / "robotics_v1"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from brauer_equivariant import (
    BrauerRigidBodyPotential,
    audit_rigid_body,
    energy_force_torque,
    sample_group_element,
)
from rigid_body_sim import (
    coupled_rigid_body_energy,
    generate_rigid_body_dataset,
    make_full_spd_inertias,
    rollout_rigid_bodies,
)


def _load_local_render_from_dir():
    spec = importlib.util.spec_from_file_location("robotics_render_tables", _BENCH_DIR / "render_tables.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.render_from_dir


def test_rigid_body_se3_chiral_and_gravity_subgroup_audit() -> None:
    cfg = json.loads((_BENCH_DIR / "config.json").read_text(encoding="utf-8"))
    tols = cfg["invariant_tolerances_float64"]
    gen = torch.Generator().manual_seed(51)
    torch.manual_seed(53)
    p = torch.randn((2, 4, 3), dtype=torch.float64) * 1.4
    R = torch.stack(
        [
            torch.stack([sample_group_element("SO", 3, generator=gen, dtype=torch.float64) for _ in range(4)])
            for _ in range(2)
        ]
    )
    _m, I_id = make_full_spd_inertias(4, seed=7, identical=True, dtype=torch.float64)
    I_b = I_id.unsqueeze(0).expand(2, 4, 3, 3).clone()
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)

    spec = cfg["models"]["brauer_rigid_body_so3"]["kwargs"]
    rep_free = audit_rigid_body(
        BrauerRigidBodyPotential(**spec), p, R, I_b, perm=perm, expect_chiral=True, tolerances=tols
    )
    assert rep_free["passed"] is True, rep_free

    g_vec = torch.tensor([[0.0, 0.0, -0.5], [0.0, 0.0, -0.5]], dtype=torch.float64)
    rep_grav = audit_rigid_body(
        BrauerRigidBodyPotential(**spec, with_gravity=True),
        p, R, I_b, gravity=g_vec, perm=perm, expect_chiral=True, tolerances=tols,
    )
    assert rep_grav["passed"] is True, rep_grav


def test_lie_poisson_splitting_conservation_full_spd() -> None:
    for nb in (4, 6):
        ds = generate_rigid_body_dataset(nb, n_train=4, n_test=2, split_seed=2026)
        ri = ds["rollout_init"]
        m_b = ds["masses"].unsqueeze(0).expand(2, nb)
        I_b = ds["I_body"].unsqueeze(0).expand(2, nb, 3, 3)
        # Verify inertia tensors are genuinely non-diagonal SPD
        off = I_b - torch.diag_embed(torch.diagonal(I_b, dim1=-2, dim2=-1))
        assert float(off.abs().max().item()) > 1e-2

        out = rollout_rigid_bodies(
            lambda pi, Ri: energy_force_torque(lambda x, y: coupled_rigid_body_energy(x, y, I_b, masses=m_b), pi, Ri),
            m_b, I_b, ri["p0"], ri["P0"], ri["R0"], ri["pi0"],
            n_steps=400, dt=0.01, sample_every=40,
        )
        assert out["max_rel_e_drift"] < 1e-2
        assert out["max_p_drift"] < 1e-12
        assert out["max_l_drift"] < 1e-12
        assert out["max_so3_orth_err"] < 1e-12
        assert out["max_so3_det_err"] < 1e-12

        # Free asymmetric rigid-body motion (tau=0): individual body Casimir ||pi_i||^2 IS exact
        free_out = rollout_rigid_bodies(
            lambda pi, Ri: (torch.zeros(pi.shape[0], dtype=pi.dtype), torch.zeros_like(pi), torch.zeros_like(pi)),
            m_b, I_b, ri["p0"], ri["P0"], ri["R0"], ri["pi0"],
            n_steps=400, dt=0.01, sample_every=40,
        )
        assert free_out["max_casimir_drift"] < 1e-12
        assert free_out["max_l_drift"] < 1e-12


def test_robotics_v1_schema_and_renderer(tmp_path: Path) -> None:
    cfg = json.loads((_BENCH_DIR / "config.json").read_text(encoding="utf-8"))
    assert cfg["benchmark_id"] == "brauer-robotics-v1"
    assert [s["n_bodies"] for s in cfg["systems"]] == [4, 6]
    assert all(s["rollout_steps"] == 2000 for s in cfg["systems"])
    (tmp_path / "invariants_and_parity.json").write_text(
        json.dumps({"reports": {"BrauerRigidBody": {"passed": True, "architectural_guarantees": [], "numerically_verified": []}}}),
        encoding="utf-8",
    )
    md = _load_local_render_from_dir()(tmp_path)
    assert "Brauer Rigid-Body Robotics Benchmark v1" in md
    assert "`PASS`" in md
