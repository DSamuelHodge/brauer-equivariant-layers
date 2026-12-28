"""Tests for Periodic Materials Benchmark v1 (Stillinger-Weber Si & triclinic PBC)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent.parent
_BENCH_DIR = _ROOT / "benchmarks" / "periodic_v1"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from brauer_equivariant import BrauerPeriodicCrystalPotential, audit_periodic_crystal
from stillinger_weber import (
    SI_A0,
    diamond_silicon_unit_cell,
    stillinger_weber_efs,
)


def _load_local_render_from_dir():
    spec = importlib.util.spec_from_file_location("periodic_render_tables", _BENCH_DIR / "render_tables.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.render_from_dir


def test_stillinger_weber_diamond_silicon_equilibrium() -> None:
    R0, L0, _z = diamond_silicon_unit_cell(a0=SI_A0, dtype=torch.float64)
    E, F, S = stillinger_weber_efs(R0.unsqueeze(0), L0.unsqueeze(0))
    e_per_atom = (E / 8.0).item()
    # Classic SW (1985) diamond Si cohesive energy is -4.336 eV/atom with zero force by symmetry
    assert abs(e_per_atom - (-4.336)) < 0.01
    assert float(F.abs().max().item()) < 1e-12
    # Stress is isotropic and near zero at equilibrium lattice constant
    assert float((S - S.transpose(-1, -2)).abs().max().item()) < 1e-12
    off_diag = S[0] - torch.diag(torch.diagonal(S[0]))
    assert float(off_diag.abs().max().item()) < 1e-12


def test_periodic_crystal_full_float64_audit() -> None:
    cfg = json.loads((_BENCH_DIR / "config.json").read_text(encoding="utf-8"))
    R0, L0, z = diamond_silicon_unit_cell(dtype=torch.float64)
    # Non-trivial triclinic deformation + displacement
    deform = torch.tensor([[1.03, 0.02, -0.01], [0.02, 0.98, 0.025], [-0.01, 0.025, 1.01]], dtype=torch.float64)
    L_b = (L0 @ deform).unsqueeze(0)
    torch.manual_seed(5)
    frac0 = torch.matmul(R0, torch.linalg.inv(L0))
    R_b = torch.matmul(frac0, L_b[0]).unsqueeze(0) + torch.randn((1, 8, 3), dtype=torch.float64) * 0.1
    perm = torch.tensor([1, 0, 3, 2, 5, 4, 7, 6], dtype=torch.long)

    spec = cfg["models"]["brauer_periodic_poly_asinh"]["kwargs"]
    rep = audit_periodic_crystal(
        lambda zz: BrauerPeriodicCrystalPotential(zz, **spec),
        R_b,
        L_b,
        z,
        perm=perm,
        expect_chiral=False,
        tolerances=cfg["invariant_tolerances_float64"],
    )
    assert rep["passed"] is True, rep


def test_periodic_v1_schema_and_renderer(tmp_path: Path) -> None:
    cfg = json.loads((_BENCH_DIR / "config.json").read_text(encoding="utf-8"))
    assert cfg["benchmark_id"] == "brauer-periodic-v1"
    assert cfg["dataset_classification"] == "empirical_interatomic_potential_not_dft"
    (tmp_path / "invariants_and_parity.json").write_text(
        json.dumps({"reports": {"BrauerPeriodic": {"passed": True, "architectural_guarantees": [], "numerically_verified": []}}}),
        encoding="utf-8",
    )
    md = _load_local_render_from_dir()(tmp_path)
    assert "Brauer Periodic Materials Benchmark v1" in md
    assert "`PASS`" in md
