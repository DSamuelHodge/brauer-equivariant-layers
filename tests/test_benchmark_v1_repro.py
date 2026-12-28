"""Reproducibility & schema integrity tests for Brauer Molecular Benchmark v1."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent.parent
_BENCH_DIR = _ROOT / "benchmarks" / "molecular_v1"
if str(_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(_ROOT / "examples"))
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from bench_molecular_o3 import BrauerAlgMD17EnergyForce
from render_tables import render_from_dir
from run_benchmark import run_invariants_and_parity


def test_benchmark_v1_config_and_default_model_match() -> None:
    cfg = json.loads((_BENCH_DIR / "config.json").read_text(encoding="utf-8"))
    assert cfg["benchmark_id"] == "brauer-molecular-v1"
    assert list(cfg["datasets"].keys()) == ["ethanol", "uracil", "salicylic", "aspirin"]
    assert cfg["split"]["n_train"] == 1000
    assert cfg["split"]["n_test"] == 200
    assert cfg["split"]["split_seed"] == 2026
    assert cfg["training"]["epochs"] == 60
    assert cfg["training"]["batch_size"] == 64
    assert cfg["training"]["seeds"] == [0, 1, 2]

    rec = cfg["recommended_default"]
    assert rec["readout"] == "undirected_edge"
    assert rec["cutoff_type"] == "polynomial"
    assert rec["edge_asinh"] is True

    spec = cfg["models"]["brauer_alg_1h_undir_poly_asinh"]
    z = torch.tensor([6, 6, 8, 1, 1, 1, 1, 1, 1], dtype=torch.long)
    model = BrauerAlgMD17EnergyForce(z, **spec["kwargs"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_params == spec["expected_params"] == 10240


def test_benchmark_v1_invariants_and_table_renderer(tmp_path: Path) -> None:
    cfg = json.loads((_BENCH_DIR / "config.json").read_text(encoding="utf-8"))
    rep = run_invariants_and_parity(cfg, torch.device("cpu"))
    assert rep["all_passed"] is True
    assert len(rep["architectural_guarantees"]) >= 4

    inv_file = tmp_path / "invariants_and_parity.json"
    inv_file.write_text(
        json.dumps(
            {
                "environment": {
                    "device": "cpu",
                    "torch": torch.__version__,
                    "numpy": "test",
                    "python": "test",
                    "git": {"short_commit": "test"},
                },
                "report": rep,
            }
        ),
        encoding="utf-8",
    )
    summary_file = tmp_path / "summary.json"
    summary_file.write_text(
        json.dumps(
            {
                "molecules": {
                    "ethanol": [
                        {
                            "display_name": "BrauerAlg 1h-undir (poly C2, asinh)",
                            "params": 10240,
                            "train_time_s_mean": 14.0,
                            "single_step_saved_mb": 23.29,
                            "single_step_alloc_mb": 42.14,
                            "e_mae_mean": 0.921,
                            "e_mae_std": 0.181,
                            "f_mae_mean": 2.337,
                            "f_mae_std": 0.265,
                            "good_f_mae_mean": 2.317,
                            "good_f_mae_std": 0.264,
                            "equiv_rmse_mean": 5.23e-5,
                            "tail_grad_norm_mean": 98.8,
                            "per_seed": [
                                {
                                    "seed": 0,
                                    "train_time_s": 14.0,
                                    "e_mae": 0.921,
                                    "f_mae": 2.337,
                                    "good_f_mae": 2.317,
                                    "equiv_rmse": 5.23e-5,
                                    "tail_grad_norm": 98.8,
                                    "n_captures": 1,
                                    "n_replays": 900,
                                    "n_eager_steps": 60,
                                }
                            ],
                        }
                    ]
                },
                "ablation": {},
            }
        ),
        encoding="utf-8",
    )
    md = render_from_dir(tmp_path)
    assert "Numerically Verified Invariants" in md
    assert "Matched Multi-Seed Benchmark Results" in md
    assert "Per-Seed Metrics" in md
    assert "PASS" in md
