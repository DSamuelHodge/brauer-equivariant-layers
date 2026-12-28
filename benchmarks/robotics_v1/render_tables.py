"""Deterministic Markdown table renderer for Brauer Rigid-Body Robotics Benchmark v1."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from brauer_equivariant.audit import format_audit_markdown


def render_from_dir(results_dir: Path) -> str:
    inv_path = results_dir / "invariants_and_parity.json"
    sum_path = results_dir / "summary.json"
    lines: list[str] = ["# Brauer Rigid-Body Robotics Benchmark v1 — Tables", ""]

    if sum_path.exists():
        data = json.loads(sum_path.read_text(encoding="utf-8"))
        env = data.get("environment", {})
        lines.append(
            f"- **Device:** `{env.get('device', 'unknown')}` | PyTorch `{env.get('torch', 'unknown')}` | "
            f"commit `{env.get('git', {}).get('short_commit', 'unknown')}`"
        )
        lines.append("")
        for sys_name, rows in data.get("systems", {}).items():
            lines.append(f"## System: `{sys_name}` (2,000-step Lie–Poisson Rollout)")
            lines.append("")
            lines.append(
                "| Model | Params | Time (s) | Saved MB | Alloc MB | U-MAE | F-MAE | Tau-MAE | "
                "gOOD F | gOOD Tau | F EquivRMSE | Max E-Drift | L-Drift | Casimir Exc | SO(3) Err |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for row in rows:
                lines.append(
                    f"| {row['display_name']} | {row['params']} | {row['train_time_s_mean']:.2f} | "
                    f"{row['single_step_saved_mb']:.2f} | {row['single_step_alloc_mb']:.2f} | "
                    f"{row['u_mae_mean']:.4f}±{row['u_mae_std']:.4f} | "
                    f"{row['f_mae_mean']:.4f}±{row['f_mae_std']:.4f} | "
                    f"{row['t_mae_mean']:.4f}±{row['t_mae_std']:.4f} | "
                    f"{row['good_f_mae_mean']:.4f}±{row['good_f_mae_std']:.4f} | "
                    f"{row['good_t_mae_mean']:.4f}±{row['good_t_mae_std']:.4f} | "
                    f"{row['equiv_rmse_mean']:.2e} | "
                    f"{row['max_rel_e_drift']:.2e} | {row['max_l_drift']:.2e} | "
                    f"{row['max_casimir_drift']:.2e} | {row['max_so3_orth_err']:.2e} |"
                )
            lines.append("")

    if inv_path.exists():
        inv_data = json.loads(inv_path.read_text(encoding="utf-8"))
        if "reference_rollout_float64" in inv_data:
            rr = inv_data["reference_rollout_float64"]
            lines.append("## Ground-Truth `float64` 2,000-Step Lie–Poisson Conservation")
            lines.append("")
            lines.append("| System | Max Rel E-Drift | Linear P-Drift | Spatial L-Drift | Free-Rotor Casimir | SO(3) Orth Err | Det Err |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for k, v in rr.items():
                lines.append(
                    f"| `{k}` | `{v['max_rel_e_drift']:.2e}` | `{v['max_p_drift']:.2e}` | "
                    f"`{v['max_l_drift']:.2e}` | `{v.get('free_rotor_casimir_drift', v['max_casimir_drift']):.2e}` | "
                    f"`{v['max_so3_orth_err']:.2e}` | `{v['max_so3_det_err']:.2e}` |"
                )
            lines.append("")
        lines.append(format_audit_markdown("float64 Invariant & Lie-FD Audit", inv_data["reports"]))

    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    out = render_from_dir(args.results_dir)
    target = args.results_dir / "TABLES.md"
    if args.check:
        if not target.exists():
            raise SystemExit(f"Missing {target}")
        cur = target.read_text(encoding="utf-8").replace("\r\n", "\n")
        if cur != out:
            raise SystemExit(f"{target} does not match rendered output")
        print(f"OK: {target} matches rendered output.")
    else:
        target.write_text(out, encoding="utf-8")
        print(f"Wrote {target}")


if __name__ == "__main__":
    main()
