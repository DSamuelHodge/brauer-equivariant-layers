"""Deterministic Markdown table renderer for Brauer Periodic Materials Benchmark v1."""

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
    lines: list[str] = ["# Brauer Periodic Materials Benchmark v1 — Tables", ""]

    if sum_path.exists():
        data = json.loads(sum_path.read_text(encoding="utf-8"))
        env = data.get("environment", {})
        lines.append(f"- **Dataset:** {data.get('dataset_source', 'unknown')}")
        lines.append(
            f"- **Device:** `{env.get('device', 'unknown')}` | PyTorch `{env.get('torch', 'unknown')}` | "
            f"commit `{env.get('git', {}).get('short_commit', 'unknown')}`"
        )
        lines.append("")
        lines.append("## Headline Results (mean ± sample std across seeds)")
        lines.append("")
        lines.append(
            "| Model | Params | Time (s) | Saved MB | Alloc MB | E-MAE (eV/atom) | F-MAE (eV/A) | "
            "Stress-MAE (eV/A³) | gOOD F | Shear/GL₃(Z) F | 2×2×2 Sup F | F EquivRMSE |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in data.get("models", []):
            sup = f"{row['sup_f_mae_mean']:.4f}±{row['sup_f_mae_std']:.4f}" if row.get("sup_f_mae_mean") is not None else "N/A"
            lines.append(
                f"| {row['display_name']} | {row['params']} | {row['train_time_s_mean']:.2f} | "
                f"{row['single_step_saved_mb']:.2f} | {row['single_step_alloc_mb']:.2f} | "
                f"{row['e_mae_mean']:.4f}±{row['e_mae_std']:.4f} | "
                f"{row['f_mae_mean']:.4f}±{row['f_mae_std']:.4f} | "
                f"{row['s_mae_mean']:.4f}±{row['s_mae_std']:.4f} | "
                f"{row['good_f_mae_mean']:.4f}±{row['good_f_mae_std']:.4f} | "
                f"{row['shear_f_mae_mean']:.4f}±{row['shear_f_mae_std']:.4f} | "
                f"{sup} | {row['equiv_rmse_mean']:.2e} |"
            )
        lines.append("")

    if inv_path.exists():
        inv_data = json.loads(inv_path.read_text(encoding="utf-8"))
        lines.append(format_audit_markdown("float64 Invariant & FD Audit", inv_data["reports"]))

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
