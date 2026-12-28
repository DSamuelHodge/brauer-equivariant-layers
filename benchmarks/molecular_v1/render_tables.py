"""Render exact Markdown tables from Brauer Molecular Benchmark v1 JSON results.

Never hand-type numbers: run this script after ``run_benchmark.py`` to regenerate
the environment, invariant/parity, headline 4-molecule, per-seed, and ablation tables.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _render_invariants_table(inv_payload: dict[str, Any]) -> str:
    rep = inv_payload["report"]
    env = inv_payload["environment"]
    lines = [
        "### Numerically Verified Invariants & Reference Gradient Parity (`float64`)",
        "",
        f"- Device: `{env['device']}` | PyTorch: `{env['torch']}` | NumPy: `{env['numpy']}` | Python: `{env['python']}` | Commit: `{env['git']['short_commit']}` | `all_passed={rep['all_passed']}`",
        "",
        "| Variant | `SO(3)` F | `O(3)` E | `T(3)` F | `S_N` F | `sum F` | `sum r x F` | FD F | Parity E | Parity F | Parity pGrad | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for label, entry in rep["variants"].items():
        iv = entry["invariants"]
        par = entry["parity_vs_reference"]
        par_e = f"{par['energy_err']:.2e}" if par else "—"
        par_f = f"{par['force_err']:.2e}" if par else "—"
        par_g = f"{par['param_grad_err']:.2e}" if par else "—"
        ok = iv["passed"] and (par["passed"] if par else True)
        lines.append(
            f"| `{label}` | `{iv['so3_f']:.2e}` | `{iv['o3_e']:.2e}` | `{iv['t3_f']:.2e}` | `{iv['sn_f']:.2e}` "
            f"| `{iv['sum_f']:.2e}` | `{iv['sum_tau']:.2e}` | `{iv['central_fd_f']:.2e}` "
            f"| `{par_e}` | `{par_f}` | `{par_g}` | {'PASS' if ok else 'FAIL'} |"
        )
    return "\n".join(lines)


def _render_headline_table(summary: dict[str, Any]) -> str:
    lines = [
        "### Matched Multi-Seed Benchmark Results",
        "",
        "| Molecule | Model | Params | Time/seed | Saved MB | Peak Alloc MB | E-MAE | F-MAE | gOOD F-MAE | `EquivRMSE` | Tail `‖g‖` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mol, rows in summary.get("molecules", {}).items():
        for r in rows:
            lines.append(
                f"| `{mol}` | `{r['display_name']}` | `{r['params']}` | `{r['train_time_s_mean']:.2f} s` "
                f"| `{r['single_step_saved_mb']:.2f}` | `{r['single_step_alloc_mb']:.2f}` "
                f"| `{r['e_mae_mean']:.3f} ± {r['e_mae_std']:.3f}` | `{r['f_mae_mean']:.3f} ± {r['f_mae_std']:.3f}` "
                f"| `{r['good_f_mae_mean']:.3f} ± {r['good_f_mae_std']:.3f}` | `{r['equiv_rmse_mean']:.2e}` "
                f"| `{r['tail_grad_norm_mean']:.1f}` |"
            )
    return "\n".join(lines)


def _render_per_seed_table(summary: dict[str, Any]) -> str:
    lines = [
        "### Per-Seed Metrics",
        "",
        "| Molecule | Model | Seed | Time (s) | E-MAE | F-MAE | gOOD F-MAE | `EquivRMSE` | Tail `‖g‖` | CG captures/replays/eager |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mol, rows in summary.get("molecules", {}).items():
        for r in rows:
            for ps in r["per_seed"]:
                lines.append(
                    f"| `{mol}` | `{r['display_name']}` | `{ps['seed']}` | `{ps['train_time_s']:.2f}` "
                    f"| `{ps['e_mae']:.4f}` | `{ps['f_mae']:.4f}` | `{ps['good_f_mae']:.4f}` "
                    f"| `{ps['equiv_rmse']:.2e}` | `{ps['tail_grad_norm']:.1f}` "
                    f"| `{ps['n_captures']}/{ps['n_replays']}/{ps['n_eager_steps']}` |"
                )
    return "\n".join(lines)


def _render_ablation_table(summary: dict[str, Any]) -> str:
    ab = summary.get("ablation", {})
    if not ab:
        return ""
    lines = [
        "### Controlled `2 x 2` Ablation (`cutoff_type x edge_asinh`)",
        "",
        "| Molecule | Configuration | Time/seed | E-MAE | F-MAE | gOOD F-MAE | `EquivRMSE` | Tail `‖g‖` |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mol, rows in ab.items():
        for r in rows:
            lines.append(
                f"| `{mol}` | `{r['display_name']}` | `{r['train_time_s_mean']:.2f} s` "
                f"| `{r['e_mae_mean']:.3f} ± {r['e_mae_std']:.3f}` | `{r['f_mae_mean']:.3f} ± {r['f_mae_std']:.3f}` "
                f"| `{r['good_f_mae_mean']:.3f} ± {r['good_f_mae_std']:.3f}` | `{r['equiv_rmse_mean']:.2e}` "
                f"| `{r['tail_grad_norm_mean']:.1f}` |"
            )
    return "\n".join(lines)


def render_from_dir(results_dir: Path) -> str:
    sections: list[str] = []
    inv_path = results_dir / "invariants_and_parity.json"
    if not inv_path.exists():
        inv_path = results_dir / "invariants_and_parity_cpu.json"
    if inv_path.exists():
        sections.append(_render_invariants_table(json.loads(inv_path.read_text(encoding="utf-8"))))

    summary_path = results_dir / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        sections.append(_render_headline_table(summary))
        sections.append(_render_per_seed_table(summary))
        ab = _render_ablation_table(summary)
        if ab:
            sections.append(ab)
    return "\n\n".join(sections) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Markdown tables from benchmark v1 JSON outputs.")
    ap.add_argument("--results-dir", type=str, default=str(Path(__file__).resolve().parent / "results"))
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    md = render_from_dir(Path(args.results_dir))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(f"Wrote Markdown tables to {out_path}")
    else:
        print(md)


if __name__ == "__main__":
    main()
