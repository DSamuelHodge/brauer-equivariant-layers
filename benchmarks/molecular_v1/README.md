# Brauer Molecular Benchmark v1

Frozen, reproducibility-focused release for the four-molecule, three-seed MD17 energy+force benchmark introduced in Stage 3 (`TECHNICAL_NOTE.md` §6.12, baseline commit `04aa19d`).

## Contents

| File | Purpose |
|---|---|
| [`config.json`](config.json) | Frozen configuration: datasets, split seed, preprocessing, model hyperparameters, training schedule, tolerances, and methodology |
| [`METHODOLOGY.md`](METHODOLOGY.md) | Architectural guarantees vs numerically verified properties, `poly C² + asinh=True` default guidance, `CUDAGraphForceTrainer` `.grad` buffer constraint, memory & timing methodology |
| [`run_benchmark.py`](run_benchmark.py) | Clean-checkout runner writing environment, invariant/parity JSON, split indices + `.npz` SHA-256, per-seed metrics, and optional compressed test-set predictions |
| [`render_tables.py`](render_tables.py) | Deterministic Markdown table generator reading directly from `results/` JSON files |
| [`results/invariants_and_parity_cpu.json`](results/invariants_and_parity_cpu.json) | Verified CPU `float64` invariant & gradient-parity audit produced directly by `run_benchmark.py --invariants-only` |
| [`results/stage3_robustness_t4.json`](results/stage3_robustness_t4.json) | Verified Tesla T4 (`PyTorch 2.14.1+cu130`) neighbor-list & CUDA Graph robustness output (Suites 3 & 4) |

## Reproduce from a Clean Checkout

```bash
git clone https://github.com/DSamuelHodge/brauer-equivariant-layers.git
cd brauer-equivariant-layers
pip install -e ".[dev]"

# 1. Fast CPU mathematical invariant & gradient-parity audit (no dataset download)
python benchmarks/molecular_v1/run_benchmark.py --invariants-only

# 2. Full frozen 4-molecule, 3-seed benchmark + per-seed predictions (Tesla T4 recommended;
#    install `e3nn` to include the matched e3nn-Gate baseline)
python benchmarks/molecular_v1/run_benchmark.py --save-predictions

# 3. Optional: include the 36-run 2x2 ablation (cutoff_type x edge_asinh)
python benchmarks/molecular_v1/run_benchmark.py --include-ablation --save-predictions

# 4. Regenerate exact Markdown tables from JSON artifacts
python benchmarks/molecular_v1/render_tables.py --results-dir benchmarks/molecular_v1/results --out benchmarks/molecular_v1/results/TABLES.md
```

## Artifact Status

- **Verified & committed here:** Frozen `config.json`, `METHODOLOGY.md`, reproducible scripts (`run_benchmark.py`, `render_tables.py`), CPU `float64` invariant & gradient-parity JSON (`results/invariants_and_parity_cpu.json`), and Tesla T4 Suite 3/4 robustness output (`results/stage3_robustness_t4.json`).
- **Reference aggregate T4 results:** Reported in [`TECHNICAL_NOTE.md` §6.12](../../TECHNICAL_NOTE.md) (Tesla T4, PyTorch `2.14.1+cu130`, `e3nn 0.6.0`).
- **Per-seed T4 prediction archives (`results/predictions/*.npz`) and per-seed metric JSONs (`results/metrics/*.json`):** Generated directly by running step 2 above on a CUDA host (intentionally **not** fabricated or backfilled from aggregate tables).
