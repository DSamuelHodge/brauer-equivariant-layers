# Brauer Periodic Materials Benchmark v1

Reproducible periodic-crystal validation suite built on the **shared `BrauerCartesianInteraction` + `BrauerInvariantReadout` core** (`brauer_equivariant/physical.py`), using full triclinic periodic geometry (`periodic_radius_graph`) and exact symmetric Cauchy/virial stress (`energy_force_stress`).

> **Scope:** The default frozen dataset is **Stillinger–Weber (1985) Silicon** (`Si`, `Z=14`), an **empirical interatomic potential**, **not** DFT. No external datasets are downloaded automatically.

## Quick Start

```powershell
# Exact float64 invariant, GL_3(Z), wrapping, supercell & FD audit (offline):
python benchmarks/periodic_v1/run_benchmark.py --invariants-only

# Full frozen 3-seed benchmark (CPU or CUDA; includes optional e3nn-Gate if installed):
python benchmarks/periodic_v1/run_benchmark.py --save-predictions

# Optional user-supplied crystal .npz (no auto-download):
python benchmarks/periodic_v1/run_benchmark.py --data-npz path/to/crystals.npz

# Verify TABLES.md matches JSON artifacts byte-for-byte:
python benchmarks/periodic_v1/render_tables.py --check
```
