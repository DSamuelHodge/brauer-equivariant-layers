# Brauer Rigid-Body Robotics Benchmark v1

Reproducible multi-rigid-body validation suite built on the **shared `BrauerCartesianInteraction` + `BrauerInvariantReadout` core** (`brauer_equivariant/physical.py`), using full SPD inertia tensors $I_i^b \in \mathrm{Sym}^+(3)$, chiral proper $SO(3)$ invariants, left-trivialized Lie-group torques (`energy_force_torque`), and 2,000-step `LiePoissonSplittingIntegrator` rollouts.

## Quick Start

```powershell
# Exact float64 SE(3), chirality, gravity subgroup, Lie-FD & 2,000-step rollout audit:
python benchmarks/robotics_v1/run_benchmark.py --invariants-only

# Full frozen 3-seed benchmark (N=4 and N=6; optional e3nn-Gate if installed):
python benchmarks/robotics_v1/run_benchmark.py

# Verify TABLES.md matches JSON artifacts byte-for-byte:
python benchmarks/robotics_v1/render_tables.py --check
```
