# CUDA `v3b` → `v4` Optimization Roadmap & Implementation Status (`BrauerAlgSympGNN`)

Baseline merged in PR #12 (`main` at `9537b4b`, verified live on NVIDIA L4, `D=64`, `B=6`, `N=16`, `dt=0.02`, `max_iters=12`, `float64`):

| Variant | `ms/step` | 10,000 steps | Parity vs `autograd` | vs `WindowSympGNN` (`0.904 ms`) |
|---|---:|---:|---:|---:|
| `BrauerAlg (full)` `v3b` | `0.704` | `7.0 s` | `3.11e-14` | **1.28× faster** |
| `BrauerAlg (trace_r2)` `v3b` | `0.587` | `5.9 s` | `9.77e-15` | **1.54× faster** |

## Implemented in PR #13 (`examples/baselines/sp4_alg_cuda.py`)

1. **Zero-loop `BrauerAlgSympGNN.fast_energy` bugfix (`examples/baselines/hybrids.py`):**
   - Fixed `_fast_sp22_ok` from 1-indexed `((1, 2), (3, 4))` to 0-indexed `((0, 1), (2, 3))` so both `fast_energy` and `make_sp4_alg_analytic_rhs` actually engage instead of silently falling back to `energy`.
   - Added hard regression assertion in `tests/test_sp_crown.py` (passes `1e-12` parity with nonzero `bias_weight`).

2. **Single-kernel persistent cooperative-grid midpoint (`v4_coop`):**
   - `sp4_alg_midpoint_v4_coop` uses `cooperative_groups::this_grid().sync()` to collapse all `28` sequential launches (`14 × (site + gather_update)`) into **1 cooperative kernel launch** per step.
   - Keeps `z`, `mid`, `gx0`, and `gx1` (~24 KB for `B=6, N=16`) L2-resident across all iterations.
   - Runtime checks `cudaDevAttrCooperativeLaunch` and `cudaOccupancyMaxActiveBlocksPerMultiprocessor` before launching; falls back cleanly to `v4_noncoop` or `v3b`.

3. **Block-local `__shared__` packed weight cache (`Sp4WeightsT`, CUDA-Graph safe):**
   - All `921` FP64 parameters of `BrauerAlg (full)` (`7.2 KB` in `Sp4WeightsT`) are loaded cooperatively across all 32 lanes **once** per midpoint step into `__shared__` memory — zero global constant-memory races and zero repeated L1/L2 pointer chasing across iterations.

4. **Templated exact-width MLP & window unrolling (`v4_noncoop` and `v4_coop`):**
   - Specializes `<USE_I4, W_SZ=4, G_IN in {2,4}, G_H=8, S_IN in {5,8}, S_H=24>` with `#pragma unroll`, exact-size register arrays (`gh1[8]`, `inv_vec[5|8]`), and modulo-free ring index wraparound (`if (idx_r >= N) idx_r -= N`).
   - Parallelizes `sp4_gather_omega_update_v4_inline` across 4 lanes (`c in 0..3`) with `__syncwarp(MASK4)` to prevent any WAR hazard when `out_mid == z_eval`.

5. **3rd-order quadratic Lagrange midpoint predictor (`make_sp4_cuda_predictor_step`):**
   - Computes `mid_n^(0) = (15 z_n - 10 z_{n-1} + 3 z_{n-2}) / 8` (exact on quadratics, zero extra RHS calls), skipping both the Euler and first correction stages in `sp4_alg_midpoint_v4_coop` (`use_mid_init=true`).

6. **Profiling & verification hooks:**
   - `BRAUER_CUDA_PTXAS=1` enables `--ptxas-options=-v` register/spill reporting.
   - `benchmark_sp4_cuda_kernels` and `examples/bench_sp_crown.py --cuda-kernel {auto,v3b,v4_noncoop,v4_coop} --compare-cuda-kernels` compare `v3b`, `v4_noncoop`, and `v4_coop` under identical hardware and the hard `1e-11` runtime parity gate against `autograd.grad`.

## Pending Live GPU Verification

Local environment is CPU-only (`PyTorch 2.16.0+cpu`), so `v4_noncoop` / `v4_coop` compilation, `ptxas -v` register counts, CUDA-Graph capture compatibility, and `ms/step` speedups over `v3b` (`0.704 / 0.587 ms/step` on L4) must be measured live on CUDA (Colab L4/A100/T4) before citing new GPU latency numbers:

```bash
pip install -q ninja
BRAUER_CUDA_PTXAS=1 python examples/bench_sp_crown.py --profile l4 --seeds 0 --steps 1000 --compare-cuda-kernels
```
