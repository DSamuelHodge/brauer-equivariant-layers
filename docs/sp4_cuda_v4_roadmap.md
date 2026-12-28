# CUDA `v3b` → `v4` Optimization Roadmap & Verified Results (`BrauerAlgSympGNN`)

Baseline merged in PR #12 (`main` at `9537b4b`, verified live on NVIDIA L4, `D=64`, `B=6`, `N=16`, `dt=0.02`, `max_iters=12`, `float64`):

| Variant | L4 `ms/step` | 10,000 steps | Parity vs `autograd` | vs `WindowSympGNN` (`0.904 ms`) |
|---|---:|---:|---:|---:|
| `BrauerAlg (full)` `v3b` | `0.704` | `7.0 s` | `3.11e-14` | **1.28× faster** |
| `BrauerAlg (trace_r2)` `v3b` | `0.587` | `5.9 s` | `9.77e-15` | **1.54× faster** |

## Implemented in PR #13

1. **Zero-loop `BrauerAlgSympGNN.fast_energy` bugfix (`examples/baselines/hybrids.py`):**
   - Fixed `_fast_sp22_ok` from 1-indexed `((1, 2), (3, 4))` to 0-indexed `((0, 1), (2, 3))` so both `fast_energy` and `make_sp4_alg_analytic_rhs` engage cleanly.
   - Regression assertion added in `tests/test_sp_crown.py` (passes `1e-12` parity with nonzero `bias_weight`).
2. **Block-local `__shared__` packed weight cache (`Sp4WeightsT`, CUDA-Graph safe):**
   - All `921` FP64 parameters (`7,344 B` for `full`, `6,640 B` for `trace_r2`) loaded cooperatively once per midpoint step into `__shared__`.
3. **Templated exact-width MLP & window unrolling (`v4_noncoop` and `v4_coop`):**
   - Specializes `<USE_I4, W_SZ=4, G_IN in {2,4}, G_H=8, S_IN in {5,8}, S_H=24>` with `#pragma unroll` and modulo-free ring wraparound.
   - **Eliminated ALL 352 bytes of local-memory register spills** present in `v3b` (`cuobjdump -res-usage`).
4. **Single-launch persistent cooperative-grid midpoint (`v4_coop`):**
   - Unified single loop using `cooperative_groups::this_grid().sync()` collapses all `28` launches into **1 launch per step** with L2-hot buffers (~24 KB).
   - `make_sp4_cuda_rhs_and_step(..., kernel="auto")` verifies `1e-11` parity against `autograd.grad` and auto-picks the faster of `v4_noncoop` and `v4_coop`.
5. **3rd-order quadratic Lagrange midpoint predictor (`make_sp4_cuda_predictor_step`):**
   - `mid_n^(0) = (15 z_n - 10 z_{n-1} + 3 z_{n-2}) / 8` skips Euler + first correction stage with zero extra RHS evaluations.

## Verified Live Tesla T4 Results (`PyTorch 2.14.1+cu130`, CC 7.5, `D=64`, `B=6`, `N=16`, `dt=0.02`, nonzero `bias_weight`)

### `cuobjdump -res-usage` (SM 7.5)

| Kernel | `REG` | `STACK` (spills) | `SHARED` | `LOCAL` |
|---|---:|---:|---:|---:|
| `sp4_alg_site_v3<false>` (`trace_r2`) | `128` | **`352 B`** | `0 B` | `0 B` |
| `sp4_alg_site_v3<true>` (`full`) | `166` | **`352 B`** | `0 B` | `0 B` |
| `sp4_alg_site_v4_noncoop<false>` | `134` | **`0 B`** | `6,640 B` | `0 B` |
| `sp4_alg_site_v4_noncoop<true>` | `158` | **`0 B`** | `7,344 B` | `0 B` |
| `sp4_alg_midpoint_v4_coop<false>` (unified loop) | `168` | **`0 B`** | `6,640 B` | `0 B` |
| `sp4_alg_midpoint_v4_coop<true>` (unified loop) | `234` | **`0 B`** | `7,344 B` | `0 B` |

### Latency & Exact Parity (`max_iters=12`, 200 repeats, `cg50` = 50-step CUDA Graph)

| Mode | Kernel | `direct` (ms/step) | `cg50` (ms/step) | RHS Parity | Step Parity |
|---|---|---:|---:|---:|---:|
| `full` | `v3b` | `1.701` | `1.183` | `1.39e-16` | `0.00e+00` |
| `full` | **`v4_noncoop`** | **`1.160`** | **`1.153`** | `1.39e-16` | `0.00e+00` |
| `full` | `v4_coop` | `1.229` | `1.227` | `1.39e-16` | `0.00e+00` |
| `trace_r2` | `v3b` | `0.969` | `0.962` | `3.33e-16` | `0.00e+00` |
| `trace_r2` | **`v4_noncoop`** | **`0.896`** | **`0.890`** | `3.33e-16` | `0.00e+00` |
| `trace_r2` | `v4_coop` | `0.963` | `0.963` | `3.33e-16` | `0.00e+00` |

### 3rd-Order Quadratic Predictor Ablation (1,000 steps, `D=64`, `B=6`, `dt=0.02`, Tesla T4)

| Mode | Configuration | `ms/step` | Speedup vs `v3b cg50` | Max Casimir Drift | End-State Diff vs `it=12` |
|---|---|---:|---:|---:|---:|
| `full` | `v4_coop + pred (it=8)` | `0.721` | `1.64×` | `2.61e-15` | `3.00e-15` |
| `full` | **`v4_coop + pred (it=6)`** | **`0.547`** | **`2.16×`** | **`5.51e-15`** | **`9.08e-14`** |
| `full` | `v4_coop + pred (it=4)` | `0.372` | `3.18×` | `5.79e-11` | `1.37e-09` |
| `trace_r2` | `v4_coop + pred (it=8)` | `0.571` | `1.68×` | `1.95e-15` | `1.67e-15` |
| `trace_r2` | **`v4_coop + pred (it=6)`** | **`0.434`** | **`2.22×`** | **`1.94e-15`** | **`2.55e-15`** |
| `trace_r2` | `v4_coop + pred (it=4)` | `0.298` | `3.23×` | `1.12e-11` | `5.03e-11` |
