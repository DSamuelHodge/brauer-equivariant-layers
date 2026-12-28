# CUDA `v3b` → `v4` Optimization Roadmap (`BrauerAlgSympGNN`)

Baseline merged in PR #12 (`main` at `9537b4b`, verified live on NVIDIA L4, `D=64`, `B=6`, `N=16`, `dt=0.02`, `max_iters=12`, `float64`):

| Variant | `ms/step` | 10,000 steps | Parity vs `autograd` | vs `WindowSympGNN` (`0.904 ms`) |
|---|---:|---:|---:|---:|
| `BrauerAlg (full)` `v3b` | `0.704` | `7.0 s` | `3.11e-14` | **1.28× faster** |
| `BrauerAlg (trace_r2)` `v3b` | `0.587` | `5.9 s` | `9.77e-15` | **1.54× faster** |

## Highest-Leverage Targets for `v4`

1. **Single-kernel persistent midpoint (`cooperative_groups::grid.sync()`):**
   - Right now `v3b` launches `28` sequential kernels per step (`14 × (sp4_alg_site_v3 + sp4_gather_omega_update_v3)`).
   - For `B=6, N=16` (`96` blocks), a single cooperative launch keeps `z`, `mid`, `gx0`, `gx1`, and all MLP weights resident across all 14 iterations with `grid.sync()` instead of kernel boundaries.
   - Expected win: cuts `~2–4 μs × 28` launch/barrier latency (~`0.08–0.15 ms/step`).

2. **Cache model weights in `__constant__` / shared memory (`__shared__`):**
   - All `921` FP64 parameters of `BrauerAlg (full)` total only **`7.4 KB`** — fits **~6× over** inside `__constant__` (64 KB) or shared memory (48–100 KB/SM), eliminating repeated L1/L2 pointer chasing across `s1_w, s2_w, s3_w, g1_w, g2_w, w_lin, pl, pr`.

3. **Unroll & specialize `s_h = 24, g_h = 8, s_in in {5, 8}, g_in in {2, 4}`:**
   - Templating the exact MLP widths lets `nvcc` fully unroll loops, eliminate dynamic indexing branches, and keep `s2_w` access coalesced inside the 32-lane cooperative warp.

4. **Mixed-precision / predictor acceleration (optional, must preserve exact Noether Casimir floor):**
   - Test a **4th-order Hermite/extrapolated initial guess** `z_next^(0)` from the previous step `(z_{t-1}, f(z_{t-1}))` to hit the same `~5e-8` Casimir floor with **`max_iters = 6–8`** instead of `12` (potentially **`1.5×–1.8×`** fewer iterations at identical accuracy and parity!).
   - Keep `float64` mandatory for conservation rollouts; optionally add `float32` training-time fused CUDA kernel to cut `BrauerAlg (full)` training time from `50.7 s` toward `~5–10 s`.

5. **Eliminate redundant `X_a` / `X_b` recomputation via shared-memory ring halo:**
   - Neighbor sites `a` and `a+1` share 3 of 4 outer products; caching `z` and `X_a` across a 1-block-per-batch layout (`16` warps/block) removes redundant moment formation and `gx0`/`gx1` global-memory traffic entirely.

6. **Profile before merging:**
   - Capture `ptxas -v` register count & local-memory spill bytes on SM 8.9 (L4) and SM 8.0 (A100).
   - Keep the hard `1e-11` all-random + nonzero `bias_weight` runtime parity gate against `autograd.grad`.
   - Re-verify `D=64` 10k-step L4 + optional `50k` / `100k` curves and `D=32` continuity row.
