# Brauer Molecular Benchmark v1 — Methodology

This document freezes the exact scientific, mathematical, and systems protocol for **Brauer Molecular Benchmark v1** (`config.json`, baseline commit `04aa19d`).

---

## 1. Architectural Guarantees vs Numerically Verified Properties

To maintain rigor as the library expands into materials and robotics, every property is classified into one of two distinct categories:

| Property | Category | Basis / Stated Assumption | Verification Artifact |
|---|---|---|---|
| $SO(3)$ rotational equivariance (and $O(3)$ when `chiral=False`) | **Architectural guarantee** (exact arithmetic) | Brauer tensor contractions + dot/trace/triple-product invariants | Numerically verified in IEEE-754 `float64` (`atol=1e-12`) by `run_benchmark.py --invariants-only` and `tests/test_molecular_o3.py` |
| $T(3)$ translation invariance | **Architectural guarantee** (exact arithmetic) | Edge features depend solely on relative vectors $r_{ij} = R_j - R_i$ | Numerically verified in `float64` (`atol=1e-12`) |
| Same-species $S_N$ permutation equivariance | **Architectural guarantee** (exact arithmetic) | Species embeddings + symmetric aggregation over atoms and unordered pairs $i < j$ | Numerically verified in `float64` (`atol=1e-12`) |
| Conservative forces $F = -\nabla_R E$ ($\sum F_i = 0$, $\sum r_i \times F_i = 0$) | **Architectural guarantee** (exact arithmetic) | Forces are obtained by reverse-mode differentiation of a translation/rotation-invariant scalar energy $E(R)$ | Numerically verified in `float64` (`sum F, sum r×F <= 1e-12`, central FD `<= 1e-7`) |
| $C^2$ cutoff continuity (`cutoff_type="polynomial"`) | **Architectural guarantee** (exact arithmetic) | Quintic smoothstep $1 - 10x^3 + 15x^4 - 6x^5$ satisfies $f(1) = f'(1) = f''(1) = 0$ | Numerically verified across $r = r_c \pm \delta$ ($\delta \in [10^{-3}, 10^{-6}]$) in `tests/test_molecular_o3.py` and Stage 3 §6.12 |
| `impl="fast"` vs `impl="reference"` forward/force/grad parity | **Numerically verified** | Algebraically equivalent factorizations & zero-gather GEMMs | `float64`: `E, F <= 1e-12`, `param_grad <= 1e-11` |
| `neighbor_list=True` vs all-pairs parity (incl. empty & isolated atoms) | **Numerically verified** | Detached `torch.cdist` mask drops only identically zero-weighted pairs ($r \ge r_c$) | `float64` parity in `tests/test_molecular_o3.py` & `tests/test_stage3_validation.py` |
| `CUDAGraphForceTrainer` exactness vs eager | **Numerically verified** | Static-shape capture with `opt.zero_grad(set_to_none=False)` and eager partial-batch fallback | `tests/test_stage3_validation.py` + Stage 3 §6.12 T4 checks (`param_err = 0.00e+00`) |

> **Important distinction on `e3nn`:** All `BrauerAlg` variants and `E3NNGatedMD17EnergyForce` (`e3nn-Gate`) pass the same-harness `float64` invariant suite. An earlier `S_N` discrepancy (`8.9e-02 / 2.3e-01`) belonged solely to a `triu_indices` bug in the historical `E3NNCompactMD17EnergyForce` wrapper (`h[:, idx_j]` with unflipped odd-parity `1o` message), **not** to `e3nn` itself.

---

## 2. Recommended Default & Task-Specific Tuning

**Recommended default for smooth, low-variance force training:**

```python
BrauerAlgMD17EnergyForce(
    z_types,
    n_hops=1,
    readout="undirected_edge",
    cutoff_type="polynomial",  # C^2 quintic smoothstep
    edge_asinh=True,           # smooth logarithmic compression of edge invariants
)
```

In the complete 36-run `2 × 2` ablation (`TECHNICAL_NOTE.md` §6.12), `edge_asinh=True` lowered both force-MAE seed variance and tail gradient norm in **5 of 6** `(molecule, cutoff)` pairs, and `poly C² + asinh=True` produced the lowest tail gradient norm on Uracil (`111.0`) and Salicylic (`92.0`). Because no single corner won mean error on every molecule at 60 epochs (e.g., `cos, asinh=True` edged `poly` on Salicylic forces `3.289` vs `3.544`), both `cutoff_type` and `edge_asinh` remain explicit user-configurable choices for task-specific tuning.

---

## 3. Dataset Splits & Preprocessing

Frozen in `config.json`:

- **Molecules (MD17 DFT, `quantum-machine.org`):**
  - `ethanol` (`N=9`): `md17_ethanol.npz`
  - `uracil` (`N=12`): `md17_uracil.npz`
  - `salicylic` (`N=16`): `md17_salicylic.npz`
  - `aspirin` (`N=21`): `md17_aspirin.npz`
- **Deterministic split:** `rng = np.random.default_rng(2026); idx = rng.choice(len(R), size=1200, replace=False); tr_idx = idx[:1000]; te_idx = idx[1000:]`.
- **Preprocessing (`float32`):**
  - Positions centered per frame: `R = R - R.mean(axis=1, keepdims=True)` (Å).
  - Energies standardized on the training split only: `E_norm = (E - e_mean_train) / (e_std_train + 1e-8)`.
  - Forces scaled consistently (preserving $F = -\nabla_R E$): `F_norm = F / (e_std_train + 1e-8)`.
- **Reported units:** `E-MAE` in `kcal/mol`; `F-MAE`, `gOOD F-MAE`, and `EquivRMSE` in `kcal/(mol·Å)`.
- **Auditable split files:** Running `run_benchmark.py` writes exact `train_indices`, `test_indices`, `e_mean_train`, `e_std_train`, and the `.npz` SHA-256 digest to `results/splits/<molecule>.json` without redistributing third-party datasets.

---

## 4. Training Configuration & `CUDAGraphForceTrainer` Execution Constraints

- **Epochs / batching:** `60` epochs, batch size `64` (`15 × 64 + 1 × 40` per epoch — the final partial batch of `40` samples is executed eagerly with zero dropped samples and zero padding bias).
- **Optimizer / schedule:** `Adam` (`lr=0.01` for `BrauerAlg`, `lr=0.008` for `e3nn-Gate`), `CosineAnnealingLR(T_max=60)`, `clip_grad_norm_(max_norm=10.0)`.
- **Loss:** `MSE(E, E_true) + 10.0 * MSE(F, F_true)`.
- **Seeds:** `seeds = [0, 1, 2]`; fresh `SO(3)` test rotation generated with `torch.Generator().manual_seed(77)`.

### Execution constraint: `opt.zero_grad(set_to_none=False)`

When using `CUDAGraphForceTrainer` with `use_cuda_graph=True`:

1. **Always call `opt.zero_grad(set_to_none=False)` after graph capture.** Calling `zero_grad(set_to_none=True)` releases the `.grad` tensor storage whose memory addresses are baked into the captured CUDA Graph replay kernels, silently corrupting or exploding gradients on subsequent replays.
2. **Dynamic shapes:** Changing `(device, dtype, R.shape)` automatically triggers a safe graph recapture.
3. **Partial batches:** Pass `is_partial=True` on trailing partial batches to route them through eager execution without thrashing the captured primary-batch graph.
4. **Checkpoint/restart:** Standard `model.state_dict()` / `optimizer.state_dict()` checkpoints are supported; a fresh `CUDAGraphForceTrainer` recaptures cleanly on the first resumed batch.
5. **Persistent capture stream (`AccumulateGrad` fix):** Earlier `CUDAGraphForceTrainer._capture()` warmed up on an ephemeral side stream, called `torch.cuda.graph(graph)` without `stream=` (capturing on PyTorch's separate `default_capture_stream`), and ran eager partial-batch fallback on the default stream — triggering PyTorch's `AccumulateGrad` stream-mismatch `UserWarning` (recorded in [`results/stage3_robustness_t4.json`](results/stage3_robustness_t4.json) prior to the fix). `CUDAGraphForceTrainer` now routes warmup, `torch.cuda.graph(graph, stream=stream)`, recapture, and eager partial-batch fallback through one persistent `self._stream` synchronized via `wait_stream()`.
6. **Permanent regression test:** `tests/test_stage3_validation.py::test_trainer_partial_batch_and_checkpoint_restart_parity` asserts partial-batch parity, checkpoint/restart parity, and invariant `p.grad.data_ptr()` addresses across `opt.zero_grad(set_to_none=False)`.

---

## 5. Hardware, Memory, and Timing Methodology

### Reference Stage 3 hardware & software (`TECHNICAL_NOTE.md` §6.12)
- **GPU:** NVIDIA Tesla T4 (`14.56 GB` VRAM, compute capability `7.5`)
- **Software:** PyTorch `2.14.1+cu130`, `e3nn 0.6.0` (when installed)
- Every run of `run_benchmark.py` records the exact live environment (CPU, GPU, VRAM, SM count, CUDA/cuDNN, Python, PyTorch, NumPy, `e3nn`, git commit, dirty flag) to `results/environment.json`.

### Memory methodology (strictly separated metrics)
1. **`single_step_saved_mb`:** Unique storage bytes captured by `torch.autograd.graph.saved_tensors_hooks` during one eager forward + force-grad pass (excludes CUDA caching allocator and graph pool).
2. **`single_step_alloc_mb`:** `torch.cuda.max_memory_allocated()` during one clean eager forward + force-grad + backward step executed **before** any CUDA Graph capture (excludes graph pool and Adam state).
3. **Training VRAM with CUDA Graphs:** Includes the captured graph pool plus Adam moments; reported separately when measured and never conflated with single-step activation memory.

### Timing methodology
- CUDA Graph warmup/capture (`3` iterations on a dedicated side stream) runs **strictly before** starting the epoch timer.
- `torch.cuda.synchronize(device)` brackets every timed region (`time.perf_counter()`).
- Reported times are mean ± sample standard deviation across seeds `(0, 1, 2)` covering all `60` epochs and LR scheduler steps.
- `torch.compile` does not currently support double backward (`create_graph=True`) via `aot_autograd`; it is used only for inference benchmarks, while training uses `CUDAGraphForceTrainer`.
