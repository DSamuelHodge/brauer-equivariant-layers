# brauer-equivariant

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DSamuelHodge/brauer-equivariant-layers/blob/main/notebooks/benchmarks.ipynb)

A differentiable PyTorch implementation of **Edward Pearce-Crump (2023)**, *"An Algorithm for Computing with Brauer’s Group Equivariant Neural Network Layers"* (`arXiv:2304.14165`).

It provides both the low-level diagrammatic multiplication algorithm (**Algorithm 1: `MATRIX-MULT`**) and batched, multi-channel `nn.Module` layers equivariant to four classical symmetry groups on tensor power spaces $(\mathbb{R}^n)^{\otimes k} \to (\mathbb{R}^n)^{\otimes l}$:

| Group | Class | Diagrams | Spanning/Basis Size | Functor |
|---|---|---|---|---|
| $O(n)$ | `OrthogonalLinear` | $(k,l)$-Brauer | $(k+l-1)!!$ (even $k+l$) | $\Phi : \mathcal{B}(n) \to \mathcal{C}(O(n))$ |
| $Sp(n)$, $n=2m$ | `SymplecticLinear` | $(k,l)$-Brauer (symplectic basis) | $(k+l-1)!!$ (even $k+l$) | $X : \mathcal{B}(-n) \to \mathcal{C}(Sp(n))$ |
| $SO(n)$ | `SpecialOrthogonalLinear` | $(k,l)$-Brauer $\cup$ $(l+k)\backslash n$ | $(k+l-1)!! + \binom{l+k}{n}(l+k-n-1)!!$ | $\Psi : \mathcal{BG}(n) \to \mathcal{C}(SO(n))$ |
| $S_n$ | `SymmetricLinear` | $(k,l)$-partition ($\le n$ blocks) | $\sum_{r=1}^{\min(n,k+l)} S(k+l, r)$ | $\Theta : \mathcal{P}(n) \to \mathcal{C}(S_n)$ |

For a full critique of the paper, sign-convention analysis, the $SO(n)$ contraction-order crossover finding, and an errata table for `arXiv:2304.14165`, see [REVIEW.md](REVIEW.md). For the formal technical write-up (Propositions 1–4, status table, `Safe-SVD`, physics benchmarks, and open problems), see [TECHNICAL_NOTE.md](TECHNICAL_NOTE.md).

---

## Installation

Requires Python `>= 3.10`, `torch >= 2.0`, and `numpy >= 1.24`.

```bash
git clone https://github.com/DSamuelHodge/brauer-equivariant-layers.git
cd brauer-equivariant-layers

# With uv (recommended)
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"   # Windows
# uv pip install --python .venv/bin/python -e ".[dev]"        # Linux / macOS
```

---

## How to Use the API

### 1. Diagrams & Factorization (`FACTOR`)

Top vertices (output, $l$) are indexed $0, \dots, l-1$; bottom vertices (input, $k$) are indexed $l, \dots, l+k-1$. Pass `one_indexed=True` to match the paper's notation.

```python
from brauer_equivariant import (
    PartitionDiagram,
    generate_diagrams,
    factor,
    format_perm_cycles,
)

# Enumerate all spanning/basis diagrams for a group
diags = generate_diagrams(group="SO", k=2, l=1, n=3)

# Or construct a specific diagram (e.g., Appendix D.3 / Fig. 2b)
d = PartitionDiagram.from_blocks(
    k=5, l=4, blocks=[(1,), (2, 3), (4, 7), (5,), (6,), (8, 9)], one_indexed=True
)
fact = factor("SO", d, n=3)
print(format_perm_cycles(fact.sigma_k))  # (13524)
print(format_perm_cycles(fact.sigma_l))  # (1432)
print(fact.planar_diagram.is_planar())   # True
```

### 2. Single-Diagram Forward Pass (`MATRIX-MULT`)

Input tensors have shape `(*prefix, n, ..., n)` with `k` trailing axes of size `n` (any batch/channel prefix is supported). Output has shape `(*prefix, n, ..., n)` with `l` trailing axes.

```python
import torch
from brauer_equivariant import matrix_mult, compile_diagram_plan

v = torch.randn(16, 3, 3, 3, 3, 3)  # batch=16, k=5, n=3

# One-shot call
w = matrix_mult("SO", d, v, n=3, contract_before_chi="auto")  # (16, 3, 3, 3, 3)

# Cached plan (pre-factors diagram and caches Levi-Civita indices)
plan = compile_diagram_plan("SO", d, n=3, contract_before_chi="auto")
w = plan(v)
```

Key options:

| Option | Applies to | Description |
|---|---|---|
| `contract_before_chi` | $SO(n)$ Grood | `False` (paper order: $\chi$ then $B$), `True` ($B$ then $\chi$), or `"auto"` (fewest multiplications; default in layers). |
| `signed_cap` | $Sp(n)$ | `False` (literal Definition A.2: loop $= +n$, snake $= -I$) or `True` (strict $\mathcal{B}(-n)$ functor: loop $= -n$, snake $= +I$). |
| `through_order` | All | `"bottom"` (default, matches Fig. 6) or `"top"` (matches Fig. 2a) ordering of non-crossing through-blocks. |
| `backend` | `nn.Module` | `"algorithm1"` (factorized Kronecker/diagram path) or `"dense"` (explicit $n^l \times n^k$ matrices for verification). |

### 3. Differentiable Layers & Equivariant MLPs

Layer tensors use shape `(batch, channels, n, ..., n)` (unbatched `(channels, n, ..., n)` is also accepted). Biases live in the $G$-invariant subspace $\mathrm{Hom}_G(\mathbb{R}, (\mathbb{R}^n)^{\otimes l})$, spanned by $(0, l)$-diagrams.

```python
import torch
from brauer_equivariant import (
    OrthogonalLinear,
    SymplecticLinear,
    SpecialOrthogonalLinear,
    SymmetricLinear,
    EquivariantLinear,
    EquivariantMLP,
    SymplecticInvariantActivation,
    reduce_diagram_basis,
    safe_svd,
)

x = torch.randn(8, 3, 3, 3)  # batch=8, in_channels=3, k=2, n=3

y_o  = OrthogonalLinear(n=3, k=2, l=2, in_channels=3, out_channels=4)(x)   # (8, 4, 3, 3)
y_so = SpecialOrthogonalLinear(n=3, k=2, l=1, in_channels=3, out_channels=4)(x)  # (8, 4, 3)
y_sn = SymmetricLinear(n=3, k=2, l=2, in_channels=3, out_channels=4)(x)    # (8, 4, 3, 3)
y_sp = SymplecticLinear(n=4, k=2, l=2, in_channels=3, out_channels=4)(
    torch.randn(8, 3, 4, 4)
)  # (8, 4, 4, 4)

# Multi-layer network: (R^3)^{⊗2} -> (R^3)^{⊗1} -> R (SO(3)-invariant)
mlp = EquivariantMLP(group="SO", n=3, orders=[2, 1, 0], channels=[3, 8, 2], bias=True)
y_inv = mlp(x)  # (8, 2)

# Exact Sp(4)-equivariant nonlinear activation (gates on <X_c, Omega^{⊗k} X_{c'}>)
sp_act = SymplecticInvariantActivation(k=1, channels=4, n=4, use_full_gram=True)
z_sp = sp_act(torch.randn(8, 4, 4))  # (8, 4, 4)

# Minimal-basis reduction via Safe-SVD (removes redundant diagrams when n < k + l - 1)
red_info = reduce_diagram_basis("O", k=4, l=4, n=2, method="safe_svd")  # 105 -> 35 diagrams
red_layer = EquivariantLinear("O", n=2, k=4, l=4, in_channels=2, out_channels=2, reduce_basis="safe_svd")

# Sparse top-pair output (skips dense n^t expansion until .to_dense() is called)
from brauer_equivariant import matrix_mult, PartitionDiagram
d_top = PartitionDiagram.from_blocks(k=2, l=6, blocks=[(0, 1), (2, 3), (4, 5), (6, 7)])
sp_out = matrix_mult("O", d_top, torch.randn(4, 6, 6), n=6, sparse_output=True)
print(f"Compression: {sp_out.compression_ratio:.0f}x")  # 46656x
```

### 4. Verification, Reference Matrices & Benchmarking

```python
from brauer_equivariant import (
    build_equivariant_matrix,
    naive_matrix_mult,
    sample_group_element,
    apply_group_action,
    compute_flops,
    benchmark_diagram,
)

# Check exact equivariance: f(rho_k(g) x) == rho_l(g) f(x)
g = sample_group_element("SO", n=3, dtype=torch.float64)
mlp_d = mlp.double()
x_d = x.double()
err = (mlp_d(apply_group_action(g, x_d, 2)) - mlp_d(x_d)).abs().max()

# Compare theoretical FLOPs and CPU wall-clock time
fl = compute_flops("SO", d, n=3)
timings = benchmark_diagram("SO", d, n=3, batch_size=16)
```

---

## Brauer Molecular Benchmark v1 & `CUDAGraphForceTrainer`

The frozen, reproducibility-focused molecular benchmark release lives in [`benchmarks/molecular_v1/`](benchmarks/molecular_v1/):

- **Recommended default for smooth, low-variance force training:** `BrauerAlgMD17EnergyForce(..., readout="undirected_edge", cutoff_type="polynomial", edge_asinh=True)` ($C^2$ quintic cutoff envelope + `asinh` edge compression). In the 36-run Stage 3 `2 × 2` ablation (`TECHNICAL_NOTE.md` §6.12), `edge_asinh=True` lowered both force-MAE seed variance and tail gradient norm in **5 of 6** `(molecule, cutoff)` pairs; task-specific tuning of `cutoff_type` and `edge_asinh` remains appropriate.
- **Architectural guarantees vs numerically verified properties:** Exact-arithmetic properties that follow from the construction ($SO(3)$/$O(3)$ equivariance, $T(3)$ translation invariance, same-species $S_N$ equivariance, conservative forces $F = -\nabla_R E \implies \sum F_i = 0, \sum r_i \times F_i = 0$, and $C^2$ quintic cutoff regularity) are strictly distinguished from numerically verified properties (IEEE-754 `float64` parity, tolerances, neighbor-list agreement, and CUDA Graph determinism). See [`benchmarks/molecular_v1/METHODOLOGY.md`](benchmarks/molecular_v1/METHODOLOGY.md).
- **`CUDAGraphForceTrainer` (`examples/bench_stage3_validation.py`):** Captures `create_graph=True` conservative force training inside `torch.cuda.CUDAGraph` with automatic **dynamic-shape recapture**, exact **final partial-batch eager fallback** (zero dropped samples or padding bias), and standard **checkpoint/restart** (`state_dict()` / `load_state_dict()`), verified in `tests/test_stage3_validation.py`.
  > **Execution constraint:** Always call `opt.zero_grad(set_to_none=False)` after CUDA Graph capture. Calling `zero_grad(set_to_none=True)` releases the `.grad` tensor storage whose memory addresses are baked into the captured replay kernels. This invariant is enforced permanently by `tests/test_stage3_validation.py::test_trainer_partial_batch_and_checkpoint_restart_parity`.

```bash
# 1. Fast CPU mathematical invariant & gradient-parity audit (no dataset download)
python benchmarks/molecular_v1/run_benchmark.py --invariants-only

# 2. Full frozen 4-molecule, 3-seed benchmark + per-seed predictions (CUDA recommended)
python benchmarks/molecular_v1/run_benchmark.py --save-predictions

# 3. Regenerate exact Markdown tables from JSON results
python benchmarks/molecular_v1/render_tables.py --results-dir benchmarks/molecular_v1/results --out benchmarks/molecular_v1/results/TABLES.md
```

---

## Use Cases

- **Geometric & physical modeling ($O(n)$, $SO(n)$):** Equivariant maps over vector fields, inertia/stress/elasticity tensors, moments, and higher-order tensor representations in physics, robotics, and 3D chemistry—including parity-sensitive operations like cross products and pseudoscalars ($SO(n)$ via Levi-Civita $\chi$).
- **Hamiltonian & phase-space systems ($Sp(2m)$):** Structure-preserving linear operators on position–momentum coordinates $(q_1, p_1, \dots, q_m, p_m)$ and higher-order symplectic tensors (e.g., canonical transformations, linearized Hamiltonian flows).
- **Relational & higher-order set/graph learning ($S_n$):** Permutation-equivariant linear layers over $k$-order hypergraph/pairwise/node tensors (generalizing Maron et al. / IGN layers via the diagram basis).
- **Research & verification:** Exact reference implementation for testing diagrammatic algorithms, checking categorical functoriality (loop/snake identities, tensor products), studying contraction ordering in $SO(n)$, and generating ground-truth spanning sets for classical-group equivariant layers.
- **High-$n$ tensor contractions:** When $n$ is moderately large and $k, l$ are fixed, Algorithm 1 reduces multiplications from $O(n^{l+k})$ to $O(n^{k-1})$ for $O(n)/Sp(n)$ and avoids materializing intractable $n^l \times n^k$ matrices.

---

## Limitations

- **Super-exponential diagram count:** `EquivariantLinear` sums over *all* spanning diagrams: $(k+l-1)!!$ for Brauer diagrams and Bell numbers $B(k+l)$ for $S_n$. For large tensor orders (e.g., $k + l \ge 8$), the number of diagrams quickly becomes the dominant bottleneck rather than any single diagram's cost.
- **Overparameterization for small $n$:** When $n < k + l - 1$, Brauer and Brauer–Grood spanning sets contain linear dependencies (they are spanning sets, not minimal bases). This matches Pearce-Crump (2022b), so layers remain exact and learnable, but carry redundant parameters.
- **Dense intermediate & output tensor materialization:** Output tensors are stored densely as $(\mathbb{R}^n)^{\otimes l}$ ($n^l$ entries), even when top-row pairs/blocks make the result sparse (only $n^{l-t}$ distinct non-zero entries).
- **Small-tensor dispatch overhead:** For small $(n, k, l)$ and small batch sizes (e.g., $n \le 4, k=l=4, B=1$), PyTorch kernel-launch/permute overhead makes Algorithm 1 comparable to or slower than a single BLAS GEMV. Real wall-clock speedups appear once $n$ or batch size grows (e.g., **89–112× faster than dense** at $n=8, k=l=4$ on CPU).
- **$SO(n)$ factorial limit:** The sparse Levi-Civita operator caches all $n!$ index permutations, currently capped at $n \le 9$ (`9! = 362,880`).
- **Nonlinearity note for $Sp(n)$:** Standard Frobenius norms are *not* $Sp(2m)$-invariant, so `EquivariantMLP` uses `SymplecticInvariantActivation` between intermediate $Sp(n)$ layers of order $l > 0$ (gating channels on the exact symplectic Gram matrix $S_{c,c'} = \langle X_c, \Omega^{\otimes k} X_{c'} \rangle$, with standard `SiLU` at scalar order $l=0$). Note that single-channel odd-order tensors have $S_{0,0} = 0$ identically, so multi-channel hidden layers ($C \ge 2$) are recommended.
- **Not yet fused / GPU-benchmarked:** All benchmarks were measured on CPU with eager PyTorch 2.16; custom Triton/CUDA kernels or `torch.compile` fusion could substantially reduce dispatch overhead for small tensors.
- **Exact equivariance only for classical tensor powers:** Does not cover irreducible-representation (Clebsch–Gordan / spherical-harmonic) decompositions such as `e3nn`, nor general finite/compact Lie groups outside $O(n), Sp(n), SO(n), S_n$.

---

## Selected Benchmarks (CPU, `float32`)

| Experiment | Naive mults | Algo 1 mults | Algo 1 (ms) | Dense (ms) | Speedup vs Dense |
|---|---:|---:|---:|---:|---:|
| $O(4)$ $(k=4,l=4)$, batch 32 | 65,536 | 64 | 0.099 | 0.076 | 0.8× |
| $O(6)$ $(k=4,l=4)$, batch 32 | 1,679,616 | 216 | 0.152 | 0.977 | **6.4×** |
| $O(8)$ $(k=4,l=4)$, batch 32 | 16,777,216 | 512 | 0.317 | 28.238 | **89.1×** |
| $O(10)$ $(k=4,l=4)$, batch 32 | 100,000,000 | 1,000 | 0.519 | OOM (>64M) | — |
| $SO(3)$ $(k=7,l=6,d=1,b=3,s=3)$, batch 16 | 1,594,323 | 35,235 ($\chi$-first) / **837 ($B$-first)** | 1.502 / **0.587** | — | **2.6×** ($B$-first vs $\chi$-first) |

---

## Testing & Verification

```bash
python -m pytest -v
python examples/demo_and_benchmark.py
```

Or run either one-click interactive notebook in **Google Colab** (both auto-select **CUDA** GPU when available and fall back cleanly to **CPU**):

- **Benchmarks:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DSamuelHodge/brauer-equivariant-layers/blob/main/notebooks/benchmarks.ipynb) — [notebooks/benchmarks.ipynb](notebooks/benchmarks.ipynb)
- **Training vs Plain MLP:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DSamuelHodge/brauer-equivariant-layers/blob/main/notebooks/training_comparison.ipynb) — [notebooks/training_comparison.ipynb](notebooks/training_comparison.ipynb)
- **Physics Benchmarks ($Sp(4)$ Hamiltonian & $SO(3)$ Chiral Forces):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DSamuelHodge/brauer-equivariant-layers/blob/main/notebooks/physics_benchmarks.ipynb) — [notebooks/physics_benchmarks.ipynb](notebooks/physics_benchmarks.ipynb)
- **Minimal Basis (`Safe-SVD` vs `SVD`), Sparse Top-Pairs & `torch.compile`:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DSamuelHodge/brauer-equivariant-layers/blob/main/notebooks/basis_sparse_compile.ipynb) — [notebooks/basis_sparse_compile.ipynb](notebooks/basis_sparse_compile.ipynb)
- **Fused Triton Kernels, `e3nn` (MD17 Ethanol) & T4 Scaling:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DSamuelHodge/brauer-equivariant-layers/blob/main/notebooks/e3nn_triton_t4.ipynb) — [notebooks/e3nn_triton_t4.ipynb](notebooks/e3nn_triton_t4.ipynb)
- **Crown `Sp(2m)` Benchmarks (2,000-step, `k=2` Ablation, Fusion & `Sp(2m)` Triton):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DSamuelHodge/brauer-equivariant-layers/blob/main/notebooks/crown_benchmarks_t4.ipynb) — [notebooks/crown_benchmarks_t4.ipynb](notebooks/crown_benchmarks_t4.ipynb)
- **`BrauerAlg O(3)` vs `e3nn` (Compact & 2-Layer Gated) on MD17:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DSamuelHodge/brauer-equivariant-layers/blob/feat/brauer-alg-o3-molecular/notebooks/molecular_o3_gpu.ipynb) — [notebooks/molecular_o3_gpu.ipynb](notebooks/molecular_o3_gpu.ipynb)
- **64D `Sp(4)` Williamson Moment-Lattice Crown (10,000-step, Fused FP64 CUDA `v3b`, `HenonNet`/SympNets/HNN):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DSamuelHodge/brauer-equivariant-layers/blob/main/notebooks/sp_crown_gpu.ipynb) — [notebooks/sp_crown_gpu.ipynb](notebooks/sp_crown_gpu.ipynb)

Locally, install with `pip install -e ".[notebook]"` for matplotlib plots (and `ninja` on CUDA for the fused FP64 `v3b` extension).

**Reproducing the crown `Sp(2m)` results:** All headline tables in `TECHNICAL_NOTE.md` reproduce directly via `python examples/bench_sp_crown.py` (64D Moment-Lattice crown, `--include-ablations` for all 11 models), `python examples/bench_long_horizon_sp.py`, `python examples/bench_e3nn_comparison.py`, and `python examples/audit_precision_and_cost.py` (or their corresponding Colab GPU notebooks linked above). *(Note: Colab badges point to `main`; if a repo is private, authorize GitHub with "Include private repos" in Colab.)*

The test suite (**246 tests**, including 1-to-1 errata tests in `tests/test_errata.py`, fusion/pruning/lazy-Gram tests in `tests/test_fusion_and_pruning.py`, `BrauerSympGNN` + implicit midpoint tests in `tests/test_hybrids.py`, 64D moment-lattice & `1e-11` fast-grad parity tests in `tests/test_sp_crown.py`, multi-prefix & `BrauerAlg O(3)`/`SO(3)` molecular tests in `tests/test_molecular_o3.py`, CUDA Graph `.grad`-lifetime/partial-batch/restart tests in `tests/test_stage3_validation.py`, Benchmark v1 schema & table-renderer tests in `tests/test_benchmark_v1_repro.py`, shared physical-core tests in `tests/test_physical_core.py`, triclinic PBC / SW-Si tests in `tests/test_periodic_materials.py`, rigid-body `SE(3)` / Lie–Poisson tests in `tests/test_rigid_body.py`, secondary benchmark exactness tests in `tests/test_secondary_benchmarks.py`, and CUDA Triton parity verified live on Tesla T4: `51/51`, plus fused FP64 CUDA `v3b` verified live on NVIDIA L4: `3.11e-14` / `9.77e-15` parity, `0.587–0.704 ms/step`) verifies:
- Diagram enumeration counts (double factorials, Bell/Stirling numbers, $(l+k)\backslash n$) and planarity.
- All 4 worked examples from Appendices D & E down to exact cycle notation and $\le 3 \times 10^{-16}$ error.
- Exhaustive dense-matrix parity across 30 `(group, n, k, l)` configurations (including edge cases $k=0, l=0, n=1, s=0, s=n$).
- Monoidal tensor-product ($\otimes \mapsto$ Kronecker product) and composition functoriality, including the $Sp(n)$ loop/snake sign subtlety.
- Random-element equivariance, $SO(3)$ anti-equivariance under reflections, symmetry-separation tests, exact `SymplecticInvariantActivation` equivariance & nonlinearity, `Safe-SVD` vs standard `SVD` stability & `autograd.gradcheck`, analytical Gram parity, minimal-basis subspace equivalence, sparse top-pair outputs, dense-vs-Algorithm-1 gradient parity, and synthetic training convergence.

---

## Project Layout

```
brauer-equivariant-layers/
├── brauer_equivariant/
│   ├── diagrams.py      # PartitionDiagram, Brauer & (l+k)\n generators, planarity, compose, tensor
│   ├── factor.py        # FACTOR(G, d) -> (sigma_k, d_planar, sigma_l) preserving Sp/SO signs
│   ├── groups.py        # Symplectic form Omega, Levi-Civita table, group samplers, rho_k(g)
│   ├── dense.py         # Explicit dense builders E_beta, F_beta, H_alpha, E_pi (reference/naive)
│   ├── algorithm.py     # PERMUTE, PLANAR-MULT, MATRIX-MULT, SparseTopPairOutput, CompiledDiagramPlan, einsum baseline
│   ├── basis.py         # Safe-SVD vs SVD, analytical Gram, pivoted minimal-basis reduction
│   ├── layers.py        # EquivariantLinear, O/Sp/SO/S_n subclasses, SymplecticInvariantActivation, SymplecticChannelMixingActivation, EquivariantMLP
│   ├── triton_kernels.py # Optional fused Triton kernels (automatic PyTorch CPU fallback)
│   └── benchmarks.py    # Exact FLOPs, SOCostModel (bytes+launches) & wall-clock benchmarks
├── tests/               # 246 pytest checks (incl. test_physical_core.py, test_periodic_materials.py, test_rigid_body.py, test_benchmark_v1_repro.py)
├── examples/
│   ├── demo_and_benchmark.py
│   ├── train_comparison.py
│   ├── physics_benchmarks.py
│   ├── bench_direction2.py
│   ├── audit_precision_and_cost.py
│   ├── symplectic_comparison.py  # vs LA-SympNet, G-SympNet, SympGNN, Plain HNN
│   ├── bench_e3nn_comparison.py  # vs real e3nn (MD17 Ethanol DFT + break-even sweep)
│   ├── bench_molecular_o3.py     # BrauerAlg O(3)/SO(3) vs compact & 2L gated e3nn on MD17
│   ├── bench_stage2.py           # Stage 2 parity, memory, CUDA Graph & asinh diagnostics
│   ├── bench_stage3_validation.py # CUDAGraphForceTrainer & Stage 3 multi-molecule validation
│   ├── bench_long_horizon_sp.py  # 2,000-step Sp(2m) chain benchmark suite
│   ├── bench_sp_crown.py         # 64D Sp(4) Williamson Moment-Lattice crown suite (10k-100k steps)
│   ├── baselines/sp4_alg_fast.py # Zero-autograd analytic RHS (BrauerAlg & BrauerPair)
│   ├── baselines/sp4_alg_cuda.py # Fused cooperative-warp FP64 CUDA v3b kernel
│   ├── bench_high_order_cartesian.py # Degree-4 O(n) polynomial invariants & rank-4 scaling
│   ├── bench_sn_beyond_1wl.py    # 1-WL-blind regular graphs & ER subgraph counting
│   └── baselines/symplectic.py
├── benchmarks/
│   ├── molecular_v1/             # Frozen Brauer Molecular Benchmark v1 (config, methodology, runner, renderer)
│   ├── periodic_v1/              # Periodic Materials v1 (SW-Si empirical potential, triclinic PBC, GL_3(Z), Cauchy stress)
│   └── robotics_v1/              # Rigid-Body Robotics v1 (SE(3), chiral SO(3), full SPD inertia, 2,000-step Lie-Poisson)
├── notebooks/
│   ├── benchmarks.ipynb          # Interactive CPU/CUDA benchmark notebook with plots
│   ├── training_comparison.ipynb # One-click Colab training vs Plain MLP notebook
│   ├── physics_benchmarks.ipynb  # One-click Colab Sp(4) HNN & SO(3) chiral force notebook
│   ├── basis_sparse_compile.ipynb # One-click Colab Safe-SVD, sparse outputs & torch.compile notebook
│   └── e3nn_triton_t4.ipynb      # One-click Colab Triton, e3nn (MD17 Ethanol) & T4 scaling notebook
├── pyproject.toml
├── REVIEW.md            # Technical review & errata for arXiv:2304.14165
├── TECHNICAL_NOTE.md    # Formal technical write-up (paper-writing-templates structure)
└── README.md
```

---

## Reference

- Edward Pearce-Crump, *An Algorithm for Computing with Brauer’s Group Equivariant Neural Network Layers*, `arXiv:2304.14165` (2023).
- Edward Pearce-Crump, *Brauer’s Group Equivariant Neural Networks*, `arXiv:2212.08630` (ICML 2023).
- Charles Godfrey, Michael G. Rawson, Davis Brown, Henry Kvinge, *Fast Approximation of Similarity Functions with Applications to Permutation Equivariant Networks* (2023).
