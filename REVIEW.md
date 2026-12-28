# Technical Review: *An Algorithm for Computing with Brauer’s Group Equivariant Neural Network Layers*

**Paper:** Edward Pearce-Crump, *An Algorithm for Computing with Brauer’s Group Equivariant Neural Network Layers*, `arXiv:2304.14165` (Imperial College London, 2023).  
**Companion works:** Pearce-Crump (2022b, `arXiv:2212.08630`, ICML 2023) for spanning sets; Pearce-Crump (2023a) for the monoidal functorial framework; Godfrey et al. (2023) for the $S_n$ diagram-basis algorithm.

---

## 1. Executive Summary

Pearce-Crump presents **Algorithm 1 (`MATRIX-MULT`)**, a diagrammatic algorithm for multiplying a tensor $v \in (\mathbb{R}^n)^{\otimes k}$ by any spanning-set matrix of linear $G$-equivariant maps $\mathrm{Hom}_G((\mathbb{R}^n)^{\otimes k}, (\mathbb{R}^n)^{\otimes l})$ for the classical groups:

- **Orthogonal group $O(n)$:** $(k,l)$-Brauer diagrams via the Brauer category $\mathcal{B}(n)$ and functor $\Phi : \mathcal{B}(n) \to \mathcal{C}(O(n))$.
- **Symplectic group $Sp(n)$ ($n = 2m$):** $(k,l)$-Brauer diagrams via the functor $X : \mathcal{B}(n) \to \mathcal{C}(Sp(n))$ in the symplectic basis $(1, 1', \dots, m, m')$.
- **Special orthogonal group $SO(n)$:** $(k,l)$-Brauer diagrams $\cup$ $(l+k)\backslash n$-diagrams via the Brauer–Grood category $\mathcal{BG}(n)$ and functor $\Psi : \mathcal{BG}(n) \to \mathcal{C}(SO(n))$.
- **Symmetric group $S_n$ (Appendix E):** $(k,l)$-partition diagrams (at most $n$ blocks for basis independence) via $\Theta : \mathcal{P}(n) \to \mathcal{C}(S_n)$, recovering Godfrey et al. (2023) from a monoidal-category perspective.

The core idea is clean and compelling:

1. **`FACTOR(G, d)`:** Decompose any diagram $d$ vertically into $d = \sigma_l \circ d_{\mathrm{planar}} \circ \sigma_k$, where $\sigma_k \in S_k$, $\sigma_l \in S_l$, and $d_{\mathrm{planar}}$ is a *planar* diagram ordered left-to-right as:
   - Top row: $[T_1, \dots, T_t \mid D_1^U, \dots, D_d^U \mid (TF_1, \dots, TF_s)]$
   - Bottom row: $[D_1^L, \dots, D_d^L \mid B_1, \dots, B_b \mid (BF_1, \dots, BF_{n-s})]$
2. **`PERMUTE(v, σ_k)`:** Apply eq. (18), permuting basis axes according to $\sigma_k$.
3. **`PLANAR-MULT(G, d_planar, v)`:** Because the functors are *monoidal*, the horizontal tensor decomposition of $d_{\mathrm{planar}}$ maps to a Kronecker product of small factors, applied right-to-left:
   - ($SO(n)$ Grood only) Free-vertex Levi-Civita operator $\chi$
   - Bottom-row contractions $B_b, \dots, B_1$
   - Through-block transfer $D$ (**identity** for $O(n), Sp(n), SO(n)$!)
   - Top-row insertions/copies $T_t, \dots, T_1$
4. **`PERMUTE(w, σ_l)`:** Permute output axes back via $\sigma_l$.

---

## 2. Strengths

1. **Unified categorical lens:** Treating $O(n)$, $Sp(n)$, $SO(n)$, and $S_n$ uniformly through full, strict $\mathbb{R}$-linear monoidal functors explains *why* the factorization works without case-by-case matrix algebra.
2. **Planar middle block eliminates transfer cost:** Unlike Godfrey et al. (2023), who cross the through-connections in opposite order, Pearce-Crump keeps them planar (non-crossing). For $O(n)$, $Sp(n)$, and $SO(n)$, every through-block is a single edge ($|D_i^U| = |D_i^L| = 1$), turning the transfer step into a strict **identity no-op**.
3. **Massive asymptotic reduction:**
   - For $O(n)$, $Sp(n)$, and Brauer $SO(n)$ diagrams: reduces multiplications from $O(n^{l+k})$ to $O(n^{k-1})$ (and $O(1)$ arithmetic when $b=0$).
   - For $SO(n)$ $(l+k)\backslash n$-diagrams: exploits sparsity of $\chi$ ($n!$ non-zeros out of $n^n$) rather than dense multiplication.
4. **Parallelism across spanning elements:** Because layers are linear combinations of diagram operators, each diagram plan can be compiled once and applied independently.

---

## 3. Subtle Issues, Sign Conventions & Critique

Our formal review and PyTorch verification uncovered several substantive mathematical and algorithmic points (beyond minor typos):

### 3.1. **Symplectic $Sp(n)$ Ordering & Sign Subtlety (Important!)**
In **Appendix A, Definition A.2** (defining $F_\beta$), the paper writes that $(r_1, u_1, \dots, r_{(l+k)/2}, u_{(l+k)/2})$ is *"any permutation of the indices ... such that the vertices corresponding to $r_p, u_p$ are in the same block of $\beta$"*.
- Because $\epsilon_{u,r} = -\epsilon_{r,u}$ is **skew-symmetric**, swapping $r_p$ and $u_p$ for any same-row pair flips the sign of $F_\beta$! One must fix canonical left-to-right ordering $r_p < u_p$ inside every same-row pair.
- Consequently, Section 3.1/3.2's instruction to *"drag and bend the strings in any way"* must additionally require **`FACTOR` to preserve the left-to-right order of vertices within each same-row pair** for $Sp(n)$ (and likewise preserve relative left-to-right order among top free vertices and among bottom free vertices for $SO(n)$).
- **Functoriality of $X$ (Theorem 2.8):** Using the same $\epsilon_{r,u}$ ($r < u$) for both top cups and bottom caps (literal Definition A.2) gives:
  $$\mathrm{cap} \circ \mathrm{cup} = \sum_{a,b} \epsilon_{a,b}^2 = +n, \qquad (\mathrm{cap} \otimes I)(I \otimes \mathrm{cup}) = \Omega^2 = -I$$
  which breaks the strict snake identity by a minus sign. The true signed Brauer functor $X : \mathcal{B}(-n) \to \mathcal{C}(Sp(n))$ requires negating bottom caps ($\epsilon_{u,r} = -\epsilon_{r,u}$), yielding $\mathrm{cap} \circ \mathrm{cup} = -n$ and $(\mathrm{cap} \otimes I)(I \otimes \mathrm{cup}) = +I$. Both modes are implemented and verified in [`tests/test_functor.py`](tests/test_functor.py) via `signed_cap=False|True`.

### 3.2. **`SO(n)` Contraction Ordering Is Not Always Optimal (Algorithmic Finding!)**
In **Section 3.3 / Appendix B.3**, the paper argues that the free-vertex operator $\chi$ should *always* execute before bottom-row pair contractions $B_b, \dots, B_1$.
However, $\chi$ and $B_i$ act on **disjoint tensor axes**, so they **commute**. Comparing multiplication counts:

- **Paper order ($\chi$ then $B$):**
  $$M_{\chi\text{-first}} = n^{2b+d} \, n! + \sum_{i=1}^{b} n^{d + s + 2i - 1}$$
- **Commuted order ($B$ then $\chi$):**
  $$M_{B\text{-first}} = \sum_{i=1}^{b} n^{d + (n-s) + 2i - 1} + n^{d} \, n!$$

Empirical verification in our PyTorch benchmark shows a sharp crossover depending on $(n, b, s)$:

| Case | Paper ($\chi$ first) mults | Commuted ($B$ first) mults | Winner |
|---|---|---|---|
| `SO(3)` $(k=5, l=4, d=1, b=1, s=1)$ | 189 | **99** | $B$-first (1.9× fewer) |
| `SO(3)` $(k=5, l=6, d=1, b=2, s=3)$ | 3,888 | **108** | $B$-first (36.0× fewer) |
| `SO(3)` $(k=7, l=6, d=1, b=3, s=3)$, batch 16 | 35,235 (2.234 ms) | **837 (0.771 ms)** | $B$-first (**42.1× fewer, 2.9× faster**) |
| `SO(4)` $(k=6, l=2, d=0, b=1, s=0)$ | **388** | 1,048 | **Paper order** (2.7× fewer) |

When $s$ is small and $n$ is large, $\chi$ dramatically shrinks the tensor ($n^{n-s} \to n!/(n-s)!$), so the paper's order wins. When $s$ is large or $b \ge 1$ for small $n$, contracting $B$ first avoids multiplying $n!$ by $n^{2b}$ and also avoids expanding intermediate tensor order from $k$ to $k + s - (n-s)$. Our implementation exposes `contract_before_chi="auto"` to pick the strictly cheaper order automatically.

### 3.3. **Cost Model Ignores Memory & Real-World Dispatch**
Appendix C treats `FACTOR`, `PERMUTE`, and all top-row copy/scatter operations as zero-cost. In practice:
- Materializing the output tensor of shape $(\mathbb{R}^n)^{\otimes l}$ still takes $\Omega(n^l)$ memory bandwidth (for $t$ top-row pairs, only $n^{l-t}$ entries are non-zero, so dense materialization wastes a factor of $n^t$!).
- For small tensors (e.g., $n \le 4, k=l=4$, batch=1), Python/PyTorch kernel launch overhead makes Algorithm 1 slightly slower than a single BLAS GEMV (`0.08 ms` vs `0.04 ms`). The massive wall-clock speedups appear once $n$ or batch size grows (e.g., **75.9× faster** than dense at $n=8, k=l=4$).
- The paper focuses on a *single* spanning-set element; in real neural networks, layers combine *all* $(k+l-1)!!$ diagrams (which grows super-exponentially with $k+l$) across channels $C_{\mathrm{in}} \to C_{\mathrm{out}}$, and Brauer spanning sets are **overparameterized** when $n < k + l - 1$ (linear dependencies are not removed).

### 3.4. **Exact Typos & Minor Errors Found in `arXiv:2304.14165`**

| Location | In Paper | Should Be |
|---|---|---|
| Theorem 2.8 (`brauerSp(n)functor`) | $\mathrm{Hom}_{\mathcal{C}(Sp(n))}(\Phi(k), \Phi(l))$ | $(X(k), X(l))$; domain is $\mathcal{B}(-n)$ for strict functoriality |
| Theorem 2.9 (`brauerSO(n)functor`) | "for any objects $k, l$ of $\mathcal{B}(n)$" | $\mathcal{BG}(n)$ |
| Theorem 2.9 (`brauerSO(n)functor`) | $\mathrm{Hom}_{\mathcal{C}(SO(n))}(\Phi(k), \Phi(l))$ | $(\Psi(k), \Psi(l))$ |
| Theorem 2.9 (`brauerSO(n)functor`) | $d_\alpha \mapsto H_\beta$ | $d_\alpha \mapsto H_\alpha$ |
| Appendix C.3 (`SO(n)` Step 1 additions) | $\frac{n!}{(n-s)! - 1}(n-s)!$ | $\frac{n!}{(n-s)!}((n-s)! - 1)$ |
| Appendix C.3 (`SO(n)` Step 2) | $O(n^{k+s-(n-s)-1})$ stated unconditionally | Holds for $b \ge 1$; cost is $0$ when $b=0$ |
| Appendix E Step 1 & Step 3 | "bottom/top row **pair** diagram" | "bottom/top row **block** diagram" (blocks can have any size in $S_n$) |
| Appendix E Step 2 | $\sum_{j=i}^{d} \lvert D_j^U \rvert$ | $\sum_{j=1}^{d} \lvert D_j^U \rvert$ |
| Appendix E Step 2 & 3 | Product index $n$ shadows vector-space dimension $n$ | Use distinct index (e.g., $r$ or $p$) |
| Appendix D.1 / D.2 worked examples | Fig. 2a uses `through_order="top"` | Consistent, but implicit; Appendix E Fig. 6 uses `through_order="bottom"` |

---

## 4. Verification Summary (PyTorch Implementation)

All claims and worked examples were implemented and verified on CPU with PyTorch 2.16.0 (`190/190` pytest tests passing; plus `51/51` CUDA Triton + fusion + hybrid + layer checks verified live on a Google Colab Tesla T4, and fused FP64 CUDA `v3b` verified live on NVIDIA L4). Every erratum E1–E10 in Section 3.4 has a 1-to-1 regression test in [`tests/test_errata.py`](tests/test_errata.py); see [`TECHNICAL_NOTE.md`](TECHNICAL_NOTE.md) for Propositions 1–5, the 64D `Sp(4)` Williamson Moment-Lattice crown results (`§6.9`, 3-seed L4, fused FP64 CUDA `v3b` at `0.587–0.704 ms/step`), `e3nn 0.6.0` / `SympNet` / `HenonNet` comparisons, and fused Triton benchmarks.

- **Exact worked examples reproduced:**
  - Appendix D.1 $O(n)$ $(5,5)$-Brauer: $\sigma_k=(1524)$, $\sigma_l=(1342)$, `max_err = 0.00e+00`
  - Appendix D.2 $Sp(n)$ $(5,5)$-Brauer: $\sigma_k=(1524)$, $\sigma_l=(1342)$, `max_err = 0.00e+00`
  - Appendix D.3 $SO(3)$ $(4+5)\backslash 3$-Grood: $\sigma_k=(13524)$, $\sigma_l=(1432)$, `max_err = 8.88e-16`
  - Appendix E.0.1 $S_4$ $(5,4)$-partition: $\sigma_k=(13)(24)$, $\sigma_l=(14)$, `max_err = 4.44e-16`
- **Exhaustive diagram equivalence:** 30 `(group, n, k, l)` configurations (covering edge cases $k=0, l=0, b=0, t=0, d=0, s=0, s=n, n=1$) tested against explicit dense matrices $E_\beta, F_\beta, H_\alpha, E_\pi$ with batch & channel dimensions (`atol=1e-12`).
- **Equivariance & separation:** Random $O(n)$, $SO(n)$, $Sp(2m)$, $S_n$ elements verified for single diagrams, batched multi-channel `nn.Module` layers with equivariant bias, and `EquivariantMLP`s (`atol=1e-10`). Confirmed $H_\alpha$ is anti-equivariant under reflections ($\det=-1$), $F_\beta$ is not $O(2m)$-equivariant, and size-3 $S_n$ diagrams are not $O(n)$-equivariant.
- **Autograd & training:** `torch.autograd.gradcheck` passes in `float64` across all 4 groups (including both `SO(n)` orderings and both `Sp(n)` cap signs); dense-vs-Algorithm-1 parameter/input gradients agree to `1e-12`; synthetic `SO(3)` cross-product and `O(3)` invariant MLP tasks train to convergence.

### Empirical CPU Scaling Benchmarks (`float32`)

**$O(n)$, $(k=4, l=4, t=1, d=2, b=1)$, `batch_size=32`:**

| $n$ | Naive mults | Algo 1 mults | FLOP reduction | Algo 1 (ms) | Dense (ms) | `einsum` (ms) | Speedup vs Dense |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 65,536 | 64 | 1,024× | 0.132 | 0.105 | 0.359 | 0.8× |
| 6 | 1,679,616 | 216 | 7,776× | 0.144 | 1.208 | 0.376 | **8.4×** |
| 8 | 16,777,216 | 512 | 32,768× | 0.300 | 22.806 | 0.549 | **75.9×** |
| 10 | 100,000,000 | 1,000 | 100,000× | 0.356 | OOM (>64M) | 0.801 | — |

**$O(n)$, $(k=4, l=4, t=2, d=0, b=2)$, `batch_size=16`:**

| $n$ | Naive mults | Algo 1 mults | FLOP reduction | Algo 1 (ms) | Dense (ms) | `einsum` (ms) | Speedup vs Dense |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 65,536 | 68 | 964× | 0.169 | 0.064 | 0.250 | 0.4× |
| 6 | 1,679,616 | 222 | 7,566× | 0.207 | 0.782 | 0.282 | **3.8×** |
| 8 | 16,777,216 | 520 | 32,264× | 0.300 | 21.235 | 0.300 | **70.7×** |
| 12 | 429,981,696 | 1,740 | 247,116× | 0.523 | OOM (>64M) | 0.519 | — |

**$SO(3)$ contraction ordering, $(k=7, l=6, t=1, d=1, b=3, s=3)$, `batch_size=16`:**
- Paper order ($\chi$ then $B$): 35,235 mults, **2.234 ms**
- Commuted order ($B$ then $\chi$): 837 mults, **0.771 ms** (**42.1× fewer mults, 2.9× faster**)
