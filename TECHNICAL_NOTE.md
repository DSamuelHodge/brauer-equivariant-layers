# Making Brauer Diagrammatic Equivariant Layers Exact, Differentiable, and Scalable in PyTorch

**Author:** D. Samuel Hodge  
**Repository:** `DSamuelHodge/brauer-equivariant-layers` (Apache-2.0)  
**Primary Source Analyzed:** Edward Pearce-Crump, *An Algorithm for Computing with Brauer’s Group Equivariant Neural Network Layers*, `arXiv:2304.14165` (2023).  
**Format:** Hybrid mathematical–systems technical note (structured with `DSamuelHodge/paper-writing-templates`).

---

## Abstract

Diagrammatic factorizations evaluate classical-group equivariant maps $(\mathbb{R}^n)^{\otimes k} \to (\mathbb{R}^n)^{\otimes l}$ for $O(n)$, $Sp(2m)$, $SO(n)$, and $S_n$ through a planar normal form. Turning Pearce-Crump's single-diagram algorithm into an exact, trainable PyTorch layer exposes four gaps left open by the paper's definitions and cost model: an omitted orientation and cap-sign convention in the symplectic functor, a suboptimal $SO(n)$ contraction order, no strictly $Sp(2m)$-invariant nonlinearity for positive tensor orders, and waste from overcomplete spanning sets and dense top-pair outputs. We address all four via **diagrammatic execution hygiene**: preserving orientation signs, algebraic commutation, and compact structure across forward and backward passes. We prove the $Sp(2m)$ sign correction, the $SO(n)$ contraction-order crossover, exact $Sp(2m)$-equivariance of a matrix-free symplectic Gram activation, and analytical loop/cycle Gram inner products, paired with differentiable `Safe-SVD` basis reduction and sparse top-pair outputs. The result bridges categorical equivariance theory and differentiable tensor computation.

---

## 1. Introduction

### 1.1 Setting and Structural Gaps

Equivariant linear layers on tensor powers $(\mathbb{R}^n)^{\otimes k} \to (\mathbb{R}^n)^{\otimes l}$ for the classical groups $G \in \{O(n), Sp(2m), SO(n), S_n\}$ are spanned by diagrammatic operators indexed by Brauer diagrams ($O(n), Sp(2m)$), Brauer and $(l+k)\backslash n$-Grood diagrams ($SO(n)$), and set-partition diagrams with at most $n$ blocks ($S_n$) (Pearce-Crump, 2022b; 2023). Algorithm 1 (`MATRIX-MULT`) of Pearce-Crump (2023) factors each diagram vertically as $d = \sigma_l \circ d_{\mathrm{planar}} \circ \sigma_k$ and evaluates the planar middle factor via a Kronecker product of local operations, reducing naive $O(n^{l+k})$ multiplication to $O(n^{k-1})$ for $O(n)/Sp(2m)$ and exploiting the $n!$ sparsity of the Levi-Civita operator $\chi$ for $SO(n)$.

This single-diagram factorization is mathematically clean, yet four structural obstructions appear as soon as one builds a *correct, differentiable, multi-layer* neural network from it:

1. **Symplectic orientation and cap-sign defect.** Definition A.2 of `arXiv:2304.14165` leaves the vertex ordering inside same-row pairs unspecified and assigns identical $\epsilon_{r,u}$ tensors to both top cups and bottom caps. Because $\epsilon$ is skew-symmetric, arbitrary string dragging flips operator signs and violates the strict snake identity of Theorem 2.8.
2. **Suboptimal $SO(n)$ contraction ordering.** Section 3.3 and Appendix B.3 prescribe applying the Levi-Civita operator $\chi$ before bottom-row pair contractions $B_b, \dots, B_1$. Those operators act on disjoint tensor axes and commute; when $n$ is small and top free vertices $s$ are numerous, $\chi$-first multiplies $n!$ by $n^{2b}$ needlessly.
3. **Absence of a symplectic-invariant nonlinearity.** Multi-layer $O(n)/SO(n)$ networks obtain nonlinear expressivity by gating tensors with Frobenius norms. Because $g^T g \neq I$ for general $g \in Sp(2m)$, norm-gating destroys exact $Sp(2m)$-equivariance for any layer order $l > 0$.
4. **Overcomplete spanning sets and dense output waste.** When $n < k + l - 1$, Brauer and Grood spanning sets are linearly dependent, and their integer Gram spectra contain exact duplicate and zero singular values that break standard SVD backpropagation. Separately, dense materialization of $t$ top-row pairs allocates $n^l$ entries where only $n^{l-t}$ are non-zero.

### 1.2 Main Results

The unifying pivot across all four obstructions is **diagrammatic execution hygiene**: preserving orientation invariants, commuting disjoint operators to their cheapest order, and deferring dense expansion and redundant basis elements throughout both forward and backward passes. Under the conventions of §2, we establish four core results (precise statements in §§4–5):

- **Proposition 1 (Symplectic orientation and sign, proved).** In the canonical symplectic basis $(1, 1', \dots, m, m')$, fixing left-to-right ordering $r_p < u_p$ inside every same-row pair makes `FACTOR` sign-preserving; using identical $\epsilon_{r,u}$ on cups and caps gives loop $+n$ and snake $-I$, whereas negating bottom caps gives loop $-n$ and snake $+I$, realizing the strict monoidal functor $X : \mathcal{B}(-n) \to \mathcal{C}(Sp(n))$.
- **Proposition 2 ($SO(n)$ contraction-order crossover, proved).** For any $(l+k)\backslash n$-diagram with parameters $(d, b, s)$, the operators $\chi$ and $B_b, \dots, B_1$ commute, and contracting $B$ before $\chi$ requires strictly fewer multiplications whenever $M_{B\text{-first}}(n, b, d, s) < M_{\chi\text{-first}}(n, b, d, s)$ (§4.2). Neither order dominates globally.
- **Proposition 3 (Exact symplectic Gram activation, proved).** For any even $n = 2m$, order $k \ge 1$, and channels $C$, the cross-channel Gram matrix $S_{c,c'} = \langle X_c, \Omega^{\otimes k} X_{c'} \rangle$ is strictly $Sp(n)$-invariant, computable matrix-free in $O(k C n^k)$ operations, and any channel-wise multiplicative gate built from $S$ is strictly $Sp(n)$-equivariant and nonlinear (for $C \ge 2$ or even $k$).
- **Proposition 4 (Analytical diagram Gram inner products, proved).** For $O(n)$ and $S_n$, the Frobenius inner product of two diagram matrices equals $n^{\lvert \pi_i \vee \pi_j \rvert}$ (connected components of their join); for $Sp(n)$, it factorizes over alternating cycles as a product of $2 \times 2$ symplectic-block traces. Both evaluate in $O(k+l)$ time without materializing $n^{l+k}$-element matrices.

### 1.3 Contributions

1. **Formal audit and errata** of `arXiv:2304.14165`, resolving the $Sp(2m)$ sign/ordering convention (Proposition 1) and documenting ten typos and implicit conventions (Appendix A).
2. **Exact `auto` contraction scheduling** for $SO(n)$ (Proposition 2), cutting multiplications by up to $42.1\times$ and latency by $2.9\times$ in the $B$-first regime while preserving the paper's order where $\chi$-first wins.
3. **Exact `SymplecticInvariantActivation`** (Proposition 3), enabling deep nonlinear $Sp(2m)$-equivariant layers and Hamiltonian neural networks evaluated on a 3-particle coupled $Sp(4)$ system alongside $SO(3)$ chiral-force tasks.
4. **Numerically hardened `Safe-SVD` minimal-basis reduction and sparse top-pair outputs** (Proposition 4), removing redundant diagrams from both parameters and forward execution, eliminating `NaN` gradients on degenerate spectra, and avoiding $n^t$ output expansion.
5. **Verified open-source PyTorch library and notebooks** (`133/133` unit tests, CPU benchmarks, and four one-click Colab notebooks supporting CUDA with CPU fallback).

### 1.4 Related Work

**Ground.** This work builds directly on the spanning sets of Pearce-Crump (2022b, `arXiv:2212.08630`), the monoidal-category Algorithm 1 of Pearce-Crump (2023, `arXiv:2304.14165`), and the $S_n$ diagram-basis algorithm of Godfrey et al. (2023) (as cited and recovered in Appendix E of `arXiv:2304.14165`).

**Differentiate.** Existing accounts treat single-diagram linear evaluation in exact arithmetic under an idealized cost model that omits dispatch overhead, memory bandwidth of dense outputs, gradient stability of basis reduction, and nonlinear activations for non-compact groups such as $Sp(2m)$.

**Selective pull.** We keep Pearce-Crump's planar normal form and non-crossing through-block identity intact (avoiding the crossed transfer step of Godfrey et al.), while intervening strictly at the points where theoretical functoriality meets differentiable tensor execution: orientation-preserving factorization, operator commutation, symplectic-invariant gating, and rank-revealing basis selection. We do not compare against irreducible-representation frameworks (e.g., spherical harmonics / Clebsch–Gordan networks), which target a different basis representation.

### 1.5 Scope, Status Discipline, and Organization

Every mathematical claim is tagged **Proved** (established here by direct algebra), **Cited** (taken from `arXiv:2304.14165` as stated), **Numerical** (observed in computation only, never used as a proof hypothesis), or **Open** (not settled here). Table 1 summarizes all claims and their status.

| ID | Claim | Status | Location |
|---|---|---|---|
| C1 | Algorithm 1 correctness for $O(n), Sp(2m), SO(n), S_n$ | Cited (`arXiv:2304.14165`) + Numerical (`133/133` tests) | §2, §6.1 |
| P1 | $Sp(2m)$ pair ordering $r_p < u_p$ and `signed_cap` loop/snake signs | **Proved** | §4.1 |
| P2 | $SO(n)$ $\chi$/$B$ commutation and exact multiplication crossover | **Proved** | §4.2 |
| P3 | `SymplecticInvariantActivation` exact $Sp(2m)$-equivariance & matrix-free $\Omega^{\otimes k}$ | **Proved** | §4.3 |
| P4 | Exact analytical Gram formulas for $O(n), Sp(2m), S_n$ | **Proved** | §5.1 |
| E1 | Errata table (10 typos / implicit conventions in `arXiv:2304.14165`) | Audited against source | Appendix A |
| N1 | CPU scaling, $Sp(4)$ HNN/Dir, $SO(3)$ chiral forces, `Safe-SVD`, sparse outputs | **Numerical** (CPU) | §6 |
| N2 | Tesla T4 GPU reduced-basis, sparse-output & `torch.compile(inductor)` timings | **Numerical** (CUDA T4) | §6.4 |
| O1 | `benchmarks.ipynb` T4 scaling table, custom fused kernels, and $n > 9$ $SO(n)$ $\chi$ | **Open** | §7 |

**Organization.** §2 fixes global conventions, vertex indexing, and gauge choices. §3 illustrates the core pivot through the single-diagram factorization view. §4 proves Propositions 1–3 (sign hygiene, contraction order, and symplectic gating). §5 develops `Safe-SVD` vs standard SVD, analytical Gram reduction (Proposition 4), and sparse top-pair outputs. §6 reports empirical results probing each failure mode. §7 records scope, limitations, and open problems; §8 concludes. Appendix A lists the verified errata in `arXiv:2304.14165`.

---

## 2. Conventions, Notation, and Gauge Choices

This section fixes every indexing, sign, and numerical convention before use.

- **Tensor shapes.** Single-diagram inputs have shape `(*prefix, n, ..., n)` with $k$ trailing axes of length $n$ and output shape `(*prefix, n, ..., n)` with $l$ trailing axes. `nn.Module` layers insert a channel axis immediately before the tensor axes: `(B, C_in, n, ..., n) -> (B, C_out, n, ..., n)`.
- **Vertex indexing (internal 0-indexed).** Top (output) vertices are $0, \dots, l-1$; bottom (input) vertices are $l, \dots, l+k-1$. Paper examples use 1-indexed notation ($1, \dots, l$ top; $l+1, \dots, l+k$ bottom), selected via `one_indexed=True`.
- **Canonical block storage.** Each block is a sorted tuple of vertex indices; `blocks` is sorted by minimum vertex. In particular, every Brauer pair $(r, u)$ satisfies $r < u$.
- **Symplectic basis gauge.** For $Sp(n)$ ($n = 2m$ even), we use the basis $(1, 1', \dots, m, m')$ with skew-symmetric form $\Omega_{2p, 2p+1} = +1$, $\Omega_{2p+1, 2p} = -1$, and $0$ otherwise, so $\Omega^2 = -I_n$ and $g^T \Omega g = \Omega$ for all $g \in Sp(n)$.
- **Gauge flags (explicitly parameterized).**
  1. `signed_cap` (`False` literal Definition A.2 vs `True` strict $\mathcal{B}(-n)$ functor): flips the sign of bottom-row caps in $Sp(n)$ (§4.1).
  2. `through_order` (`"bottom"` matching Fig. 6 vs `"top"` matching Fig. 2a): controls left-to-right ordering of non-crossing through-blocks inside `FACTOR`.
  3. `contract_before_chi` (`False` paper order, `True` commuted order, `"auto"` minimum multiplication count): selects $SO(n)$ contraction order (§4.2).
  4. `sparse_output` (`False` dense $n^l$ materialization vs `True` compact `SparseTopPairOutput`): controls whether top-row pairs/blocks are expanded (§5.3).
  5. `reduce_basis` (`False` full spanning set vs `"safe_svd"`, `"svd"`, `"gram_safe_svd"`, `"gram_svd"`, `"gram_eigh"`): selects diagram subset reduction (§5.2).
- **Groups and spanning counts.** $O(n)$ and $Sp(n)$ use $(k+l-1)!!$ Brauer diagrams (even $k+l$); $SO(n)$ adds $\binom{l+k}{n}(l+k-n-1)!!$ $(l+k)\backslash n$-Grood diagrams when $l+k \ge n$ and $l+k-n$ is even; $S_n$ uses $\sum_{r=1}^{\min(n, k+l)} S(k+l, r)$ partition diagrams.

---

## 3. Observation: Where Idealized Factorization Breaks in Practice

This section isolates the central design observation—**diagrammatic execution hygiene**—before stating the formal propositions and implementation details.

Figure 1 contrasts the idealized paper pipeline with the hygienic execution pipeline implemented in `brauer_equivariant`. In the idealized view, a single diagram $d$ is factored into $\sigma_l \circ d_{\mathrm{planar}} \circ \sigma_k$, multiplied in exact arithmetic, and stored as a dense tensor. In real neural networks, every stage carries hidden structure that must be preserved or exploited:

```mermaid
flowchart LR
    A["Spanning Set D diagrams"] --> B["Safe-SVD / Gram Subset Selection (D -> r)"]
    B --> C["Orientation-Preserving FACTOR (r_p < u_p, free-vert order)"]
    C --> D{"Group / Diagram Type"}
    D -->|"SO(n) Grood"| E["Auto Commutation: min(chi-first, B-first)"]
    D -->|"O(n), Sp(n), S_n"| F["Bottom Contractions + Identity/Transfer"]
    E --> G{"sparse_output?"}
    F --> G
    G -->|"True"| H["Compact Core (skips n^t expansion)"]
    G -->|"False"| I["Dense Output -> Equivariant Activation (Sp: Gram-gated)"]
```

**Figure 1 (Pivot visual).** *Diagrammatic execution hygiene preserves orientation signs, algebraic commutation, basis minimality, and core compactness from spanning-set generation through nonlinear activation.*

Three interpretive figures accompany the repository notebooks:
- **Pivot visual (Figure 1 above):** contrasts idealized single-diagram execution with hygienic multi-layer execution.
- **Mechanism visual (Figure 2 in §4.2):** maps the $SO(n)$ $(n, b, s)$ contraction-order crossover between $\chi$-first and $B$-first.
- **Consequence / failure-mode visual:** notebook plots in `notebooks/physics_benchmarks.ipynb` (40-step $Sp(4)$ RK4 rollout & energy drift) and `notebooks/basis_sparse_compile.ipynb` (`Safe-SVD` basis compression and $n^t$ sparse memory savings).

---

## 4. Exact Algebraic Corrections and Equivariant Nonlinearity

This section proves Propositions 1–3: the symplectic orientation/sign rules, the $SO(n)$ contraction-order crossover, and exact symplectic-invariant gating.

### 4.1 Symplectic Ordering and Cap-Sign Correction (Proposition 1)

**Intuition.** Because the symplectic form satisfies $\Omega_{u,r} = -\Omega_{r,u}$, a Brauer pairing only specifies an *unordered* pair of vertices; fixing a canonical orientation turns a sign-ambiguous expression into a well-defined linear map.

**Proposition 1 (Proved).** *Let $n = 2m$ be even, $\Omega$ the canonical symplectic form of §2, and $\beta$ a $(k, l)$-Brauer diagram stored with $r_p < u_p$ for every pair $(r_p, u_p) \in \beta$. Define $F_\beta^{(\mathrm{lit})}$ using $\Omega_{r_p, u_p}$ on all same-row pairs (literal Definition A.2) and $F_\beta^{(\mathrm{sgn})}$ by additionally multiplying each bottom-row cap by $-1$ (equivalently using $\Omega_{u_p, r_p}$). Then:*
1. *Swapping $r_p \leftrightarrow u_p$ for a single same-row pair negates $F_\beta$; therefore `FACTOR` preserves $F_\beta$ if and only if the number of orientation inversions across same-row pairs is even (in particular, always when left-to-right pair ordering is preserved).*
2. *Under literal Definition A.2, the single loop and snake satisfy*
   $$\mathrm{cap} \circ \mathrm{cup} = +n, \qquad (\mathrm{cap} \otimes I)(I \otimes \mathrm{cup}) = \Omega^2 = -I_n.$$
3. *Under `signed_cap=True` ($F_\beta^{(\mathrm{sgn})}$), the loop and snake satisfy*
   $$\mathrm{cap} \circ \mathrm{cup} = -n, \qquad (\mathrm{cap} \otimes I)(I \otimes \mathrm{cup}) = -\Omega^2 = +I_n,$$
   *giving the strict signed Brauer functor $X : \mathcal{B}(-n) \to \mathcal{C}(Sp(n))$.*

*Proof.* (1) follows immediately from antisymmetry $\Omega_{u_p, r_p} = -\Omega_{r_p, u_p}$ applied factorwise to the Kronecker product defining $F_\beta$. (2) For the cup $\sum_{a,b} \Omega_{a,b} e_a \otimes e_b$ and literal cap $x_a \otimes x_b \mapsto \Omega_{a,b}$, the loop evaluates to $\sum_{a,b} \Omega_{a,b}^2 = \sum_{p=0}^{m-1} ((+1)^2 + (-1)^2) = 2m = n$. For the snake, the $(i, j)$ entry is $\sum_a \Omega_{i,a} \Omega_{a,j} = (\Omega^2)_{ij} = -\delta_{ij}$ since each $2 \times 2$ block $J_2 = \begin{pmatrix}0&1\\-1&0\end{pmatrix}$ satisfies $J_2^2 = -I_2$. (3) Negating the bottom cap multiplies both compositions by $-1$, giving loop $-n$ and snake $+I_n$. $\square$

*Remark (scope).* Both `signed_cap=False` and `signed_cap=True` produce strictly $Sp(n)$-equivariant operators because negation preserves $\mathrm{Hom}_{Sp(n)}$. The difference matters strictly for categorical composition (snake/loop identities) and inter-diagram sign coherence.

### 4.2 $SO(n)$ Contraction-Order Crossover (Proposition 2)

**Intuition.** In a planar $(l+k)\backslash n$-diagram, the $n$ free vertices (acted on by $\chi$) and the $2b$ bottom-pair vertices (contracted by $B_b, \dots, B_1$) are completely disjoint. Contracting $B$ first reduces the leading factor $n^{2b+d}$ multiplying $n!$ down to $n^d$, at the cost of running each $B_i$ before $\chi$ maps $n - s$ input axes to $s$ output axes.

**Proposition 2 (Proved).** *Let $d_{\mathrm{planar}}$ be a planar $(l+k)\backslash n$-diagram with $d$ through-pairs, $b$ bottom pairs, and $s$ top free vertices (so $n - s$ bottom free vertices). Then $\chi$ and $B_b, \dots, B_1$ commute, and their exact scalar multiplication counts are:*
$$M_{\chi\text{-first}} = n^{2b+d} \, n! + \sum_{i=1}^{b} n^{d + s + 2i - 1}, \qquad M_{B\text{-first}} = \sum_{i=1}^{b} n^{d + (n-s) + 2i - 1} + n^{d} \, n!.$$
*In particular, $B$-first strictly beats $\chi$-first whenever*
$$n^d \, n! \, (n^{2b} - 1) > \sum_{i=1}^{b} n^{d + 2i - 1} \left(n^{n-s} - n^{s}\right).$$

*Proof.* Disjoint-axis operators commute on tensor products by bilinearity of the Kronecker product. For $\chi$-first, Step 1 applies $\chi$ ($n!$ non-zeros) independently over all $n^{2b+d}$ leading index tuples, then Step 2 contracts $B_b, \dots, B_1$ one pair at a time, leaving $d + s + 2(i-1)$ trailing spectator axes plus one contracted index of size $n$ at step $i$. For $B$-first, Step 1 contracts $B_b, \dots, B_1$ with $n - s$ bottom free axes present instead of $s$, and Step 2 applies $\chi$ over only $n^d$ leading tuples. Subtracting yields the crossover inequality. $\square$

```mermaid
flowchart TD
    Q{"b == 0?"}
    Q -->|"Yes"| C0["Only chi runs (orders identical)"]
    Q -->|"No"| R{"M_{B-first} < M_{chi-first}?"}
    R -->|"Yes (e.g. small n, large s, b >= 1)"| B1["Contract B_b..B_1 first, then chi"]
    R -->|"No (e.g. large n, small s)"| C1["Paper order: chi first, then B_b..B_1"]
```

**Figure 2 (Mechanism).** *Automatic contraction-order rule implemented by `contract_before_chi="auto"` (`estimate_so_flops`).*

### 4.3 Exact Symplectic-Invariant Activation (Proposition 3)

**Intuition.** For $O(n)$ and $SO(n)$, tensor Frobenius norms are group-invariant, enabling norm-gating activations. For $Sp(2m)$, Euclidean norms fail invariance; the invariant replacement is the bilinear symplectic pairing $\omega(u, v) = u^T \Omega v$ lifted to order $k$ as $\Omega^{\otimes k}$.

**Proposition 3 (Proved).** *Let $n = 2m$ be even, $k \ge 1$, and $X \in \mathbb{R}^{C \times n^k}$ be a multi-channel tensor transforming channel-wise by $X_c \mapsto g^{\otimes k} X_c$ for $g \in Sp(n)$. Define the cross-channel symplectic Gram matrix $S(X) \in \mathbb{R}^{C \times C}$ by*
$$S_{c, c'}(X) = \langle X_c, \Omega^{\otimes k} X_{c'} \rangle,$$
*and let $\gamma : \mathbb{R}^{C \times C} \to \mathbb{R}^C$ be any smooth map. Then $\Phi(X)_c = \gamma_c(S(X)) \cdot X_c$ is strictly $Sp(n)$-equivariant. Moreover, applying $\Omega^{\otimes k}$ in the basis of §2 requires zero matrix allocations and $O(k C n^k)$ signed coordinate swaps.*

*Proof.* Since $g \in Sp(n)$ satisfies $g^T \Omega g = \Omega$, the Kronecker property gives $(g^{\otimes k})^T \Omega^{\otimes k} g^{\otimes k} = (g^T \Omega g)^{\otimes k} = \Omega^{\otimes k}$. Hence
$$S_{c, c'}(g^{\otimes k} X) = \langle g^{\otimes k} X_c, \Omega^{\otimes k} g^{\otimes k} X_{c'} \rangle = \langle X_c, \Omega^{\otimes k} X_{c'} \rangle = S_{c, c'}(X).$$
Because each scalar gate $\gamma_c(S(X))$ is $Sp(n)$-invariant and $g^{\otimes k}$ is linear, $\Phi(g^{\otimes k} X)_c = \gamma_c(S(X)) (g^{\otimes k} X_c) = g^{\otimes k} \Phi(X)_c$. In the basis $(1, 1', \dots, m, m')$, $(\Omega v)_{2p} = v_{2p+1}$ and $(\Omega v)_{2p+1} = -v_{2p}$, so applying $\Omega$ along each of the $k$ axes is a signed swap of adjacent pairs. $\square$

*Remark (scope).* For $C = 1$ and odd $k$, $\Omega^{\otimes k}$ is skew-symmetric so $S_{0,0} = 0$ identically and the gate reduces to a constant scaling. Multi-channel hidden layers ($C \ge 2$) or even $k$ provide non-trivial nonlinear gating. In `SymplecticInvariantActivation`, we apply `torch.asinh(S)` prior to gating to bound large bilinear magnitudes smoothly while preserving odd orientation sign.

---

## 5. Minimal-Basis Reduction (`Safe-SVD` vs `SVD`) and Sparse Top-Pair Outputs

When $n < k + l - 1$, Brauer and Grood spanning sets are overcomplete; separately, dense output expansion wastes a factor of $n^t$ on top-row pairs. This section introduces analytical Gram computation, `Safe-SVD` minimal-basis selection, and compact `SparseTopPairOutput`.

### 5.1 Analytical Diagram Gram Matrices (Proposition 4)

**Proposition 4 (Proved).** *Let $d_i, d_j$ be two $(k, l)$-diagrams on the same $l + k$ vertices.*
1. *For $O(n)$ and $S_n$, letting $d_i \vee d_j$ denote the join partition (connected components of $d_i \cup d_j$), the Frobenius inner product of their matrix realizations satisfies*
   $$\langle E_{d_i}, E_{d_j} \rangle_F = n^{\lvert d_i \vee d_j \rvert}.$$
2. *For $Sp(n)$ ($n = 2m$), the 2-regular multigraph $d_i \cup d_j$ decomposes into alternating cycles. Orienting each edge as $+J_2$ (same-row $r < u$, negated on bottom caps if `signed_cap=True`), $-J_2$ (reversed), or $I_2$ (through-row), the trace of each cycle equals $m \cdot \mathrm{tr}_2(M_{\mathrm{cycle}})$ (zero for odd $J_2$-count, $\pm n$ for even $J_2$-count), and $\langle F_{d_i}, F_{d_j} \rangle_F$ is the product over all cycles.*

*Proof.* (1) $E_{d_i}(x) E_{d_j}(x) \in \{0, 1\}$ equals $1$ if and only if the index assignment $x \in \{0, \dots, n-1\}^{l+k}$ is constant on every block of $d_i$ and every block of $d_j$, equivalently on every block of the join $d_i \vee d_j$. There are $n^{\lvert d_i \vee d_j \rvert}$ such assignments. (2) Since $\Omega$ is block-diagonal with $m$ identical copies of $J_2$, the sum over indices around any alternating cycle factors into $m$ identical $2 \times 2$ matrix-product traces, and disjoint cycles multiply independently. $\square$

For $SO(n)$ (mixing Brauer and Levi-Civita Grood diagrams), `compute_diagram_gram` falls back cleanly to exact dense Frobenius inner products.

### 5.2 `Safe-SVD` vs Standard SVD and Pivoted Subset Selection

Naive `torch.linalg.svd` suffers from three practical hazards on diagrammatic matrices: (i) standard SVD backward divides by $\sigma_i^2 - \sigma_j^2$, producing `NaN` gradients on the exact duplicate and zero singular values characteristic of integer Gram spectra; (ii) driver compatibility differs across devices (`driver="gesdd"` is rejected as an explicit argument on CPU in PyTorch 2.16, while `gesvd`/`gesvdj` are CUDA-only); and (iii) falling back naively to Gram eigendecomposition $G = M M^T$ squares the matrix, degrading precision from $\varepsilon_{\mathrm{mach}}$ to $\sqrt{\varepsilon_{\mathrm{mach}}} \approx 1.5 \times 10^{-8}$ in `float64`.

`safe_svd` (`brauer_equivariant/basis.py`) addresses these via:
1. Finite-input checks and zero/empty short-circuits.
2. Optional `float64` promotion and infinity-norm scaling $A / \|A\|_\infty$ prior to factorization.
3. A PyTorch-valid driver fallback chain: `None` (LAPACK default) on CPU; `None -> gesvd -> gesvdj` on CUDA; then deterministic jittered SVD; then Gram `eigh` only as a last resort.
4. A custom autograd backward (`_SafeSVDFunction`) replacing $1/(\sigma_j^2 - \sigma_i^2)$ with the Lorentzian-damped reciprocal $d / (d^2 + \delta^2)$ so gradients remain strictly finite on repeated or zero singular values.

Once the numerical rank $r$ is determined, `reduce_diagram_basis` runs **pivoted Cholesky subset selection** to pick $r$ actual diagrams from the original spanning set. Because the selected basis consists of true diagrams rather than dense linear combinations, `EquivariantLinear(..., reduce_basis="safe_svd")` cuts **both** parameter count and Algorithm 1 diagram evaluations from $D$ down to $r$.

### 5.3 Sparse Top-Pair Outputs

Setting `sparse_output=True` on `planar_mult`, `CompiledDiagramPlan`, or `matrix_mult` stops immediately after the through-block step and returns a `SparseTopPairOutput` wrapping the compact core tensor of shape `(*prefix, n, ..., n)` with $l - 2t$ axes (Brauer/Grood) or $d$ axes ($S_n$). Callers can materialize the dense tensor on demand via `.to_dense()` or compute exact Frobenius inner products $\langle \mathrm{to\_dense}(), T \rangle$ directly via `.inner_product(T)` without ever allocating the dense $n^l$ buffer.

---

## 6. Empirical Results

All numbers below are **Numerical** evidence measured on CPU with PyTorch `2.16.0+cpu` (`float32` unless noted), with Direction #2 GPU comparisons (§6.4) additionally measured on a Google Colab Tesla T4 (`PyTorch 2.14.1+cu130`). Verification and plotting scripts live in `examples/` and `notebooks/`.

### 6.1 Exactness, Worked Examples, and Test Suite

The full test suite passes **133/133 checks** (`pytest`, 15.97s), covering:
- All four worked examples from `arXiv:2304.14165` Appendices D & E with exact cycle notation: $O(n)$ D.1 (`max_err = 0.00e+00`), $Sp(n)$ D.2 (`0.00e+00`), $SO(3)$ D.3 (`8.88e-16`), and $S_4$ E.0.1 (`4.44e-16`).
- Exhaustive dense parity across 30 `(group, n, k, l)` configurations (`atol=1e-12`), functorial loop/snake identities for both `signed_cap` modes, random-element equivariance (`atol=1e-10`), `SO(3)` anti-equivariance under reflections, `SymplecticInvariantActivation` equivariance and nonlinearity, analytic vs dense Gram parity, `SparseTopPairOutput` parity, and `torch.autograd.gradcheck` across all four groups plus `safe_svd`.

### 6.2 Single-Diagram Scaling and $SO(n)$ Crossover

From `examples/demo_and_benchmark.py` (`float32`, CPU):

| Experiment | Naive mults | Algo 1 mults | Algo 1 (ms) | Dense (ms) | Speedup |
|---|---:|---:|---:|---:|---:|
| $O(4)$, $(4,4)$, `[t=1,d=2,b=1]`, $B=32$ | 65,536 | 64 | 0.132 | 0.105 | 0.8× |
| $O(6)$, $(4,4)$, `[t=1,d=2,b=1]`, $B=32$ | 1,679,616 | 216 | 0.144 | 1.208 | **8.4×** |
| $O(8)$, $(4,4)$, `[t=1,d=2,b=1]`, $B=32$ | 16,777,216 | 512 | 0.300 | 22.806 | **75.9×** |
| $O(10)$, $(4,4)$, `[t=1,d=2,b=1]`, $B=32$ | 100,000,000 | 1,000 | 0.356 | skipped (>64M) | — |

On $SO(n)$ Grood diagrams, both regimes predicted by Proposition 2 appear cleanly:

| Case | $\chi$-first mults | $B$-first mults | Empirical Latency | Winner |
|---|---:|---:|---|---|
| `SO(3)` $(k=5, l=4, d=1, b=1, s=1)$ | 189 | **99** | — | $B$-first (1.9× fewer) |
| `SO(3)` $(k=5, l=6, d=1, b=2, s=3)$ | 3,888 | **108** | — | $B$-first (36.0× fewer) |
| `SO(3)` $(k=7, l=6, d=1, b=3, s=3)$, $B=16$ | 35,235 | **837** | 2.234 ms vs **0.771 ms** | $B$-first (**42.1× fewer, 2.9× faster**) |
| `SO(4)` $(k=6, l=2, d=0, b=1, s=0)$ | **388** | 1,048 | — | **$\chi$-first** (2.7× fewer) |

### 6.3 Physics Tasks: $Sp(4)$ Hamiltonian Dynamics and $SO(3)$ Chiral Forces

From `examples/physics_benchmarks.py` and `notebooks/physics_benchmarks.ipynb` (`float32`, CPU).

**$Sp(4)$ 3-particle coupled symplectic Hamiltonian.** $H(z_1, z_2, z_3) = \log(1 + \omega_{12}^2) + \sin(\omega_{23}) + 0.5\log(1 + \omega_{13}^2)$, where $\omega_{ab} = z_a^T \Omega z_b$ and $\dot{z}_a = \Omega \nabla_{z_a} H(z)$ (skew-symmetric coupling conserves both $H(z)$ and $\sum_a \|z_a\|^2$). Integrated with RK4 for 40 steps ($T = 2.0$, $\Delta t = 0.05$):

| Model | Params | Time (s) | ID MSE | $g$-OOD MSE | Equiv RMSE | Rollout MSE | Energy Drift |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Brauer Sp(4) HNN`** | **449** | 7.45 | **`1.02e-02`** | **`2.79e-02`** | **`1.64e-06`** | **`2.01e-02`** | **`4.84e-02`** |
| **`Brauer Sp(4) Dir`** | 1,152 | 4.07 | **`1.24e-01`** | **`3.99e-01`** | **`3.27e-06`** | **`1.80e-01`** | **`5.98e-01`** |
| `Plain HNN` | 1,505 | 1.94 | `2.25e+00` | `4.41e+00` | `2.66e+00` | `2.16e+00` | `3.65e+00` |
| `Plain MLP` | 1,868 | 1.27 | `2.89e+00` | `1.10e+01` | `3.54e+00` | `5.66e+00` | `5.81e+00` |

`Brauer Sp(4) Dir` uses `EquivariantMLP("Sp", 4, [1,1,1,1], [3,8,8,3])` with our new `SymplecticInvariantActivation` and no Hamiltonian energy wrapper, yet still beats both unconstrained baselines by 12–31× on rollout MSE. For $Sp(4)$, absolute $g$-OOD MSE slightly exceeds ID MSE only because non-orthogonal $g \in Sp(4)$ elements rescale vector norms; equivariance RMSE stays at $\sim 10^{-6}$.

**$SO(3)$ nonlinear chiral forces ($N_{\mathrm{train}} = 128$).**

| Task | Model | Params | ID MSE | $g$-OOD MSE | Equiv RMSE |
|---|---|---:|---:|---:|---:|
| Saturated cross $\frac{u \times v}{1 + \|u \otimes v\|_F}$ | `Brauer [2,1,1]` | 12 | `2.44e-03` | `2.44e-03` | `8.77e-08` |
| Saturated cross | **`Brauer [2,2,1]`** | **20** | **`6.03e-04`** | **`6.03e-04`** | **`7.96e-08`** |
| Saturated cross | `Plain MLP` | 2,979 | `3.92e-03` | `4.69e-03` | `8.16e-02` |
| Biot-Savart $\frac{v \times r}{(1 + \|r\|^2)^{3/2}}$ | **`Brauer SO(3) [2,2,1]`** | **32** | **`2.25e-03`** | **`2.25e-03`** | **`1.07e-07`** |
| Biot-Savart | `Brauer O(3) [2,2,1]` | 28 | `5.02e-02` | `5.02e-02` | `0.00e+00` |
| Biot-Savart | `Plain MLP` | 3,411 | `2.84e-03` | `3.46e-03` | `6.60e-02` |

Retaining an order-2 hidden layer (`[2, 2, 1]`) gives the norm gate access to $\|u \otimes v\|_F$ rather than only $\|u \times v\|$, cutting saturated cross-product MSE by 4.0× over `[2, 1, 1]` and 6.5× (ID) / 7.8× ($g$-OOD) over a 2,979-param MLP. On Biot-Savart from raw `[r ⊗ r, r ⊗ v]`, `O(3)` outputs identically zero because no $(2, 1)$-Brauer diagrams exist.

### 6.4 Basis Reduction (`Safe-SVD` vs `SVD`), Sparse Top-Pairs, and `torch.compile` (CPU vs Tesla T4)

From `examples/bench_direction2.py` and `notebooks/basis_sparse_compile.ipynb`, measured both locally on CPU (`PyTorch 2.16.0+cpu`) and on a Google Colab **Tesla T4** (`PyTorch 2.14.1+cu130`). `reduce_diagram_basis` runs on CPU by default and yields identical ranks and backward safety in both environments (`Repeated/zero SV backward finite: standard=False | safe_svd=True`).

| Layer | Full $D$ | Minimal $r$ | Param Cut | CPU Full → Red. (Speedup) | T4 Full → Red. (Speedup) |
|---|---:|---:|---:|---:|---:|
| `O(2) (3,3)` | 15 | 10 | 33.3% | 1.613 → 1.220 ms (**1.32×**) | 2.198 → 1.772 ms (**1.24×**) |
| `O(2) (4,4)` | 105 | 35 | **66.7%** | 13.046 → 4.373 ms (**2.98×**) | 25.556 → 5.868 ms (**4.36×**) |
| `O(3) (4,4)` | 105 | 91 | 13.3% | — | — |
| `Sp(2) (2,2)` | 3 | 2 | 33.3% | — | — |
| `Sp(2) (3,3)` | 15 | 5 | **66.7%** | 3.001 → 1.319 ms (**2.27×**) | 15.358 → 5.359 ms (**2.87×**) |
| `SO(2) (2,2)` | 9 | 6 | 33.3% | 1.418 → 1.065 ms (**1.33×**) | 3.275 → 1.298 ms (**2.52×**) |

Notice that on the Tesla T4, cutting redundant diagrams delivers **super-linear** speedups on `O(2) (4,4)` (**4.36×** for a 3.00× diagram reduction) because eliminating 70 tiny GPU diagram evaluations removes launch and synchronization overhead along with FLOPs. On small $n$, eager CPU can still outpace eager T4 for the same launch-bound reason.

- **Degenerate-spectrum backward:** On `diag(2, 2, 0)`, `standard_svd` produces `NaN` gradients; `safe_svd` returns strictly finite gradients.
- **Extreme `float32` scaling (`1e+22`, `1e-22`):** Both `standard_svd` and `safe_svd` achieved `0.00e+00` relative reconstruction error on both CPU (`2.16.0`) and Colab (`2.14.1`).
- **Gram `eigh` precision hazard (caught during testing):** When an early draft mistakenly triggered the `gram_eigh` fallback, squaring $M$ produced 34 spurious singular values in $[2.18 \times 10^{-8}, 2.04 \times 10^{-7}]$ on `O(2) (4,4)`, inflating detected rank from 35 to 69 under a `float64` `eps` threshold.
- **Sparse top-pair outputs** (`k=2, l=6, t=3, batch=8`): core size stays **32 B** while dense outputs grow from 131 KB to 32.0 MB (**4,096× to 1,000,000×** memory reduction):

| $n$ | Mem Ratio | CPU Dense → Sparse (Speedup) | T4 Dense → Sparse (Speedup) |
|---:|---:|---:|---:|
| 4 | 4,096× | 0.167 → 0.024 ms (**6.9×**) | 1.192 → 0.359 ms (**3.3×**) |
| 6 | 46,656× | 0.230 → 0.024 ms (**9.7×**) | 0.487 → 0.079 ms (**6.2×**) |
| 8 | 262,144× | 0.888 → 0.028 ms (**31.7×**) | 0.345 → 0.076 ms (**4.5×**) |
| 10 | **1,000,000×** | 4.034 → 0.030 ms (**135.8×**) | 0.624 → 0.030 ms (**20.5×**) |

  High T4 memory bandwidth narrows the dense-vs-sparse latency ratio at $n = 10$ (0.624 ms vs 4.034 ms on CPU), while preserving the exact **1,000,000×** VRAM savings.

- **`torch.compile`** (`O(6) (2,2), C=4->4, B=32`):

| Backend | Windows CPU (`2.16.0+cpu`) | Tesla T4 (`2.14.1+cu130`) |
|---|---|---|
| `eager` | `0.551 ms` | `0.518 ms` |
| `inductor` | unavailable (`cl` compiler not found) | **`0.222 ms` (`2.34×`)** |
| `aot_eager` | `1.238 ms` (`0.45×`) | `1.184 ms` (`0.44×`) |

  `aot_eager` slows down on both devices, confirming that kernel fusion in `inductor`—not Dynamo graph capture alone—drives the **2.34×** T4 speedup (despite a T4 SM-count warning disabling `max_autotune_gemm`).

---

## 7. Limitations and Open Problems

- **Super-exponential diagram count.** Even after minimal-basis reduction, the dimension of $\mathrm{Hom}_G((\mathbb{R}^n)^{\otimes k}, (\mathbb{R}^n)^{\otimes l})$ grows super-exponentially in $k + l$, limiting practical layers to modest tensor orders.
- **Levi-Civita cache ceiling.** Precomputing all $n!$ permutations in `levi_civita_indices` is currently capped at $n \le 9$ (`9! = 362,880`).
- **Remaining GPU / kernel items (Open).** Direction #2 T4 timings (`torch.compile(inductor)`, reduced-basis, and sparse top-pairs) are now recorded in §6.4; however, the single-diagram scaling table from `notebooks/benchmarks.ipynb` on Tesla T4 and custom fused Triton/CUDA kernels for small eager tensors remain open.
- **Small-tensor dispatch overhead (Open).** For $n \le 4$ and small batch sizes, eager PyTorch kernel-launch overhead negates Algorithm 1's asymptotic FLOP advantage; fused Triton/CUDA kernels remain unimplemented.
- **Symplectic activation completeness (Open).** We do not characterize whether Gram-matrix multiplicative gating is universally approximating over all smooth $Sp(2m)$-equivariant maps on $(\mathbb{R}^{2m})^{\otimes k}$ for arbitrary $k$ and $C$.
- **Exactness scope.** The library targets classical tensor-power equivariance only, not irreducible-representation (Clebsch–Gordan / spherical-harmonic) decompositions.

---

## 8. Conclusion

Pearce-Crump's planar diagrammatic factorization reduces single-diagram equivariant tensor multiplication dramatically in theory, yet deploying it as a correct, differentiable neural network layer hits four concrete obstructions: symplectic sign and ordering ambiguity, suboptimal $SO(n)$ contraction ordering, missing $Sp(2m)$-invariant nonlinearities, and overcomplete/dense execution waste. Applying **diagrammatic execution hygiene**—enforcing orientation-preserving factorization with `signed_cap` control, automatically commuting disjoint $SO(n)$ operators, gating $Sp(2m)$ tensors with matrix-free symplectic Gram invariants, and pairing `Safe-SVD` minimal-basis subset selection with sparse top-pair outputs—closes each gap cleanly and is backed by 133 passing tests, physics dynamics benchmarks, and reproducible Colab notebooks.

---

## Appendix A. Verified Errata and Implicit Conventions in `arXiv:2304.14165`

| Location | In Paper | Corrected / Explicit Statement |
|---|---|---|
| Theorem 2.8 (`brauerSp(n)functor`) | $\mathrm{Hom}_{\mathcal{C}(Sp(n))}(\Phi(k), \Phi(l))$ | $(X(k), X(l))$; domain is $\mathcal{B}(-n)$ for strict functoriality |
| Theorem 2.9 (`brauerSO(n)functor`) | "for any objects $k, l$ of $\mathcal{B}(n)$" | $\mathcal{BG}(n)$ |
| Theorem 2.9 (`brauerSO(n)functor`) | $\mathrm{Hom}_{\mathcal{C}(SO(n))}(\Phi(k), \Phi(l))$ | $(\Psi(k), \Psi(l))$ |
| Theorem 2.9 (`brauerSO(n)functor`) | $d_\alpha \mapsto H_\beta$ | $d_\alpha \mapsto H_\alpha$ |
| Appendix C.3 (`SO(n)` Step 1 additions) | $\frac{n!}{(n-s)! - 1}(n-s)!$ | $\frac{n!}{(n-s)!}((n-s)! - 1)$ |
| Appendix C.3 (`SO(n)` Step 2) | $O(n^{k+s-(n-s)-1})$ stated unconditionally | Holds for $b \ge 1$; cost is $0$ when $b=0$ |
| Appendix E Step 1 & Step 3 | "bottom/top row **pair** diagram" | "bottom/top row **block** diagram" |
| Appendix E Step 2 | $\sum_{j=i}^{d} \lvert D_j^U \rvert$ | $\sum_{j=1}^{d} \lvert D_j^U \rvert$ |
| Appendix E Step 2 & 3 | Product index $n$ shadows dimension $n$ | Use distinct index (e.g., $r$ or $p$) |
| Appendix D.1 / D.2 worked examples | Fig. 2a uses `through_order="top"` | Consistent, but implicit; App. E Fig. 6 uses `"bottom"` |

---

## References

1. Edward Pearce-Crump. *An Algorithm for Computing with Brauer’s Group Equivariant Neural Network Layers*. `arXiv:2304.14165`, 2023.
2. Edward Pearce-Crump. *Brauer’s Group Equivariant Neural Networks*. `arXiv:2212.08630` (ICML 2023), 2022.
3. Charles Godfrey, Michael G. Rawson, Davis Brown, and Henry Kvinge. *Fast Approximation of Similarity Functions with Applications to Permutation Equivariant Networks*. 2023 (cited via `arXiv:2304.14165`, Appendix E).
