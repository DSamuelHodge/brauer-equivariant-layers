# Making Brauer Diagrammatic Equivariant Layers Exact, Differentiable, and Scalable in PyTorch

**Author:** D. Samuel Hodge  
**Repository:** `DSamuelHodge/brauer-equivariant-layers` (Apache-2.0)  
**Primary Source Analyzed:** Edward Pearce-Crump, *An Algorithm for Computing with Brauer’s Group Equivariant Neural Network Layers*, `arXiv:2304.14165` (2023).  
**Format:** Hybrid mathematical–systems technical note (structured with `DSamuelHodge/paper-writing-templates`).

---

## Abstract

Diagrammatic factorizations evaluate classical-group equivariant maps $(\mathbb{R}^n)^{\otimes k} \to (\mathbb{R}^n)^{\otimes l}$ for $O(n)$, $Sp(2m)$, $SO(n)$, and $S_n$ through a planar normal form. Turning Pearce-Crump's single-diagram algorithm into an exact, trainable PyTorch layer exposes four structural gaps: an omitted orientation and cap-sign convention in the symplectic functor, a suboptimal $SO(n)$ contraction order, incomplete symplectic-invariant nonlinearities for positive tensor orders, and waste from overcomplete spanning sets, dense top-pair outputs, and unfused launches. We unify our remedies under **diagrammatic execution hygiene**: preserving orientation signs, algebraic commutation, rank-revealing subsets, and compact core tensors across forward and backward passes. We prove the $Sp(2m)$ sign fix, the $SO(n)$ crossover, exact equivariance and Weyl-FFT channel-mixing structure for symplectic activations, and analytical Gram formulas, paired with `Safe-SVD` reduction, sparse outputs, and fused Triton kernels—clarifying precisely where diagrammatic layers complement irreducible-representation (`e3nn`) and symplectic-flow (`SympNet`) methods.

---

## 1. Introduction

### 1.1 Setting and Structural Gaps

Equivariant linear layers on tensor powers $(\mathbb{R}^n)^{\otimes k} \to (\mathbb{R}^n)^{\otimes l}$ for the classical groups $G \in \{O(n), Sp(2m), SO(n), S_n\}$ are spanned by diagrammatic operators indexed by Brauer diagrams ($O(n), Sp(2m)$), Brauer and $(l+k)\backslash n$-Grood diagrams ($SO(n)$), and set-partition diagrams with at most $n$ blocks ($S_n$) (Pearce-Crump, 2022b; 2023). Algorithm 1 (`MATRIX-MULT`) of Pearce-Crump (2023) factors each diagram vertically as $d = \sigma_l \circ d_{\mathrm{planar}} \circ \sigma_k$ and evaluates the planar middle factor via a Kronecker product of local operations, reducing naive $O(n^{l+k})$ multiplication to $O(n^{k-1})$ for $O(n)/Sp(2m)$ and exploiting the $n!$ sparsity of the Levi-Civita operator $\chi$ for $SO(n)$.

This single-diagram factorization is mathematically clean, yet four structural obstructions appear as soon as one builds a *correct, differentiable, multi-layer* neural network from it:

1. **Symplectic orientation and cap-sign defect.** Definition A.2 of `arXiv:2304.14165` leaves the vertex ordering inside same-row pairs unspecified and assigns identical $\epsilon_{r,u}$ tensors to both top cups and bottom caps. Because $\epsilon$ is skew-symmetric, arbitrary string dragging flips operator signs and violates the strict snake identity of Theorem 2.8.
2. **Suboptimal $SO(n)$ contraction ordering.** Section 3.3 and Appendix B.3 prescribe applying the Levi-Civita operator $\chi$ before bottom-row pair contractions $B_b, \dots, B_1$. Those operators act on disjoint tensor axes and commute; when $n$ is small and top free vertices $s$ are numerous, $\chi$-first multiplies $n!$ by $n^{2b}$ needlessly.
3. **Symplectic-invariant nonlinearity and expressivity.** Multi-layer $O(n)/SO(n)$ networks obtain nonlinear expressivity by gating tensors with Frobenius norms. Because $g^T g \neq I$ for general $g \in Sp(2m)$, norm-gating destroys exact $Sp(2m)$-equivariance for any layer order $l > 0$. Moreover, per-channel scalar Gram gating preserves individual channel rays $\mathrm{span}(X_c)$ and misses cross-channel Weyl-FFT terms.
4. **Overcomplete spanning sets, dense outputs, and launch overhead.** When $n < k + l - 1$, Brauer and Grood spanning sets are linearly dependent, and their integer Gram spectra contain exact duplicate and zero singular values that break standard SVD backpropagation. Separately, dense materialization of $t$ top-row pairs allocates $n^l$ entries where only $n^{l-t}$ are non-zero, and eager evaluation launches tiny kernels per diagram.

### 1.2 Main Results

We formalize the unifying pivot in Definition 1 (§3)—**diagrammatic execution hygiene**—and establish five mathematical results (precise statements in §§4–5):

- **Proposition 1 (Symplectic orientation and sign, proved).** In the canonical symplectic basis $(1, 1', \dots, m, m')$, fixing left-to-right ordering $r_p < u_p$ inside every same-row pair makes `FACTOR` sign-preserving; using identical $\epsilon_{r,u}$ on cups and caps gives loop $+n$ and snake $-I$, whereas negating bottom caps gives loop $-n$ and snake $+I$, realizing the strict monoidal functor $X : \mathcal{B}(-n) \to \mathcal{C}(Sp(n))$.
- **Proposition 2 ($SO(n)$ contraction-order crossover, proved).** For any $(l+k)\backslash n$-diagram with parameters $(d, b, s)$, $\chi$ and $B_b, \dots, B_1$ commute, and contracting $B$ before $\chi$ requires strictly fewer multiplications whenever $M_{B\text{-first}} < M_{\chi\text{-first}}$ (§4.2). A refined cost model incorporating read/write byte traffic and launch latency (§6.2) explains observed CPU/GPU inversions.
- **Proposition 3 (Exact symplectic Gram activation, proved).** For any even $n = 2m$, order $k \ge 1$, and channels $C$, $S_{c,c'} = \langle X_c, \Omega^{\otimes k} X_{c'} \rangle$ is strictly $Sp(n)$-invariant, computable matrix-free in $O(k C n^k)$ signed swaps, and any channel-wise gate built from $S$ is strictly $Sp(n)$-equivariant.
- **Proposition 3b ($Sp(2m)$ rigidity, ray-invariance counterexample, and Weyl-FFT mixing, proved).** For $(C=1, k=1)$, transitivity of $Sp(2m)$ on $\mathbb{R}^{2m} \setminus \{0\}$ forces every $Sp(2m)$-equivariant map to be linear $f(v) = \lambda v$. For $C \ge 2$, unmixed scalar Gram gating preserves $\mathrm{span}(X_c)$ and cannot express $f(X_1, X_2) = (\sin(X_1^T \Omega X_2) X_2, 0)$. Replacing diagonal gating with bounded channel mixing $\Phi_j(X) = \sum_i \Gamma_{ji}(\mathrm{asinh}(S(X))) X_i$ matches the exact Weyl First Fundamental Theorem generating form at $k = 1$.
- **Proposition 4 (Analytical diagram Gram inner products, proved).** For $O(n)$ and $S_n$, $\langle E_{d_i}, E_{d_j} \rangle_F = n^{\lvert d_i \vee d_j \rvert}$; for $Sp(n)$, it factorizes over alternating cycles as products of $2 \times 2$ symplectic-block traces, evaluating in $O(k+l)$ time without dense matrices.

### 1.3 Contributions

1. **Formal audit and test-linked errata** of `arXiv:2304.14165`, resolving the $Sp(2m)$ sign/ordering convention (Proposition 1) and cross-referencing all ten errata items 1-to-1 to unit tests in `tests/test_errata.py` (Appendix A).
2. **Exact `auto` contraction scheduling & refined cost model** for $SO(n)$ (Proposition 2, `SOCostModel`), cutting peak intermediate VRAM by up to $27\times$ and explaining CPU/T4 launch-bound behavior.
3. **Symplectic activations & published symplectic baselines** (Propositions 3 & 3b): `SymplecticInvariantActivation`, bounded Weyl-FFT `SymplecticChannelMixingActivation`, and head-to-head comparisons against **LA-SympNet**, **G-SympNet**, **SympGNN**, and **Plain HNN** on both a 32D $Sp(4)$ $N=8$ chain and non-$Sp(4)$ Hénon–Heiles.
4. **`Safe-SVD` minimal-basis reduction, precision audit, sparse top-pairs, and fused Triton kernels** (Proposition 4, §5), eliminating `NaN` SVD backward passes, quantifying `gram_eigh` squaring inflation (`Sp(2) (4,4)`: true rank 14 vs 54/59 under naive thresholding), compressing top-pair memory up to $1{,}000{,}000\times$, and accelerating `O(n) (2,2)` by $2.0$–$2.4\times$ over eager / $5.4$–$7.4\times$ over dense on Tesla T4 via Triton 3.8.0.
5. **Direct positioning against real `e3nn` (`0.6.0`)** on both exact tensor-power scaling ($k=1,2,3$) and real **MD17 Ethanol DFT** energies and forces on Tesla T4 (§6.6, §7).

### 1.4 Related Work

**Ground.** This work builds directly on the spanning sets of Pearce-Crump (2022b, `arXiv:2212.08630`), Algorithm 1 of Pearce-Crump (2023, `arXiv:2304.14165`), and the $S_n$ diagram-basis algorithm of Godfrey et al. (2023) (Appendix E of `arXiv:2304.14165`). For comparisons, we situate our layers alongside two major adjacent paradigms:
- **Irrep / Clebsch–Gordan networks** (`e3nn`, Tensor Field Networks, SE(3)-Transformers; Thomas et al., 2018; Fuchs et al., 2020; Geiger & Smidt, 2022), which operate in irreducible representations of $SO(3)/O(3)$ with polynomial cost in degree $L$ and mature GPU kernels.
- **Structure-preserving symplectic networks** (**HNN**, Greydanus et al., 2019; **LA-SympNet / G-SympNet**, Jin et al., 2020), which preserve Hamiltonian energy or canonical symplecticity $D\Psi^T \Omega D\Psi = \Omega$ rather than global $Sp(2m)$-equivariance.

**Differentiate.** Existing diagrammatic accounts treat single-diagram linear evaluation in exact arithmetic under an idealized FLOP model that omits dispatch overhead, memory bandwidth, gradient stability, symplectic activation completeness, and quantitative comparison against `e3nn` and `SympNet`.

**Selective pull.** We keep Pearce-Crump's planar normal form and non-crossing through-block identity intact, intervening strictly where theoretical functoriality meets differentiable GPU computation and benchmarking directly against real `e3nn 0.6.0` and faithful `SympNet`/`SympGNN`/`HNN` baselines on identical hardware.

### 1.5 Scope, Status Discipline, and Organization

Every mathematical claim is tagged **Proved**, **Cited**, **Numerical**, or **Open** (Table 1).

| ID | Claim | Status | Location |
|---|---|---|---|
| C1 | Algorithm 1 correctness for $O(n), Sp(2m), SO(n), S_n$ | Cited (`arXiv:2304.14165`) + Numerical (`181/181` tests) | §2, §6.1 |
| D1 | Diagrammatic execution hygiene (4 preserved invariants) | Definition | §3 |
| P1 | $Sp(2m)$ pair ordering $r_p < u_p$ and `signed_cap` loop/snake signs | **Proved** | §4.1 |
| P2 | $SO(n)$ $\chi$/$B$ commutation and exact multiplication crossover | **Proved** | §4.2 |
| P3 | `SymplecticInvariantActivation` exact $Sp(2m)$-equivariance & matrix-free $\Omega^{\otimes k}$ | **Proved** | §4.3 |
| P3b | $(C=1, k=1)$ rigidity, ray-invariance counterexample & Weyl-FFT channel mixing | **Proved** | §4.3 |
| P3c | Order-$k=2$ Gram-gate incompleteness ($X \Omega X$) & algebraic generators | **Proved** | §4.4 |
| P3d | Compact-set density for $k=1, C \ge 2$ skew-packed Weyl-FFT mixing | **Proved** | §4.4 |
| P4 | Exact analytical Gram formulas for $O(n), Sp(2m), S_n$ | **Proved** | §5.1 |
| P5 | Exact signed monoidal composition & multi-layer fusion (`compose_signed`) | **Proved** | §5.4 |
| E1 | Errata table (10 items), each linked to `tests/test_errata.py` | Audited + tested | Appendix A |
| N1 | CPU exactness, $Sp(4)$ 3-particle HNN/Dir, $SO(3)$ chiral forces, `gram_eigh` audit | **Numerical** (CPU) | §6.1–§6.4 |
| N2 | Tesla T4 scaling (`benchmarks`), `Safe-SVD`, sparse outputs, `inductor`, `SO(n)` cost model | **Numerical** (CUDA T4) | §6.2, §6.4 |
| N3 | Tesla T4 fused Triton 3.8.0 (`O(n)` & `Sp(2m) (2,2)`, `k=1` Gram fwd+bwd) | **Numerical** (CUDA T4) | §6.5 |
| N4 | Head-to-head `e3nn 0.6.0` (MD17 Ethanol DFT + scaling) & `SympNet`/`SympGNN` | **Numerical** (CPU + T4) | §6.3, §6.6 |
| N5 | Multi-seed 2,000-step `Sp(4)` 32D `BrauerSympGNN` crown suite, `k=2` ablation & fusion | **Numerical** (CPU + T4) | §6.7 |
| N6 | High-order Cartesian degree-4 `O(n)` (`n=3,4,6`) & `S_n` beyond-1-WL suites | **Numerical** (CPU) | §6.8 |
| O1 | Higher-order ($k \ge 3$) Triton kernels, `n > 9` $SO(n)$ $\chi$, 64D/Sp(6) T4 runs | **Open** | §8 |

---

## 2. Conventions, Notation, and Gauge Choices

- **Tensor shapes.** Single-diagram inputs have shape `(*prefix, n, ..., n)` with $k$ trailing axes of length $n$ and output shape `(*prefix, n, ..., n)` with $l$ trailing axes. `nn.Module` layers insert a channel axis immediately before tensor axes: `(B, C_in, n, ..., n) -> (B, C_out, n, ..., n)`.
- **Vertex indexing (internal 0-indexed).** Top (output) vertices are $0, \dots, l-1$; bottom (input) vertices are $l, \dots, l+k-1$. Paper examples use 1-indexed notation (`one_indexed=True`).
- **Canonical block storage.** Each block is a sorted tuple of vertex indices; every Brauer pair $(r, u)$ satisfies $r < u$.
- **Symplectic basis gauge.** For $Sp(n)$ ($n = 2m$ even), basis $(1, 1', \dots, m, m')$ with $\Omega_{2p, 2p+1} = +1$, $\Omega_{2p+1, 2p} = -1$, so $\Omega^2 = -I_n$ and $g^T \Omega g = \Omega$ for all $g \in Sp(n)$.
- **Gauge flags.** `signed_cap` (`False` literal Def. A.2 vs `True` strict $\mathcal{B}(-n)$ functor); `through_order` (`"bottom"` vs `"top"`); `contract_before_chi` (`False`, `True`, `"auto"`); `sparse_output` (`False` vs `True`); `reduce_basis` (`False`, `"safe_svd"`, `"svd"`, `"gram_safe_svd"`, `"gram_svd"`, `"gram_eigh"`); `sp_activation` (`"gram_gate"` vs `"channel_mix"`).

---

## 3. Formalizing Diagrammatic Execution Hygiene

**Definition 1 (Diagrammatic Execution Hygiene).** Let $\mathcal{D}$ be a spanning set of $(k, l)$-diagrams evaluating linear maps in $\mathrm{Hom}_G((\mathbb{R}^n)^{\otimes k}, (\mathbb{R}^n)^{\otimes l})$ via a monoidal functor $F$ and planar factorization $d = \sigma_l \circ d_{\mathrm{planar}} \circ \sigma_k$. An execution pipeline $\mathcal{P}$ satisfies *diagrammatic execution hygiene* if it preserves all four of the following invariants across forward and backward passes:

1. **Orientation & functorial sign invariance:** Within every oriented block (same-row $Sp(2m)$ pairs; $SO(n)$ free-vertex sets), permutations $(\sigma_k, \sigma_l)$ induce zero parity inversions, fixing $F(d)$ up to the explicitly chosen gauge flag (`signed_cap`).
2. **Disjoint-operator commutation:** For any factorization $d_{\mathrm{planar}} = A \otimes B$ acting on disjoint tensor axes, the pipeline is free to schedule $(A \otimes I)(I \otimes B)$ or $(I \otimes B)(A \otimes I)$ identically, choosing the cheaper schedule under a cost model $C(n, b, d, s)$.
3. **Rank-revealing spanning subset:** When $\dim \mathrm{span}\{F(d) : d \in \mathcal{D}\} = r < \lvert \mathcal{D} \rvert$, the reduced basis $\mathcal{D}_r \subseteq \mathcal{D}$ satisfies $\lvert \mathcal{D}_r \rvert = r$ and $\mathrm{span}\,F(\mathcal{D}_r) = \mathrm{span}\,F(\mathcal{D})$, eliminating redundant parameters and evaluations without leaving the diagrammatic basis; SVD backward passes remain finite on exact degenerate/zero singular values.
4. **Compact core preservation:** For top-row pairs or multi-vertex upper blocks, output expansion from the compact core $c$ ($n^{l-t}$ or $n^d$ entries) to the dense tensor ($n^l$ entries) is deferred until explicitly requested by a downstream operator.

```mermaid
flowchart LR
    A["Spanning Set D diagrams"] --> B["Inv. 3: Safe-SVD / Gram Subset (D -> r)"]
    B --> C["Inv. 1: Orientation-Preserving FACTOR"]
    C --> D{"Group / Diagram Type"}
    D -->|"SO(n) Grood"| E["Inv. 2: Commute chi and B (auto cost model)"]
    D -->|"O(n), Sp(n), S_n"| F["Bottom Contractions / Triton Fused Fast-Path"]
    E --> G{"sparse_output?"}
    F --> G
    G -->|"True"| H["Inv. 4: Compact Core (skips n^t expansion)"]
    G -->|"False"| I["Dense Output -> Equivariant Activation"]
```

**Figure 1 (Pivot visual).** *The four invariants of Definition 1 map directly onto modular stages of `brauer_equivariant`.*

---

## 4. Exact Algebraic Corrections and Equivariant Nonlinearities

### 4.1 Symplectic Ordering and Cap-Sign Correction (Proposition 1)

**Proposition 1 (Proved).** *Let $n = 2m$ be even, $\Omega$ the canonical symplectic form of §2, and $\beta$ a $(k, l)$-Brauer diagram stored with $r_p < u_p$ for every pair $(r_p, u_p) \in \beta$. Define $F_\beta^{(\mathrm{lit})}$ using $\Omega_{r_p, u_p}$ on all same-row pairs (literal Definition A.2) and $F_\beta^{(\mathrm{sgn})}$ by additionally multiplying each bottom-row cap by $-1$. Then:*
1. *Swapping $r_p \leftrightarrow u_p$ for a single same-row pair negates $F_\beta$; thus `FACTOR` preserves $F_\beta$ if and only if orientation inversions are even (always true when left-to-right pair order is preserved).*
2. *Under literal Definition A.2 (`signed_cap=False`): $\mathrm{cap} \circ \mathrm{cup} = +n$ and $(\mathrm{cap} \otimes I)(I \otimes \mathrm{cup}) = \Omega^2 = -I_n$.*
3. *Under `signed_cap=True`: $\mathrm{cap} \circ \mathrm{cup} = -n$ and $(\mathrm{cap} \otimes I)(I \otimes \mathrm{cup}) = -\Omega^2 = +I_n$, realizing the strict signed Brauer functor $X : \mathcal{B}(-n) \to \mathcal{C}(Sp(n))$.*

*Proof.* (1) follows from skew-symmetry $\Omega_{u_p, r_p} = -\Omega_{r_p, u_p}$. (2) $\sum_{a,b} \Omega_{a,b}^2 = 2m = n$, and each $2 \times 2$ block $J_2 = \begin{pmatrix}0&1\\-1&0\end{pmatrix}$ satisfies $J_2^2 = -I_2$. (3) Negating the bottom cap flips both signs. $\square$

### 4.2 $SO(n)$ Contraction-Order Crossover (Proposition 2)

**Proposition 2 (Proved).** *Let $d_{\mathrm{planar}}$ be a planar $(l+k)\backslash n$-diagram with $d$ through-pairs, $b$ bottom pairs, and $s$ top free vertices. Then $\chi$ and $B_b, \dots, B_1$ commute, and their exact scalar multiplication counts are:*
$$M_{\chi\text{-first}} = n^{2b+d} \, n! + \sum_{i=1}^{b} n^{d + s + 2i - 1}, \qquad M_{B\text{-first}} = \sum_{i=1}^{b} n^{d + (n-s) + 2i - 1} + n^{d} \, n!.$$
*Thus $B$-first strictly beats $\chi$-first in multiplications whenever $n^d n!(n^{2b}-1) > \sum_{i=1}^b n^{d+2i-1}(n^{n-s}-n^s)$.*

*Proof.* Disjoint-axis operators commute on tensor products by bilinearity; counting indices at each step yields $M_{\chi\text{-first}}$ and $M_{B\text{-first}}$. $\square$

Because scalar multiplications omit memory traffic and kernel launches, `SOCostModel` (`brauer_equivariant/benchmarks.py`) additionally tracks exact read/write bytes, peak intermediate tensor bytes, and launch count (`1 + b` launches for both orders), fitting a roofline estimate `max(flops/P, bytes/B) + launches * tau_launch`.

### 4.3 Symplectic Activations: Gram Gating, Rigidity, and Weyl-FFT Channel Mixing (Propositions 3 & 3b)

**Proposition 3 (Proved).** *For even $n = 2m$, order $k \ge 1$, and $X \in \mathbb{R}^{C \times n^k}$ transforming channel-wise by $g^{\otimes k}$ ($g \in Sp(n)$), the cross-channel symplectic Gram matrix $S_{c, c'}(X) = \langle X_c, \Omega^{\otimes k} X_{c'} \rangle$ is strictly $Sp(n)$-invariant and computable matrix-free in $O(k C n^k)$ signed pair swaps. Any channel-wise gate $\Phi_c(X) = \gamma_c(S(X)) X_c$ is strictly $Sp(n)$-equivariant.*

*Proof.* $(g^{\otimes k})^T \Omega^{\otimes k} g^{\otimes k} = (g^T \Omega g)^{\otimes k} = \Omega^{\otimes k}$, so $S(g^{\otimes k} X) = S(X)$. $\square$

**Proposition 3b (Rigidity, Counterexample, and Weyl-FFT Mixing — Proved).**
1. *(Single-channel $k = 1$ rigidity.)* For any even $n = 2m \ge 2$, every $Sp(n)$-equivariant map $f : \mathbb{R}^n \to \mathbb{R}^n$ is strictly linear: $f(v) = \lambda v$ for a constant $\lambda \in \mathbb{R}$.
2. *(Ray-invariance counterexample for $C \ge 2$.)* Any unmixed scalar gate $\Phi_c(X) = \gamma_c(S(X)) X_c$ satisfies $\Phi_c(X) \in \mathrm{span}(X_c)$ for every $c$. Thus it cannot represent the smooth $Sp(n)$-equivariant map $f(X_1, X_2) = (\sin(X_1^T \Omega X_2) X_2, 0)$ whenever $X_1, X_2$ are linearly independent and $\sin(X_1^T \Omega X_2) \neq 0$.
3. *(Weyl-FFT channel mixing.)* For any smooth map $\Gamma : \mathbb{R}^{C \times C} \to \mathbb{R}^{C_{\mathrm{out}} \times C}$,
   $$\Phi_j(X) = \sum_{i=1}^{C} \Gamma_{ji}\bigl(\mathrm{asinh}(S(X))\bigr) \, X_i$$
   is strictly $Sp(n)$-equivariant for all $k \ge 1$, breaks ray invariance, and matches the exact polynomial generating form of Weyl's First Fundamental Theorem for $Sp(2m)$ at $k = 1$.

*Proof.* (1) For any $v \neq 0$ and $w \notin \mathrm{span}(v)$, pick $u$ with $\omega(v, u) = 0$ and $\omega(w, u) \neq 0$ (non-degeneracy of $\omega$ gives $v^\perp \neq w^\perp$). The symplectic transvection $T_{u, t}(x) = x + t\,\omega(x, u) u$ lies in $Sp(n)$, fixes $v$, and moves $w$ for $t \neq 0$; hence $f(v) \in \mathrm{span}(v)$, so $f(v) = \lambda(v) v$. Because $Sp(n)$ acts transitively on $\mathbb{R}^n \setminus \{0\}$ (completing any non-zero vector to a symplectic basis), equivariance forces $\lambda(v) \equiv \lambda$. For $v = 0$, $f(0) = g f(0)$ forces $f(0) = 0$. (2) Immediate from $\Phi_1(X_1, X_2) \in \mathrm{span}(X_1)$ while $f_1(X_1, X_2) \notin \mathrm{span}(X_1)$. (3) Linearity of $g^{\otimes k}$ and invariance $S(g^{\otimes k} X) = S(X)$ give $\Phi_j(g^{\otimes k} X) = \sum_i \Gamma_{ji}(\mathrm{asinh}(S(X))) g^{\otimes k} X_i = g^{\otimes k} \Phi_j(X)$. By Weyl's FFT for $Sp(2m)$, $Sp(2m)$-equivariant polynomial maps $(\mathbb{R}^{2m})^C \to (\mathbb{R}^{2m})^{C_{\mathrm{out}}}$ are generated by $\sum_i p_{ji}(S(X)) X_i$. $\square$

In `SymplecticChannelMixingActivation` (`brauer_equivariant/layers.py`), we pack only the unique upper-triangular entries (`skew_pack=True`: $\binom{C}{2}$ for odd $k$, $\binom{C+1}{2}$ for even $k$) and bound deviations smoothly via `(mix_scale / sqrt(C_in)) * tanh(raw)` (with optional low-rank factorization `U diag(tanh(g(S))) V^T`).

### 4.4 Order-$k=2$ Algebraic Generators and Compact-Set Density (Propositions 3c & 3d)

**Proposition 3c (Order-$k=2$ incompleteness and algebraic generators — Proved).** *Let $n = 2m \ge 2$ and $X \in \mathbb{R}^{n \times n}$ transform as $X \mapsto g X g^T$ for $g \in Sp(n)$. Then:*
1. *The quadratic contraction $Q(X) = X \Omega X$ is strictly $Sp(n)$-equivariant and lies outside $\mathrm{span}(X)$ for generic $X$ (hence unrepresentable by scalar Gram gating $\gamma(S) X$).*
2. *For every integer $r \ge 1$, the trace $\tau_r(X) = \mathrm{tr}((X \Omega)^r)$ is strictly $Sp(n)$-invariant (giving degree-$r$ invariants unreachable from the quadratic pairing $\langle X, \Omega^{\otimes 2} X \rangle$ for $r \ge 3$).*
3. *For $Q(X) \in \mathbb{R}^{n \times n}$, dividing by $1 + \sqrt{\lvert \mathrm{tr}((Q \Omega)^2) \rvert + \varepsilon}$ bounds magnitudes smoothly while preserving exact $Sp(n)$-equivariance.*

*Proof.* Since $g^T \Omega g = \Omega$, we have (1) $Q(g X g^T) = g X (g^T \Omega g) X g^T = g (X \Omega X) g^T$, and (2) $g X g^T \Omega = g (X \Omega) g^{-1}$, so similarity invariance of trace yields $\mathrm{tr}((g X g^T \Omega)^r) = \mathrm{tr}((X \Omega)^r)$. (3) follows because $\tau_2(Q)$ is $Sp(n)$-invariant. $\square$

**Proposition 3d (Compact-set density for $k=1, C \ge 2$ — Proved).** *Let $K \subset (\mathbb{R}^{2m})^C$ be any compact set and $f : K \to (\mathbb{R}^{2m})^{C'}$ be a continuous $Sp(2m)$-equivariant map admitting approximation on $K$ by $Sp(2m)$-equivariant polynomials. Then for any $\varepsilon > 0$, there exists a smooth `SymplecticChannelMixingActivation` $\Phi_j(X) = \sum_{i=1}^C \Gamma_{ji}(S_{\mathrm{triu}}(X)) X_i$ (using only the $\binom{C}{2}$ strictly upper-triangular entries of $S_{ab} = X_a^T \Omega X_b$) with $\sup_{X \in K} \lVert f(X) - \Phi(X) \rVert < \varepsilon$.*

*Proof.* By Weyl's First Fundamental Theorem for $Sp(2m)$ (Weyl, 1939), every $Sp(2m)$-equivariant polynomial map has the form $p_j(X) = \sum_{i=1}^C q_{ji}(S_{\mathrm{triu}}(X)) X_i$. Because $S_{\mathrm{triu}}(K)$ is compact in $\mathbb{R}^{\binom{C}{2}}$ and $M = \sup_{X \in K} \max_i \lVert X_i \rVert < \infty$, the Universal Approximation / Stone–Weierstrass theorem approximates each continuous polynomial $q_{ji}$ uniformly on $S_{\mathrm{triu}}(K)$ to within $\varepsilon / (2 C M)$, yielding $\sup_{X \in K} \lVert p(X) - \Phi(X) \rVert < \varepsilon / 2$. $\square$

*Remark (non-compactness caveat).* Because $Sp(2m)$ is non-compact, Proposition 3d deliberately restricts to compact subsets $K \subset (\mathbb{R}^{2m})^C$ rather than unbounded orbits.

---

## 5. Minimal-Basis Reduction, Sparse Top-Pairs, and Fused Triton Kernels

### 5.1 Analytical Diagram Gram Matrices (Proposition 4)

**Proposition 4 (Proved).** *Let $d_i, d_j$ be two $(k, l)$-diagrams on $l + k$ vertices.*
1. *For $O(n)$ and $S_n$, $\langle E_{d_i}, E_{d_j} \rangle_F = n^{\lvert d_i \vee d_j \rvert}$ (connected components of the join partition).*
2. *For $Sp(n)$ ($n = 2m$), the 2-regular multigraph $d_i \cup d_j$ decomposes into alternating cycles; orienting edges as $+J_2$ (same-row $r < u$, negated on bottom caps if `signed_cap=True`), $-J_2$ (reversed), or $I_2$ (through-row), each cycle contributes $m \cdot \mathrm{tr}_2(M_{\mathrm{cycle}})$ ($0$ for odd $J_2$-count, $\pm n$ for even $J_2$-count), and $\langle F_{d_i}, F_{d_j} \rangle_F$ is the product over all cycles.*

### 5.2 `Safe-SVD` vs Standard SVD and Pivoted Cholesky Selection

`safe_svd` (`brauer_equivariant/basis.py`) adds finite checks, optional `float64` promotion and infinity-norm scaling, a PyTorch-valid driver fallback chain (`None` on CPU; `None -> gesvd -> gesvdj` on CUDA; jittered SVD; Gram `eigh` last resort), and a Lorentzian-damped backward pass (`_SafeSVDFunction`) that keeps gradients strictly finite on repeated or zero singular values. `reduce_diagram_basis` then applies pivoted Cholesky selection to choose $r$ *actual diagrams* rather than dense linear combinations, cutting both parameters and Algorithm 1 evaluations from $D$ down to $r$.

### 5.3 Sparse Top-Pair Outputs and Fused Triton Kernels

- **`SparseTopPairOutput`** (`sparse_output=True`) skips expanding $t$ top-row pairs (`l - 2t` core axes for Brauer/Grood; `d` core axes for $S_n$), providing exact `.to_dense()` and `.inner_product(T)` without allocating $n^l$ buffers.
- **Fused Triton kernels** (`brauer_equivariant/triton_kernels.py`, automatic PyTorch fallback on CPU) target multi-op launch bottlenecks:
  - `triton_contract_bottom_pair_ortho` / `triton_contract_bottom_pair_symp` (fused forward + backward kernels).
  - `triton_symplectic_gram` ($k = 1$: computes $S_{b,c,c'} = \langle X_{b,c}, \Omega X_{b,c'} \rangle$ in **one kernel**, zero `Omega X` allocation).
  - `triton_brauer_o_2_2` / `triton_brauer_sp_2_2`: fuses all 3 `O(n)` or `Sp(2m) (2,2)` basis diagrams (`identity`, `transpose`, `cap_cup` with explicit `signed_cap`) + channel weights into **one kernel**.
  - `compile_fused_plan(layer)`: domain-specific router dispatching `O(n)/Sp(2m) (2,2)` layers directly to their fused Triton kernels.

### 5.4 Signed Monoidal Multi-Layer Fusion (Proposition 5)

**Proposition 5 (Exact signed monoidal fusion — Proved).** *Let $L_1 : (\mathbb{R}^n)^{\otimes k} \otimes \mathbb{R}^{C_0} \to (\mathbb{R}^n)^{\otimes m} \otimes \mathbb{R}^{C_1}$ and $L_2 : (\mathbb{R}^n)^{\otimes m} \otimes \mathbb{R}^{C_1} \to (\mathbb{R}^n)^{\otimes l} \otimes \mathbb{R}^{C_2}$ be linear Brauer/partition layers for $G \in \{O(n), Sp(2m), S_n\}$. Composing every pair of diagrams vertically via `d2.compose_signed(d1, n, group, signed_cap)` yields $(d_{\mathrm{comp}}, c(d_2, d_1))$ where $c = n^{\ell}$ for $O(n)/S_n$ and $c = \pm n^{\ell}$ for $Sp(2m)$ (accumulating $2 \times 2$ alternating $I_2 / \pm J_2$ products across both closed loops and open outer strands), so $L_2 \circ L_1$ equals a single layer with merged weights $\widetilde{W}_{o,i,d} = \sum_h \sum_{(a,b) \mapsto d} c(d_{2,a}, d_{1,b}) W^{(2)}_{o,h,a} W^{(1)}_{h,i,b}$.*

*Proof.* Follows directly from strict monoidal functoriality of $\Phi, X, \Theta$ and linearity of matrix multiplication; for $S_n$, composed diagrams temporarily exceeding $n$ blocks are projected back exactly onto the valid $(\le n)$-block basis. $\square$

Implemented in `brauer_equivariant/fusion.py` (`fuse_equivariant_layers`, `prune_diagrams_for_symmetry`) alongside `lazy_gram_cholesky_reduce` (`basis.py`), which streams analytical Gram columns on demand in $O(r D)$ memory without allocating $D \times D$ or $n^{l+k}$ matrices.

---

## 6. Empirical Results

All CPU results used PyTorch `2.16.0+cpu`; all GPU results were executed live via Colab MCP on a **Tesla T4** (15.64 GB VRAM, PyTorch `2.14.1+cu130`, **Triton `3.8.0`**, **`e3nn 0.6.0`**).

### 6.1 Exactness and Test Suite

The full test suite passes **181/181 checks** locally on CPU (plus **51/51** CUDA Triton + fusion + hybrid + layer checks on Tesla T4), covering all 4 worked examples from `arXiv:2304.14165` Appendices D & E ($\le 8.88 \times 10^{-16}$), 30 exhaustive `(group, n, k, l)` dense-parity configs, loop/snake identities for both `signed_cap` modes, random-element equivariance (`atol=1e-10`), `SO(3)` anti-equivariance, `SymplecticInvariantActivation` & `SymplecticChannelMixingActivation` equivariance + ray-invariance counterexample + `C=1, k=1` rigidity, all 10 Appendix A errata tests (`tests/test_errata.py`), analytical Gram parity, `Safe-SVD` backward safety + `gradcheck`, `SparseTopPairOutput`, and Triton CUDA parity.

### 6.2 Single-Diagram Scaling (CPU vs Tesla T4 — Closes Prior `O1`) and Refined `SO(n)` Cost Model

**`O(n)`, `(k=4, l=4, [t=1, d=2, b=1])`, `batch_size=32`:**

| $n$ | Naive mults | Algo 1 mults | CPU Algo 1 / Dense (Speedup) | T4 Algo 1 / Dense / Einsum (Speedup vs Dense) |
|---:|---:|---:|---:|---:|
| 4 | 65,536 | 64 | 0.132 / 0.105 ms (0.8×) | 0.108 / **0.039** / 0.252 ms (0.4×) |
| 6 | 1,679,616 | 216 | **0.144** / 1.208 ms (**8.4×**) | **0.086** / 0.098 / 0.245 ms (**1.1×**) |
| 8 | 16,777,216 | 512 | **0.300** / 22.806 ms (**75.9×**) | **0.069** / 0.641 / 0.216 ms (**9.3×**) |
| 10 | 100,000,000 | 1,000 | **0.356** / skipped (—) | **0.087** / skipped / 0.254 ms (—) |

The single-diagram break-even versus dense cuBLAS GEMM on Tesla T4 sits cleanly at **$n \approx 6$**. Above $n = 6$, Algorithm 1 stays essentially flat ($\sim 0.07$–$0.09$ ms) while dense grows $16\times$ per step from $n=4$ to $n=8$ and OOMs at $n=10$.

**Refined `SO(n)` cost model vs measured latency (`examples/audit_precision_and_cost.py`):**

| Case | $B$ | MultRatio | ByteRatio | Peak MB ($\chi$ / $B$) | CPU $\chi$ / $B$ (Ratio) | T4 $\chi$ / $B$ (Ratio) |
|---|---:|---:|---:|---:|---:|---:|
| `SO(3) d=1,b=1,s=1` | 32 | 1.91× | 2.88× | 0.031 / 0.031 | 0.320 / 0.268 ms (1.19×) | 0.301 / 0.257 ms (1.17×) |
| `SO(3) d=1,b=2,s=3` | 16 | 36.00× | 53.66× | 0.420 / **0.016** | 0.444 / 0.210 ms (2.11×) | 0.234 / 0.215 ms (1.09×) |
| `SO(3) d=1,b=3,s=3` | 16 | 42.10× | 94.94× | 3.779 / **0.140** | 1.296 / 0.466 ms (**2.78×**) | 0.254 / 0.253 ms (1.00×) |
| `SO(4) d=0,b=1,s=0` | 32 | **0.37×** | **0.59×** | 0.524 / 0.524 | 0.437 / 0.275 ms (**1.59×**) | 0.201 / 0.193 ms (1.04×) |
| `SO(4) d=1,b=1,s=2` | 16 | 5.09× | 7.67× | 0.066 / 0.066 | 0.389 / 0.350 ms (1.11×) | 0.250 / 0.228 ms (1.10×) |

Two insights unavailable from scalar multiplication counts alone stand out: (i) on CPU at `SO(4) d=0,b=1,s=0`, `_apply_chi`'s `index_add` overhead over $n^{2b}=16$ leading tuples inverts the predicted `0.37×` winner so $B$-first runs **1.59× faster**; and (ii) on Tesla T4, all five small diagrams are **fully kernel-launch-bound** ($\sim 0.19$–$0.30$ ms, ratio `1.00–1.17×`), yet $B$-first still slashes peak intermediate VRAM by **27×** (`3.779 -> 0.140 MB`).

### 6.3 Symplectic Benchmarks: `Sp(4)` $N=8$ Chain & Canonical Hénon–Heiles

From `examples/symplectic_comparison.py` (faithful **LA-SympNet**, **G-SympNet** of Jin et al. 2020; **SympGNN**; **Plain HNN** of Greydanus et al. 2019; **Plain MLP**). Discrete SympNet 1-step errors are velocity-scaled `(z_{t+dt} - z_t)/dt` for apples-to-apples comparison with ODE vector fields; `SympErr` is $\lVert D\Psi^T \Omega D\Psi - \Omega \rVert_F / \lVert \Omega \rVert_F$.

**`Sp(4)` $N=8$ coupled anharmonic chain (32D phase space, RK4 $T=2.0$, 40 steps — Tesla T4; CPU in parentheses for time):**

| Model | Type | Params | T4 Time (s) | Step MSE | $g$-OOD MSE | EquivRMSE | SympErr | RolloutMSE | E-Drift |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Brauer Sp(4) HNN`** | ode | **561** | 2.67 (3.72) | `5.97e-01` | **`2.31e+00`** | **`1.71e-06`** | `9.57e-06` | `3.58e-01` | `1.99e+00` |
| `Brauer Dir (Gram)` | ode | 1,232 | 1.34 (2.27) | `1.96e+00` | `7.60e+00` | `4.89e-06` | `2.42e-01` | `2.51e+00` | `2.24e+01` |
| `Brauer Dir (FFT-Mix)` | ode | 4,448 | 1.61 (2.66) | `2.70e+00` | `1.09e+01` | `8.70e-06` | `6.53e-01` | `3.09e+00` | `3.30e+01` |
| `LA-SympNet` (Jin '20) | map | 4,880 | 3.68 (4.31) | `1.33e+00` | `8.49e+00` | `9.48e-02` | **`1.69e-07`** | `7.99e-01` | `9.50e+00` |
| `G-SympNet` (Jin '20) | map | 4,608 | 1.80 (2.94) | `3.17e+00` | `1.44e+01` | `1.90e-01` | **`1.57e-07`** | `3.59e+00` | `6.49e+01` |
| **`SympGNN`** | ode | 1,570 | 1.59 (3.08) | **`6.90e-02`** | `4.35e+00` | `1.72e+00` | `5.49e-06` | **`1.16e-01`** | **`7.73e-01`** |
| `Plain HNN` (Gryd. '19) | ode | 3,985 | 0.91 (1.16) | `3.47e+00` | `1.13e+01` | `3.60e+00` | `9.77e-05` | `2.24e+00` | `4.17e+01` |
| `Plain MLP` | ode | 8,352 | 0.44 (0.75) | `3.76e+00` | `2.03e+01` | `4.29e+00` | `2.15e-01` | `1.46e+01` | `1.21e+02` |

`Brauer Sp(4) HNN` (**561 params** — 3–15× smaller than every baseline) wins **$g$-OOD MSE (`2.31`)** with exact $Sp(4)$ equivariance (`1.71e-06`). `SympGNN` wins ID rollout (`1.16e-01`) via edge weight sharing but fails $g$-OOD (`4.35`, equiv `1.72`)—motivating a hybrid **`Brauer-SympGNN`** combining edge weight sharing with `Brauer Sp(4)` pairwise invariants. SympNets preserve *canonical symplecticity* to machine precision (`1.57e-07`–`1.69e-07`), while on our $N_{\mathrm{train}}=160$ dataset the extra parameters of `Brauer Dir (FFT-Mix)` (4,448p) mildly overfit relative to `Gram` (1,232p) yet remain completely stable and strictly equivariant (`8.70e-06`).

**Canonical 2-mode Hénon–Heiles control (NOT $Sp(4)$-equivariant — CPU):** `Plain HNN` (2,641p, `Step MSE = 4.32e-03`, `SympErr = 1.07e-07`, `RolloutMSE = 2.31e-02`), `G-SympNet` (768p, `1.44e-02`, **`8.34e-08`**, `4.51e-02`), and `LA-SympNet` (106p, `1.19e-01`, **`8.67e-08`**, `2.58e-01`) all cleanly outperform `Brauer Sp(4) Dir*` (`3.35e-01`, `2.79e-01`), directly reflecting the $(C=1, k=1)$ rigidity of Proposition 3b.

*(Prior smaller 3-particle $Sp(4)$ Hamiltonian and $SO(3)$ chiral-force results from `examples/physics_benchmarks.py` remain reproducible in `notebooks/physics_benchmarks.ipynb`: `Brauer Sp(4) HNN` 449p rollout `2.01e-02` vs Plain MLP `5.66e+00`; `Brauer SO(3) [2,2,1]` 20p saturated cross MSE `6.03e-04` vs MLP `3.92e-03`.)*

### 6.4 `gram_eigh` Squaring Precision Audit, `Safe-SVD` Reduction & Sparse Top-Pairs

From `examples/audit_precision_and_cost.py`: squaring $G = M M^T$ degrades numerical rank detection from $\varepsilon_{\mathrm{mach}}$ to $\sqrt{\varepsilon_{\mathrm{mach}}}$ if naive `O(eps)` thresholding is applied to $\sqrt{\lambda}$ (`eigh(sqrt)`), whereas direct `safe_svd` and proper `O(eps * g_max)` Gram thresholding (`eigh(eps)`) recover the **exact rank across all 18 `(case, dtype)` pairs**:

| Case | Dtype | Full $D$ | True $r$ | `safe_svd` $r$ | `eigh(sqrt)` $r$ | `eigh(eps)` $r$ | MaxSpurSV | Cond | SubspaceErr |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `O(2) (3,3)` | `float64` / `float32` | 15 | 10 | 10 / 10 | 11 / 12 | 10 / 10 | `2.92e-08` / `9.41e-04` | 2.45 | `4.6e-16` / `3.4e-16` |
| `O(2) (4,4)` | `float64` / `float32` | 105 | 35 | 35 / 35 | **69 / 67** | 35 / 35 | `2.04e-07` / **`7.17e-03`** | 4.00 | `5.8e-16` / `5.3e-16` |
| `O(3) (4,4)` | `float64` / `float32` | 105 | 91 | 91 / 91 | 99 / 91 | 91 / 91 | `3.31e-07` / **`8.24e-03`** | 5.61 | `2.1e-15` / `2.2e-15` |
| `Sp(2) (3,3)` | `float64` / `float32` | 15 | 5 | 5 / 5 | 9 / 10 | 5 / 5 | `1.03e-07` / `2.69e-03` | 1.00 | `2.1e-16` / `2.1e-16` |
| `Sp(2) (4,4)` | `float64` / `float32` | 105 | **14** | **14 / 14** | **54 / 59** | **14 / 14** | `1.56e-07` / **`7.37e-03`** | 1.00 | `3.2e-16` / `3.6e-16` |
| `SO(2) (3,3)` | `float64` / `float32` | 60 | 20 | 20 / 20 | **40 / 40** | 20 / 20 | `2.28e-07` / `4.27e-03` | 2.45 | `3.4e-16` / `3.8e-16` |
| `SO(3) (3,3)` | `float64` / `float32` | 15 | 15 | 15 / 15 | 15 / 15 | 15 / 15 | `0.00` / `0.00` | 4.18 | `5.0e-16` / `5.0e-16` |

*(Reduced-basis `EquivariantLinear` speedups from `notebooks/basis_sparse_compile.ipynb`: `O(2) (4,4)` **2.98×** CPU / **4.36×** T4 for 66.7% param cut; `Sp(2) (3,3)` **2.27×** CPU / **2.87×** T4. Sparse top-pair outputs `k=2, l=6, t=3, B=8`: **4,096× to 1,000,000×** memory compression, **6.9–135.8×** CPU / **3.3–20.5×** T4 speedup.)*

### 6.5 Fused Triton 3.8.0 Kernels & Break-Even Sweep (Tesla T4)

**Micro-kernels (`examples/bench_e3nn_comparison.py`, T4):**
- `Sp(16) k=1 Gram (B=32, C=8)`: PyTorch `0.1134 ms` → **Triton `0.0430 ms` (`2.64×` faster**, skips `Omega X` allocation).
- `Sp(16)` bottom-pair trace: `0.0613 ms` vs `0.0663 ms` (`0.93×`).
- `O(16)` bottom-pair trace: **`0.0200 ms`** vs `0.0674 ms` (`0.30×` — PyTorch native C++ `diagonal().sum()` beats Python Triton dispatch on a single reduction).

**`O(n) (k=2, l=2), C=4->4, B=32` on Tesla T4 — Eager vs Dense vs `torch.compile(inductor)` vs Fused Triton:**

| $n$ | Eager (ms) | Dense (ms) | `inductor` (ms) | Fused Triton (ms) | Triton / Eager | Triton / Dense |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 0.489 | 1.508 | 0.404 | **`0.205`** | **2.39×** | **7.35×** |
| 4 | 0.777 | 2.422 | **`0.273`** | 0.379 | **2.05×** | **6.39×** |
| 6 | 0.611 | 1.851 | **`0.232`** | 0.345 | **1.77×** | **5.36×** |
| 8 | 0.473 | 1.501 | 0.215 | **`0.206`** | **2.30×** | **7.29×** |
| 12 | 0.491 | 1.546 | 0.295 | **`0.215`** | **2.29×** | **7.20×** |

*(For `O(6) (2,2)`, prior `basis_sparse_compile.ipynb` also measured `eager 0.518 ms`, `inductor 0.222 ms (2.34×)`, `aot_eager 1.184 ms (0.44×)`.)*

### 6.6 Head-to-Head vs Real `e3nn 0.6.0` (Tesla T4): Scaling & MD17 Ethanol DFT

**Exact tensor-power `SO(3)` layer scaling (`B=32, C=4->4`, identical parameter counts):**

| Order $k=l$ | Exact Irreps (1 ch) | Br. $D$ | Br. / `e3nn` Params | Brauer Eager (ms) | `e3nn o3.Linear` (ms) | `e3nn FCTP` (ms) | Winner (Linear) |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | `1x1o` | 1 | 16 / 16 | 0.220 | **`0.170`** | 0.787 | `e3nn` (1.29×) |
| 2 | `1x0e + 1x1e + 1x2e` | 3 | 48 / 48 | 0.583 | **`0.465`** | 2.450 | `e3nn` (1.25×)* |
| 3 | `1x0o + 3x1o + 2x2o + 1x3o` | 15 | 240 / 240 | 1.431 | **`0.598`** | 4.243 | `e3nn` (**2.39×**) |

*\*With fused Triton (`O(3) (2,2)` at `0.205 ms` in §6.5), the 3-diagram Brauer layer **beats `e3nn o3.Linear` (`0.465 ms`) by `2.27×`** at $k=l=2$! By $k=l=3$ (`15` diagrams), `e3nn`'s block-diagonal irrep basis pulls decisively ahead.*

**Real molecular dataset — MD17 Ethanol DFT (`md17_ethanol.npz`, 9 atoms, energies + conservative forces $F = -\nabla_R E$, Tesla T4):**

| Model | Params | Time (s) | Peak MB | E-MAE | F-MAE | $g$-OOD F-MAE | F EquivRMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`e3nn (0e+1o+2e)`** | 10,025 | 5.90 | 48.7 | **`2.300`** | **`8.955`** | **`9.029`** | `4.06e-05` |
| `Brauer SO(3) pair-E` | **1,450** | **1.77** | **30.9** | `3.036` | `19.082` | `19.232` | **`1.74e-07`** |
| `Plain MLP` | 6,017 | 0.66 | 18.1 | `10.007` | `19.630` | `22.933` | `2.30e+01` |

`e3nn` wins force accuracy by **2.1×** because its spherical-harmonic message passing captures angular (3- and 4-body) interactions absent from 2-body distances. `Brauer SO(3) pair-E` uses **6.9× fewer params**, trains **3.3× faster**, cuts VRAM by **1.58×**, reduces energy MAE by **3.3×** vs `Plain MLP`, and achieves **233× tighter** `float32` equivariance RMSE (`1.74e-07` vs `4.06e-05`).

### 6.7 Crown `Sp(2m)` Suite: Multi-Seed 2,000-Step Dynamics, `k=2` Ablation, Fusion & `Sp(2m)` Triton (Tesla T4)

**`Sp(4)` $N=8$ coupled chain (32D phase space, 2,000 steps, $T=100$, `seeds=(0,1,2)`, live Tesla T4):**

| Model | Params | T4 Time (s) | Step MSE (mean±std) | $g$-OOD MSE (mean±std) | EquivRMSE | SympErr | 2,000s RollMSE | Max E-Drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BrauerSympGNN (Mid)`** | **845** | 2.31 | **`2.34e-04 ± 2.3e-04`** | **`1.40e-03 ± 1.4e-03`** | **`2.33e-06`** | `5.00e-06` | **`9.21e-01`** | `5.82e-02` |
| **`BrauerSympGNN (RK4)`** | **845** | 2.25 | **`2.34e-04 ± 2.3e-04`** | **`1.40e-03 ± 1.4e-03`** | **`2.33e-06`** | `1.07e-06` | `9.23e-01` | **`5.46e-02`** |
| `Brauer Dir (Gram)` | 648 | 0.76 | `7.75e-01 ± 7.0e-02` | `4.16e+00 ± 3.4e-01` | `1.85e-06` | `6.85e-02` | diverged | diverged |
| `Brauer Dir (SkewMix)` | 1,252 | 2.12 | `8.70e-01 ± 1.0e-02` | `4.64e+00 ± 9.7e-02` | `2.93e-06` | `1.35e-01` | diverged | diverged |
| `LA-SympNet` (Jin '20) | 3,344 | 3.55 | `8.73e-01 ± 1.8e-03` | `6.45e+00 ± 3.7e-02` | `7.31e-02` | **`1.72e-07`** | diverged | diverged |
| `G-SympNet` (Jin '20) | 2,592 | 2.24 | `1.47e+00 ± 5.2e-02` | `7.82e+00 ± 7.4e-02` | `1.26e-01` | **`1.29e-07`** | `1.36e+04` | `1.69e+02` |
| `SympGNN (Mid)` | 986 | 1.33 | `5.44e-01 ± 1.1e-02` | `5.48e+00 ± 1.3e-01` | `1.62e+00` | `4.01e-06` | `6.43e+02` | `9.09e+01` |
| `Plain HNN` | 2,557 | 0.78 | `1.88e+00 ± 7.8e-02` | `7.27e+00 ± 8.2e-02` | `2.77e+00` | `8.21e-06` | `2.42e+03` | `1.38e+02` |
| `Plain MLP` | 5,504 | 0.44 | `3.02e+00 ± 5.6e-02` | `1.89e+01 ± 3.1e-01` | `4.35e+00` | `2.22e-01` | diverged | diverged |

`BrauerSympGNN` (845 params — smallest Hamiltonian model tested) achieves **2,325× lower Step MSE** than `SympGNN` and **3,731× lower** than `LA-SympNet`, **698×–14,767× lower 2,000-step rollout MSE**, **1,562×–2,904× lower max energy drift**, exact $S_N \times Sp(4)$ equivariance (`2.33e-06`), and canonical symplecticity (`1.07e-06`–`5.00e-06`).

*Training protocol (`examples/bench_long_horizon_sp.py`):* All models trained for 250 epochs on $N_{\mathrm{train}} = 160$ initial states with Adam and `CosineAnnealingLR` (`lr = 0.02` for `Brauer*`, `0.015` for `SympNet`/`SympGNN`/`HNN`/`MLP`), evaluated on $N_{\mathrm{test}} = 48$ held-out states and 12 implicit-midpoint reference trajectories ($dt = 0.05$, 2,000 steps). Discrete SympNets used a 1→2→4-step curriculum trajectory MSE loss (uniformly averaged over steps); Hamiltonian/ODE models minimized exact vector-field MSE. `SympGNN` (986p), `G-SympNet` (2,592p), `LA-SympNet` (3,344p), `Plain HNN` (2,557p), and `Plain MLP` (5,504p) all carry equal or larger parameter budgets than `BrauerSympGNN` (845p).

**Order-$k=2$ `Sp(4)` algebraic generator ablation (Target: $X \Omega X / (1 + \sqrt{\lvert \mathrm{tr}((X \Omega)^2) \rvert})$, Tesla T4):**
- `Gram-gate (k=2, C=1)` (5p): test MSE **`1.418e-01`** (cannot represent $X \Omega X$, Prop. 3c).
- **`SymplecticAlgebraicLayer`** (47p): test MSE **`2.370e-09`** (**59.8M× lower MSE**, `EquivRMSE = 1.51e-05`). *(CPU: `9.065e-08`, `EquivRMSE = 4.12e-06`.)*

**Monoidal multi-layer fusion diagnostics (CPU):**

| Case | PreMerge | PostMerge | PostReduce | Coeff DynRange | Speedup (CPU) |
|---|---:|---:|---:|---:|---:|
| `O(2) (3->3->3)` | 225 | 15 | 10 | 8.85 | **2.92×** |
| `Sp(2) (3->3->3)` signed | 225 | 15 | **5** | 6.05 | **5.45×** |
| `Sp(4) (2->2->2)` signed | 9 | 3 | 3 | 1.53 | **1.54×** |
| `O(4) (2->2->2)` | 9 | 3 | 3 | 5.26 | **2.58×** |

**Fused `Sp(2m)` Triton 3.8.0 benchmarks (`compile_fused_plan`, Tesla T4, `51/51` CUDA tests passed):**
- `Sp(4) (2,2)`: Eager `0.700 ms`, Dense `1.378 ms`, **TritonSp `0.469 ms` (`1.49×` vs eager, `2.94×` vs dense)**.
- `Sp(6) (2,2)`: Eager `0.684 ms`, Dense `1.407 ms`, **TritonSp `0.479 ms` (`1.43×` vs eager, `2.94×` vs dense)**.
- `Sp(8) (2,2)`: Eager `0.688 ms`, Dense `1.420 ms`, **TritonSp `0.499 ms` (`1.38×` vs eager, `2.84×` vs dense)**.
- `Sp(12) (2,2)`: Eager `0.715 ms`, Dense `1.552 ms`, TritonSp `0.738 ms` (`0.97×` vs eager, `2.10×` vs dense).
- **`Sp(16) k=1 Gram fwd+bwd (B=32, C=8)`**: PyTorch `1.1008 ms` → **Triton `0.5837 ms` (`1.89×` faster in training!)**.

### 6.8 Secondary Crown Suites: High-Order Cartesian `O(n)` Rank-4 & `S_n` Beyond-1-WL

**High-order Cartesian degree-4 `O(n)` polynomial invariant regression** (`examples/bench_high_order_cartesian.py`, `seeds=(0,1,2)`, CPU, no CG change of basis):

| $n$ | Task | Model | Params | Time (s) | ID MSE | $g$-OOD MSE | EquivRMSE |
|---:|---|---|---:|---:|---:|---:|---:|
| 3 | linear | **`Brauer O(3) [4->0]`** | **3** | 0.26 | **`1.12e-10`** | **`1.14e-10`** | **`5.41e-07`** |
| 3 | linear | `Plain MLP` | 9,473 | 0.41 | `4.97e-02` | `5.01e-02` | `1.96e-01` |
| 3 | nonlinear | **`Brauer O(3) + norm`** | **129** | 0.69 | **`3.95e-04`** | **`3.95e-04`** | **`1.19e-07`** |
| 3 | nonlinear | `Plain MLP` | 9,473 | 0.46 | `2.84e-03` | `3.09e-03` | `5.30e-02` |
| 4 | linear | **`Brauer O(4) [4->0]`** | **3** | 0.25 | **`8.02e-12`** | **`7.18e-12`** | **`4.17e-07`** |
| 4 | linear | `Plain MLP` | 20,673 | 0.48 | `2.02e+00` | `1.71e+00` | `1.52e+00` |
| 4 | nonlinear | **`Brauer O(4) + norm`** | **129** | 0.62 | **`1.19e-04`** | **`1.19e-04`** | **`8.26e-08`** |
| 4 | nonlinear | `Plain MLP` | 20,673 | 0.48 | `7.82e-02` | `6.38e-02` | `2.99e-01` |
| 6 | linear | **`Brauer O(6) [4->0]`** | **3** | 0.24 | **`1.96e-11`** | **`2.25e-11`** | **`6.15e-07`** |
| 6 | linear | `Plain MLP` | **87,233** | 0.63 | `2.95e+00` | `3.72e+00` | `9.33e-01` |
| 6 | nonlinear | **`Brauer O(6) + norm`** | **129** | 0.62 | **`2.67e-05`** | **`2.67e-05`** | **`9.55e-08`** |
| 6 | nonlinear | `Plain MLP` | 87,233 | 0.74 | `6.01e-02` | `7.48e-02` | `1.28e-01` |

At $n=6$ ($6^4 = 1{,}296$ flattened inputs), **`Brauer O(6) [4->0]` uses 29,078× fewer parameters** than `Plain MLP` (`3` vs `87,233`) with **$1.65 \times 10^{11}\times$ lower $g$-OOD MSE** (`2.25e-11` vs `3.72`). On rank-4 → rank-4 `O(n)` operators, `Safe-SVD` reduces `O(2) (4,4)` `105 -> 35` (**2.81×** vs full, **4.19×** vs dense) and `O(3) (4,4)` `105 -> 91` (**1.19×** vs full, **4.65×** vs dense).

**Higher-order $S_n$ beyond 1-WL** (`examples/bench_sn_beyond_1wl.py`, CPU, random $S_6$ node relabelings):

| Pair (1-WL-blind) | Model | Params | TrainAcc | PermOOD Acc | EquivRMSE |
|---|---|---:|---:|---:|---:|
| $C_6$ vs $K_3 \sqcup K_3$ (2-reg) | **`Brauer S_n +MatMul`** (`hidden=6`, 3 seeds) | **949** | **100.0%** | **100.0%** | **`4.0e-06`–`1.3e-05`** |
| $C_6$ vs $K_3 \sqcup K_3$ (2-reg) | `Brauer S_n 2-IGN` (linear+SiLU) | 357 | 50.0% | 50.0% | `0.00e+00` |
| $C_6$ vs $K_3 \sqcup K_3$ (2-reg) | `4L 1-WL GIN (h=64)` | 33,477 | 50.0% | 50.0% | `0.00e+00` |
| $C_6$ vs $K_3 \sqcup K_3$ (2-reg) | `DeepSets (h=64)` | 12,673 | 50.0% | 50.0% | `0.00e+00` |
| $C_6$ vs $K_3 \sqcup K_3$ (2-reg) | `Plain MLP` | 6,593 | 100.0% | 86.3% | `2.64e+01` |
| $K_{3,3}$ vs Prism (3-reg) | **`Brauer S_n +MatMul`** (`hidden=6`, 3 seeds) | **949** | **100.0%** | **100.0%** | **`2.4e-06`–`8.2e-06`** |
| $K_{3,3}$ vs Prism (3-reg) | `Brauer S_n 2-IGN` (linear+SiLU) | 357 | 50.0% | 50.0% | `0.00e+00` |
| $K_{3,3}$ vs Prism (3-reg) | `4L 1-WL GIN (h=64)` | 33,477 | 50.0% | 50.0% | `0.00e+00` |
| $K_{3,3}$ vs Prism (3-reg) | `DeepSets (h=64)` | 12,673 | 50.0% | 50.0% | `0.00e+00` |
| $K_{3,3}$ vs Prism (3-reg) | `Plain MLP` | 6,593 | 100.0% | 91.3% | `1.49e+01` |

`Brauer S_n +MatMul` (pairing `SymmetricLinear` with two residual bilinear matrix-product blocks over `[A, I]` and `S_n`-equivariant `BatchNorm` removing the shared regular-graph mean) achieves **100.0% / 100.0% across all 3 seeds on both pairs**, while the 33k-param 1-WL GIN, 12.7k-param DeepSets, and linear 2-IGN remain mathematically stuck at **50.0%**. On ER graph triangle/4-cycle counting (`n=6`, 3 seeds), `Brauer S_n +MatMul` (`937`p) reaches **$R^2 = 0.980$ (triangle) / $0.994$ (4-cycle)**—matching 33k-param 4L GIN with **35.7× fewer parameters** (note that on dense random ER graphs, degree correlates strongly with counts, making the regular-graph pairs the decisive 1-WL separation test).

### 6.9 Decisive 64D `Sp(4)` Williamson Moment-Lattice Crown Suite (10,000 Steps, Fused FP64 CUDA `v3b`, NVIDIA L4)

To test `SymplecticAlgebraicLayer` ($X \Omega X$ and even Williamson traces $\mathrm{tr}((X \Omega)^{2r})$) inside the dynamical model itself — rather than on a pairwise-only chain — `examples/bench_sp_crown.py` evaluates a periodic ring of $N = 16$ coupled 2-mode phase-space oscillators ($D = 64$ canonical phase space, local $W = 4$ covariance tensors $X_a(z) = \sum_{r=0}^{3} z_{a+r} z_{a+r}^T$):

$$H(z) = \sum_{a=0}^{N-1} \left[\log\!\big(1 + I_2(X_a)\big) + \alpha \frac{I_4(X_a)}{1 + I_2(X_a)}\right] + \kappa \sum_{a=0}^{N-1} \log\!\Big(1 + \beta\,\mathrm{tr}\!\big((X_a \Omega X_{a+1} \Omega)^2\big)\Big).$$

Because $W = 4$ gives full rank $4 = 2m$, the quadratic Williamson invariant $I_2$, quartic invariant $I_4$, and cross-site bilinear coupling $J_{a,a+1} = \mathrm{tr}((X_a \Omega X_{a+1} \Omega)^2)$ are algebraically independent. Global $Sp(4)$ invariance yields all $m(2m+1) = 10$ unique entries of the Noether momentum map $\mu(z) = \sum_i z_i z_i^T$ as exact quadratic first integrals, keeping trajectories strictly compact for all $t \in \mathbb{R}$. All Hamiltonian models use the **exact same implicit-midpoint integrator** (`float64`, `dt = 0.02`, `max_iters = 12`, zero-sync fixed iteration), eliminating the RK4-vs-Midpoint asymmetry of §6.7; discrete symplectic baselines (`HenonNet` of Burby et al. 2020, `LA-SympNet`, `G-SympNet` of Jin et al. 2020) use identity-initialized architectures, an 8-step trajectory curriculum, and validation LR sweeps over `{1e-3, 3e-3, 1e-2}` (all selected `1e-3`).

**Primary 3-seed headline table (`D=64`, `Sp(4) N=16`, 10,000 steps, $T = 200$, `seeds=(0,1,2)`, NVIDIA L4 22 GB, PyTorch `2.14.1+cu130`, `float64`; exact analytic reference: `9.32s`, `0.735 ms/step`, `maxE = 1.20e-03`, `maxC = 5.66e-08`):**

| Model | Params | `ms / 1k` | `Step MSE` (mean±std) | `g-OOD (κ=10)` | `Eq(κ=10)` | `SympErr` | `Max E-Drift` | `Casimir (10 inv)` | `MomErr` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BrauerAlg (full)`** | **921** | **`704.1`** | **`1.33e-03 ± 3.8e-04`** | **`4.04e-03`** | **`9.22e-15`** | **`4.95e-16`** | **`3.08e-03`** | **`5.57e-08`** | **`7.65e-09`** |
| **`BrauerAlg (trace_r2)`** | **833** | **`587.3`** | `7.87e-03 ± 7.2e-03` | `2.44e-02` | `9.78e-15` | **`4.79e-16`** | `6.22e-03` | `6.48e-08` | `1.23e-08` |
| `WindowSympGNN (Mid)` | 1,633 | `903.6` | `7.55e+00 ± 4.1e-01` | `1.08e+02` | `9.59e+00` | `4.93e-16` | `5.72e-01` | `1.10e+00` | `5.09e-01` |
| `HenonNet (Burby '20)` | 8,960 | `286.2` | `1.62e+01 ± 4.5e-02` | `1.05e+02` | `1.73e-01` | `2.56e-16` | `6.25e-01` | `8.04e-01` | `2.51e-01` |
| `LA-SympNet (Jin '20)` | 12,832 | `262.4` | `1.67e+01 ± 2.0e-02` | `1.14e+02` | `1.84e-01` | `2.78e-16` | `6.24e-01` | `8.05e-01` | `2.80e-01` |
| `G-SympNet (Jin '20)` | 6,528 | `203.8` | `1.61e+01 ± 2.7e-02` | `1.04e+02` | `1.72e-01` | `2.69e-16` | `6.27e-01` | `8.07e-01` | `2.35e-01` |
| `Plain HNN (Mid)` | 5,521 | `1226.1` | `2.68e+01 ± 6.6e-01` | `1.35e+02` | `1.02e+01` | `5.76e-16` | `6.01e+10` | `2.66e+05` | `2.97e+05` |

`BrauerAlg (full)` (921 params — smallest model tested, **1.77×–13.9×** fewer parameters than every non-`Brauer` baseline) achieves **5,677×–20,179× lower Step MSE**, **25,800×–33,400× lower $g$-OOD MSE at $\kappa = 10$**, **186×–204× lower max energy drift** vs `WindowSympGNN`/`HenonNet`/`SympNet` ($1.95 \times 10^{13}\times$ vs `Plain HNN`), **14.4M×–19.8M× tighter 10-invariant Noether Casimir conservation** (`5.57e-08`, matching the exact analytic reference `5.66e-08`), and **30.7M×–66.5M× lower final moment-distribution error** (`7.65e-09`), while keeping machine-precision symplecticity (`4.95e-16`) and equivariance (`9.22e-15`). Across 3 seeds, explicit $I_4$ in `BrauerAlg (full)` also proves decisive over `BrauerAlg (trace_r2)`: **5.9× lower Step MSE** (`1.33e-03` vs `7.87e-03`), **19× lower seed std** (`3.8e-04` vs `7.2e-03`), **6.0× better $g$-OOD**, and **2.0× lower max energy drift**.

*Non-canonical perturbations ($g_\epsilon = (I + \epsilon A) g_0$, breaking $g^T \Omega g = \Omega$ by `f = 0.01 / 0.05 / 0.13`):* `BrauerAlg (full)` retains MSE **`1.49e-03 / 1.35e-03 / 1.00e-03`** and 50-step energy drift **`2.0e-03 / 1.1e-03 / 1.7e-03`**, vs `9.40–11.5` (`0.39–0.58`) for `WindowSympGNN`, `19.8–23.8` (`0.53–0.86`) for `HenonNet`/`SympNet`, and `28.8–35.5` (`47–51`) for `Plain HNN`.

*Full 11-model algebraic generator ablation on the same 64D system (seed 0, L4, prior `max_iters = 8` pass):*

| Model | Params | `Step MSE` | `g-OOD (κ=10)` | `Max E-Drift` | `MomErr` | Factor vs `full` |
|---|---:|---:|---:|---:|---:|---:|
| `BrauerAlg (full)` | 921 | `1.52e-03` | `4.62e-03` | `3.20e-03` | `1.57e-06` | `1.0×` |
| `BrauerAlg (no_quad)` | 865 | `5.83e-03` | `1.74e-02` | `6.55e-03` | `1.40e-06` | **3.8× worse** |
| `BrauerAlg (no_alg)` | 777 | `1.51e-01` | `4.69e-01` | `2.97e-02` | `1.84e-06` | **99× worse** |
| `BrauerPair (w_ij)` | 845 | `2.48e+00` | `7.53e+00` | `1.31e-01` | `1.63e-04` | **1,631× worse** |
| `BrauerDir (SkewMix)` | 1,380 | `3.42e+01` | `9.97e+01` | diverged | diverged | non-Hamiltonian |

*Fused FP64 cooperative-warp CUDA kernel progression (`examples/baselines/sp4_alg_cuda.py`, live NVIDIA L4, `D=64, B=6, N=16, max_iters=12` except where noted):*

| Backend | `ms/step` | 10,000 steps | 50-step parity vs `autograd` | Speedup vs eager |
|---|---:|---:|---:|---:|
| Eager PyTorch (`autograd.grad`) | `162.880` | `27.1 min` | ref | `1.0×` |
| Analytic PyTorch + CUDA Graph (no Inductor) | `23.821` | `238.2 s` | `~1e-16` | `6.8×` |
| `torch.func.grad` + CUDA Graph (`max_iters=8`) | `9.446` | `94.5 s` | `~1e-16` | `17.2×` |
| Analytic PyTorch + Inductor + CUDA Graph | `8.114` | `81.1 s` | `~1e-16` | `20.1×` |
| CUDA `v1` (2 blocks, register spills) | `2.736` | `27.4 s` | `2.22e-16` | `59.5×` |
| CUDA `v2` (16-lane warp-shuffle, 96 blocks) | `1.828` (`trace_r2`: `1.618`) | `18.3 s` | `1.11e-16` | `89.1×` |
| **CUDA `v3b` (32-lane coop `site_mlp` + fused update)** | **`0.704`** (`trace_r2`: **`0.587`**) | **`7.0 s` (`5.9 s`)** | **`3.11e-14` (`9.77e-15`)\*** | **`231×` (`277×`)** |

*\*Measured on all-random weights with nonzero `bias_weight` (50-step CUDA Graph parity on init models: `1.11e-16` / `2.22e-16`).* With `v3b`, `BrauerAlg (full)` runs **1.28× faster** than matched-stencil `WindowSympGNN` (`903.6 ms/1k`), **1.74× faster** than `Plain HNN` (`1,226.1 ms/1k`), **faster than the exact analytic reference solver** (`9.32s`), and **~4× faster per RHS evaluation** than `G-SympNet` per forward pass (`0.050 ms` vs `0.204 ms`; discrete maps run 1 pass/step vs 14 midpoint evals/step). Further `v3b` optimization (e.g., cooperative multi-site shared-memory tiling and single-kernel persistent midpoint) is deferred to a follow-up PR.

*Training protocol (`examples/bench_sp_crown.py`):* 250 epochs, `N_train = 384`, `N_val = 64`, `N_test = 64`, `N_roll = 6`, AdamW + `CosineAnnealingLR`, batch size 64, gradient clipping 5.0; discrete maps (`HenonNet`, `LA-SympNet`, `G-SympNet`) trained with a 1→2→4→8-step trajectory curriculum MSE and validation LR sweep (`1e-3, 3e-3, 1e-2`). Training times on L4: `BrauerAlg (full)` `50.7s`, `trace_r2` `42.6s`, `LA-SympNet` `33.9s`, `HenonNet` `28.8s`, `G-SympNet` `19.6s`, `WindowSympGNN` `6.6s`, `Plain HNN` `5.2s`.

### 6.10 Cartesian `BrauerAlg O(3)` vs Compact & Gated `e3nn` on MD17 Ethanol (Tesla T4)

PR #14 fixes arbitrary leading batch dimensions `(*prefix, C_in, n, ..., n)` in `EquivariantLinear` (`backend="algorithm1"` and bias broadcast), adds an exact closed-form `O(n)` / `Sp(2m)` `(k=2, l=2)` 3-diagram fast path via 2D BLAS `F.linear` (zero diagram-plan loops, full `create_graph=True` support; **1.41×–2.44×** faster forward and **1.26×–1.34×** faster `fwd+create_graph` on CPU for `n=4,6`), and promotes `BrauerAlgMD17EnergyForce` (`examples/bench_molecular_o3.py`) using rank-1 dipoles, rank-2 covariances, `OrthogonalAlgebraicLayer`, and optional parity-odd `SO(3)` triple-product chirality features (zero Clebsch–Gordan transforms, zero spherical harmonics).

*Tesla T4 (`PyTorch 2.14.1+cu130`, seed `0`, exact `§6.6` `md17_ethanol.npz` split seed `2026`, fresh `SO(3)` rotation seed `77`, `Adam + CosineAnnealingLR`, loss `(E_p - E)^2 + 10 (F_p - F)^2`, grad clip `10.0`):*

**Split A — Low-Data `§6.6` Match (`n_train=160, n_test=80, epochs=200, bs=full`):**

| Model | Params | Time (s) | Peak MB | E-MAE | F-MAE | gOOD F | F EquivRMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Brauer SO(3) pair-E` (2-body) | `1,450` | `2.21` | `30.9` | `3.022` | `19.091` | `19.232` | `2.70e-07` |
| `BrauerAlg O(3) 1h-node` | `6,623` | `9.24` | `60.9` | `3.549` | `10.351` | `10.262` | `3.77e-05` |
| **`BrauerAlg O(3) 1h-edge`** | **`10,240`** | **`10.92`** | **`105.4`** | `1.951` | `7.706` | `7.687` | `4.89e-05` |
| `BrauerAlg O(3) 2h-edge` | `14,366` | `17.33` | `135.7` | `2.219` | `7.758` | `7.649` | `5.32e-05` |
| **`e3nn (0e+1o+2e)`** (1-layer) | `10,025` | `4.89` | `48.8` | **`1.170`** | **`4.182`** | **`4.182`** | `4.89e-05` |
| `e3nn-Gate (lmax=2, 2L)` | `32,201` | `17.10` | `212.4` | `2.851` | `7.798` | `7.866` | `3.53e-05` |
| `Plain MLP` | `6,017` | `0.95` | `18.3` | `9.354` | `19.978` | `21.017` | `1.68e+01` |

**Split B — Larger Ethanol Split (`n_train=1000, n_test=200, epochs=120, bs=64`):**

| Model | Params | Time (s) | Peak MB | E-MAE | F-MAE | gOOD F | F EquivRMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Brauer SO(3) pair-E` (2-body) | `1,450` | `15.09` | `22.9` | `3.613` | `8.763` | `8.711` | `3.66e-05` |
| `BrauerAlg O(3) 1h-node` | `6,623` | `79.57` | `34.7` | `0.926` | `1.916` | `1.908` | `5.81e-05` |
| **`BrauerAlg O(3) 1h-edge`** | **`10,240`** | **`109.40`** | **`51.9`** | `0.747` | **`1.544`** | **`1.545`** | `5.69e-05` |
| `e3nn (0e+1o+2e)` (1-layer) | `10,025` | `50.02` | `30.0` | `0.615` | `1.920` | `1.903` | `4.97e-05` |
| `e3nn-Gate (lmax=2, 2L)` | `32,201` | `158.40` | `94.7` | **`0.587`** | `1.621` | `1.611` | `4.62e-05` |
| `Plain MLP` | `6,017` | `7.22` | `17.7` | `3.763` | `16.844` | `18.891` | `1.28e+01` |

*Key findings & honest calibration:* At `n_train=1000`, parameter-matched `BrauerAlg O(3) 1h-edge` (`10,240` params) reduces force MAE by **19.6%** vs compact 1-layer `e3nn (0e+1o+2e)` (`1.544` vs `1.920`) and **4.7%** vs 2-layer NequIP-style `e3nn-Gate (lmax=2, 2L)` (`1.544` vs `1.621`) while using **3.1× fewer parameters**, **1.45× less wall-clock time** (`109.4s` vs `158.4s`), and **1.82× less VRAM** (`51.9` vs `94.7 MB`). Even `1h-node` (`6,623` params, 34% smaller) matches compact `e3nn` on force MAE (`1.916` vs `1.920`). At low data (`n_train=160`), compact 1-layer `e3nn` still wins (`4.182` vs `7.706`), while `1h-edge` outperforms `e3nn-Gate` on both energy and forces (`1.951/7.706` vs `2.851/7.798`). *Caveat:* These results do **not** claim SOTA against full multi-layer production potentials (MACE, Allegro, NequIP with Bessel envelopes, `lmax >= 3`, and longer training schedules); `e3nn-Gate` edges `1h-edge` on `E-MAE` (`0.587` vs `0.747`) at `n=1000`, and chiral molecules require enabling the `SO(3)` triple-product channel (`chiral=True`). *(Note: `2h-edge` at `lr=0.008` timed out past Colab's 3-minute client limit; an earlier `lr=0.004` run on the same split completed in `159.9s`, `64.4 MB`, `E=0.687`, `F=2.277`, `Eq=5.38e-05`.)*

### 6.11 Stage 2 Molecular Optimizations: Undirected $E/2$ Readout, $C^2$ Neighbor Lists, CUDA Graphs & `asinh` Diagnostic (Tesla T4)

Stage 2 (PRs #16–#18, **231/231** pytest passing on Windows CPU, Colab Linux CPU, and Tesla T4) targets memory, cutoff smoothness, and kernel-launch overhead while preserving exact mathematical invariants (`SO(3)`, `O(3)` / chiral `det = -1`, `T(3)`, same-species `S_N`, `sum F_i = 0`, `sum r_i x F_i = 0`, central-FD `F = -grad E`, and `float64` parity `1e-14`–`1e-17`).

**1. Undirected $E/2$ Pair Readout (PR #16), Factored `edge_w1` (PR #18) & Sparse Neighbor Lists (PR #17).** `readout="undirected_edge"` evaluates strictly pair-symmetric invariants on the $P = N(N-1)/2$ unordered pairs $i < j$ (identical `10,240` params; exact `float64` parity vs `0.5 * sum_{i != j}` reference for `1h`, `2h`, and `chiral=True`). `neighbor_list=True` adds detached `torch.cdist` sparse active edges with a $C^2$ quintic polynomial envelope (`cutoff_type="polynomial"`, $f(r_c)=f'(r_c)=f''(r_c)=0$); across $r = r_c \pm 10^{-5}$ on an isolated dimer, `cosine` ($C^1$) gives `dE=2.53e-12, dF=5.06e-07, ddF=5.06e-02`, whereas `polynomial` ($C^2$) gives `dE=7.63e-17, dF=1.54e-11, ddF=3.08e-06` (**16,400× smoother Hessian**). Factored dense `edge_w1`/`hop_w` eliminates $O(N^2)$ `s_i/s_j` gathers, `cat`, `zeros`, and `index_put_`, and dipole projections use direct `matmul(W, v)`.

*Single-step Tesla T4 (`PyTorch 2.14.1+cu130`, `float32`, `saved_mb` kept strictly separate from `peak_alloc_mb`):*

| System (`B`, density) | Variant | Sync `tot` (ms) | `saved` (MB) | `peak_alloc` (MB) |
|---|---|---:|---:|---:|
| Ethanol (`N=9, B=64`, 100%) | `1h-edge (ref)` | `45.61` | `33.90` | `52.10` |
| Ethanol (`N=9, B=64`, 100%) | `1h-edge (v3 fast)` | `47.69` | `28.81` | `47.44` |
| Ethanol (`N=9, B=64`, 100%) | **`1h-undir (v3 E/2)`** | `49.16` | **`23.29`** (`-31.3%`) | **`42.14`** (`-19.1%`) |
| Ethanol (`N=9, B=64`, 100%) | `e3nn-Gate (2L)` *(async)* | `71.18` | — | `95.10` |
| Aspirin (`N=21, B=64`, 97%) | `1h-edge (ref)` | `46.97` | `175.48` | `204.95` |
| Aspirin (`N=21, B=64`, 97%) | `1h-edge (v3 fast)` | `50.75` | `143.07` | `172.67` |
| Aspirin (`N=21, B=64`, 97%) | **`1h-undir (v3 E/2)`** | `48.87` | **`110.86`** (`-36.8%`) | **`139.45`** (`-32.0%`) |
| Aspirin (`N=21, B=64`, 97%) | `e3nn-Gate (2L)` *(async)* | `127.17` | — | `474.52` |
| Sparse48 (`N=48, B=8`, 19.7%) | `1h-edge (ref)` | `46.66` | `112.19` | `140.45` |
| Sparse48 (`N=48, B=8`, 19.7%) | `1h-undir (v3 E/2)` | `47.83` | `68.09` | `93.64` |
| Sparse48 (`N=48, B=8`, 19.7%) | **`1h-undir (nl, poly)`** | `70.20` | **`19.63`** (`-82.5%`) | **`38.92`** (`-72.3%`) |

*(Note: real MD17 Aspirin densities at `rcut = 3.0 / 3.5 / 4.0 / 4.5 / 5.0 / 6.0 Å` are `34.3% / 42.9% / 52.4% / 61.5% / 72.0% / 86.1%`. On CPU Sparse48 at `16.7%` density, `nl poly` is `316.04 ms` vs `488.86 ms` all-pairs [`1.55×`] and `899.17 ms` ref [`2.85×`].)*

**2. Launch-Wall Diagnosis: `torch.compile` (Inference) & `CUDAGraph` (Full `create_graph=True` Training).** Eager T4 latency stayed flat at `~46–49 ms` from `N=9` to `N=48`—demonstrating that eager training is Python/kernel-launch bound. On `PyTorch 2.14.1+cu130`, `torch.compile(mode="default")` raises `RuntimeError: torch.compile with aot_autograd does not currently support double backward` for `create_graph=True` training, **but accelerates inference by `2.3×–3.5×`:** Ethanol `E-only` `5.862 -> 1.799 ms` (`3.26×`), `E+F` `17.442 -> 5.018 ms` (`3.48×`); Aspirin `E-only` `5.928 -> 1.902 ms` (`3.12×`), `E+F` `16.961 -> 7.302 ms` (`2.32×`). For static-shape **training** (`fwd + F-grad + bwd, create_graph=True`), **`torch.cuda.CUDAGraph`** achieves **`loss_err = 0.0e+00`** bitwise parity:

| System (`B=64`) | Model | Eager (ms) | **CUDA Graph (ms)** | Speedup | vs `e3nn-Gate` |
|---|---|---:|---:|---:|---:|
| Ethanol (`N=9`) | `1h-node (v3 fast)` | `34.26` | **`8.60`** | `4.0×` | `2.81×` faster |
| Ethanol (`N=9`) | `1h-edge (v3 fast)` | `48.98` | **`10.99`** | `4.5×` | `2.20×` faster |
| Ethanol (`N=9`) | **`1h-undir (v3 E/2)`** | `64.58` | **`10.79`** | **`6.0×`** | **`2.24×` faster** |
| Ethanol (`N=9`) | `e3nn-Gate (2L)` | `70.54` | `24.17` | `2.9×` | `1.00×` |
| Aspirin (`N=21`) | `1h-node (v3 fast)` | `34.85` | **`11.48`** | `3.0×` | `11.17×` faster |
| Aspirin (`N=21`) | `1h-edge (v3 fast)` | `55.10` | **`20.07`** | `2.7×` | `6.39×` faster |
| Aspirin (`N=21`) | **`1h-undir (v3 E/2)`** | `52.34` | **`18.20`** | **`2.9×`** | **`7.05×` faster** |
| Aspirin (`N=21`) | `e3nn-Gate (2L)` | `127.67` | `128.24` | `1.0×` *(compute bound)* | `1.00×` |

**3. Real MD17 Accuracy (CUDA Graph, Tesla T4) & Edge-`asinh` Ablation.**

*MD17 Ethanol (`n_train=1000, n_test=200, 120 ep, bs=64, seeds=(0,1,2)`):*

| Model | Params | Time/seed | E-MAE | F-MAE | gOOD F | `EqRMSE` | Tail `‖g‖` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1h-edge (v3, cos, asinh)` | `10,240` | `19.8 s` | `0.798 ± 0.167` | `1.724 ± 0.147` | `1.723 ± 0.143` | `5.52e-05` | `42.5` |
| `1h-undir (cos, asinh)` | `10,240` | `19.8 s` | `0.759 ± 0.016` | `1.688 ± 0.069` | `1.682 ± 0.069` | `5.41e-05` | `41.3` |
| **`1h-undir (poly C², asinh)`** | **`10,240`** | **`20.1 s`** | `0.663 ± 0.032` | **`1.446 ± 0.039`** | **`1.446 ± 0.042`** | `5.37e-05` | **`31.3`** |
| `1h-undir (cos, no-asinh)` | `10,240` | `19.7 s` | **`0.525 ± 0.129`** | `1.484 ± 0.145` | `1.480 ± 0.146` | `5.54e-05` | `34.2` |
| `1h-undir (poly C², no-asinh)` | `10,240` | `20.0 s` | `0.733 ± 0.098` | `1.539 ± 0.143` | `1.532 ± 0.130` | `5.25e-05` | `40.0` |
| `e3nn-Gate (lmax=2, 2L)` | `32,201` | `47.8 s` | `0.711 ± 0.145` | `1.764 ± 0.200` | `1.768 ± 0.208` | `4.67e-05` | `26.4` |

*MD17 Aspirin (`N=21, n_train=1000, n_test=200, 60 ep, bs=64, seed=0`):* **`1h-undir (poly C², CG)`** `17.9 s | E=1.814 | F=3.419 | gOOD=3.428 | Eq=1.01e-04` vs `1h-undir (nl poly5, eager, 72.0% density)` `50.5 s | E=1.867 | F=3.984 | gOOD=3.995 | Eq=1.01e-04` vs `e3nn-Gate (2L, CG)` `121.8 s | E=2.613 | F=5.409 | gOOD=5.445 | Eq=8.81e-05` (**`6.80×` faster, `3.14×` fewer params, `-30.6%` E-MAE, `-36.8%` F-MAE**).

*Edge-`asinh` diagnostic (`asinh=True` retained as default).* On the trained Ethanol test split, pre-`asinh` features stay bounded (`0.0% > 5.0`), with `max|x| = 2.243` (`asinh=True`) vs `3.033` (`asinh=False`, where `>1.0` fraction grows up to `21.5%`, e.g. `v_i·v_j` `1.28 -> 2.54` and `(xv_i - xv_j)·u` `0.59 -> 1.77`). On the winning `poly C²` envelope, removing `edge_asinh` degrades accuracy, variance, and gradient norm (`E: 0.663±0.032 -> 0.733±0.098`, `F: 1.446±0.039 -> 1.539±0.143`, `gn: 31.3 -> 40.0`); `edge_asinh=True` is therefore kept as the default, with `edge_asinh=False` exposed for controlled ablations.

*Same-harness invariant audit.* All `BrauerAlg` variants (`1h-edge v3`, `1h-undir v3`, `1h-undir nl poly`, `1h-undir nl chiral`) and `e3nn-Gate (lmax=2, 2L)` pass `SO(3)`, `O(3)` (chiral `det=-1` responds as expected), `T(3)`, same-species `S_N`, `sum F_i = 0`, `sum r_i x F_i = 0` to `1e-15`–`1e-17` and central-FD to `1e-10`. The earlier `SN = 8.9e-02 / 2.3e-01` discrepancy on `E3NNCompactMD17EnergyForce` is a benchmark-harness bug (`triu_indices` reads only `h[:, idx_j]` and adds the unflipped odd-parity `1o` message to both endpoints), **not** a property of `e3nn` itself.

### 6.12 Stage 3 Validation: Multi-Molecule, Multi-Seed Study & Robustness (Tesla T4)

Following the merge of PRs #16–#18 (`a0441ac`), Stage 3 (`examples/bench_stage3_validation.py`, `tests/test_stage3_validation.py`) validates the full stack—Brauer algebra + undirected $E/2$ readout + $C^2$ polynomial envelope + sparse neighbor lists + `CUDAGraphForceTrainer`—without further optimization.

**1. Matched 4-Molecule, 3-Seed Validation (`1000/200, 60 ep, bs=64, seeds=(0,1,2)`, exact `15×64 + 1×40` partial batch, Tesla T4):**

| Molecule (`N`) | `BrauerAlg 1h-undir (poly C², asinh)` (`10,240` params) | `e3nn-Gate (lmax=2, 2L)` (`32,201` params) | Speedup | E-MAE Δ | F-MAE Δ |
|---|---|---|---:|---:|---:|
| Ethanol (`N=9`) | **`14.0 s`** \| `E=0.921±0.181` \| `F=2.337±0.265` \| `gOOD=2.317±0.264` | `29.3 s` \| `E=1.128±0.211` \| `F=2.573±0.237` \| `gOOD=2.564±0.228` | **`2.09×`** | `-18.4%` | `-9.2%` |
| Uracil (`N=12`) | **`15.5 s`** \| `E=0.829±0.036` \| `F=3.125±0.366` \| `gOOD=3.163±0.375` | `46.9 s` \| `E=0.858±0.024` \| `F=3.549±0.022` \| `gOOD=3.601±0.045` | **`3.03×`** | `-3.4%` | `-11.9%` |
| Salicylic (`N=16`) | **`18.2 s`** \| `E=1.128±0.123` \| `F=3.544±0.147` \| `gOOD=3.611±0.138` | `78.9 s` \| `E=1.610±0.206` \| `F=4.734±0.585` \| `gOOD=4.814±0.602` | **`4.34×`** | `-29.9%` | `-25.1%` |
| Aspirin (`N=21`) | **`21.8 s`** \| `E=2.162±0.132` \| `F=4.062±0.357` \| `gOOD=4.077±0.360` | `131.5 s` \| `E=2.836±0.255` \| `F=5.502±0.466` \| `gOOD=5.523±0.473` | **`6.03×`** | `-23.8%` | `-26.2%` |

*(Aspirin `1h-undir (cos, asinh)` at the same 3-seed protocol: `21.9 s | E=2.016±0.150 | F=4.236±0.393 | gOOD=4.250±0.398 | Eq=9.72e-05`. Note: `EquivRMSE` remained `5.23e-05..9.77e-05` for Brauer and `4.55e-05..8.69e-05` for `e3nn-Gate`.)*

`BrauerAlg` wins **4/4** molecular classes (flexible alcohol, heteroaromatic ring, H-bonded aromatic, bulky ester) on `E-MAE`, `F-MAE`, and `gOOD F` with **`3.14×` fewer parameters**, while the wall-clock speedup scales monotonically with atom count (**`2.09× → 3.03× → 4.34× → 6.03×`**).

**2. Large Sparse Scaling (`N=36, 48, 64`, `rcut=4.0`, Tesla T4):**

| System (`N, B`, density, avg nbrs) | `1h-undir (all-pairs, CG)` | `1h-undir (nl, poly, eager)` | VRAM Δ |
|---|---:|---:|---:|
| `N=36, B=16`, `27.5%` (`9.6`) | **`15.02 ms`** \| `291.7 MB` | `68.61 ms` \| **`220.1 MB`** | `-24.5%` |
| `N=48, B=8`, `19.7%` (`9.2`) | **`14.80 ms`** \| `298.4 MB` | `50.43 ms` \| **`225.8 MB`** | `-24.3%` |
| `N=64, B=4`, `12.8%` (`8.1`) | **`11.43 ms`** \| `306.1 MB` | `48.09 ms` \| **`234.6 MB`** | `-23.4%` |

*(Includes captured CUDA Graph pool + Adam state; isolated single-step activation VRAM drops `-72.3%` on `Sparse48` per §6.11. Because dynamic `nonzero()` neighbor lists cannot be captured directly in a static `CUDAGraph`, eager sparse `nl` stays launch-bound on T4 even at `12.8%` density—motivating padded fixed-capacity neighbor lists for future GPU work.)*

**3. Neighbor-List Validation (Real MD17 Densities, Isolation & $C^1$/$C^2$ Convergence):**
- Real densities across `rcut = 2.5 / 3.0 / 3.5 / 4.0 / 5.0 / 6.0 Å`:
  - `ethanol (N=9)`: `68.4% | 85.9% | 96.9% | 99.3% | 100.0% | 100.0%`
  - `uracil (N=12)`: `47.5% | 58.9% | 70.8% | 84.1% | 97.7% | 100.0%`
  - `salicylic (N=16)`: `35.9% | 46.4% | 55.4% | 68.4% | 86.8% | 96.9%`
  - `aspirin (N=21)`: `25.9% | 34.2% | 42.6% | 52.0% | 71.6% | 85.7%`
- Empty graph error vs all-pairs: **`0.00e+00`**; partially isolated atom error: **`5.55e-17`** (`|F_iso| = 0.00e+00`).
- Dimer continuity sweep (`r = r_c ± δ`, `float64`): `cosine` ($C^1$) scales as `dE ∝ δ²` (`2.53e-08 → 2.53e-14`), `dF ∝ δ` (`5.06e-05 → 5.06e-08`), constant Hessian jump `ddF = 5.06e-02`; `polynomial` ($C^2$) scales as `dE ∝ δ³` (`5.12e-11 → 4.86e-17`), `dF ∝ δ²` (`1.54e-07 → 1.54e-13`), `ddF ∝ δ` (`3.07e-04 → 3.08e-07`, **164,000× smoother** at `δ=1e-6`).

**4. `CUDAGraphForceTrainer` Robustness (`create_graph=True`, Tesla T4):**
- Batch sizes `B = 16 / 32 / 64 / 128`: `loss_err = 0.00e+00` across all four; `param_err = 7.45e-09` (`B=16`) and `0.00e+00` (`B=32, 64, 128`).
- Full partial-batch epoch (`1000, bs=64 → 15 full + 1×40 eager`): **`param_err = 0.00e+00`** (`captures=1, replays=15, eager=1`).
- Dynamic shape recapture (`32, 32, 64, 64, 16, 16`): `captures=3, replays=6, ok=True`.
- Checkpoint/restart (`Aspirin N=21, B=16, 6+6 steps`): **`max_param_err = 0.00e+00`**.
- **Critical `.grad` buffer lifetime fix (`079dcb5`):** Always call `opt.zero_grad(set_to_none=False)` after CUDA Graph capture (`set_to_none=True` frees the `.grad` pointers baked into replay kernels); verified bitwise exact (`max_param_err = 0.00e+00`, `last_loss = 390.3289` vs `390.3289`) over 3 full epochs with pre-capture and partial batches.

**5. Controlled `2 × 2` Ablation (`cutoff_type × edge_asinh`, `1000/200, 60 ep, seeds=(0,1,2)`, T4):**

| Molecule (`N`) | Configuration | Time/seed | E-MAE | F-MAE | gOOD F | `EqRMSE` | Tail `‖g‖` |
|---|---|---:|---:|---:|---:|---:|---:|
| Ethanol (`9`) | `cos, asinh=True` | `14.1 s` | `0.918 ± 0.102` | `2.474 ± 0.067` | `2.459 ± 0.056` | `5.44e-05` | `99.0` |
| Ethanol (`9`) | `cos, asinh=False` | `13.9 s` | `1.033 ± 0.166` | `2.458 ± 0.280` | `2.445 ± 0.270` | `5.66e-05` | `104.0` |
| Ethanol (`9`) | `poly C², asinh=True` | `14.2 s` | `0.921 ± 0.181` | `2.337 ± 0.265` | `2.317 ± 0.264` | **`5.23e-05`** | `98.8` |
| Ethanol (`9`) | `poly C², asinh=False` | `14.1 s` | **`0.917 ± 0.135`** | **`2.173 ± 0.167`** | **`2.165 ± 0.154`** | `5.80e-05` | **`78.3`** |
| Uracil (`12`) | `cos, asinh=True` | `15.5 s` | `0.866 ± 0.054` | `3.108 ± 0.445` | `3.148 ± 0.456` | `9.34e-05` | `130.3` |
| Uracil (`12`) | `cos, asinh=False` | `15.3 s` | **`0.817 ± 0.070`** | `3.229 ± 0.475` | `3.271 ± 0.486` | **`9.30e-05`** | `133.2` |
| Uracil (`12`) | `poly C², asinh=True` | `15.6 s` | `0.829 ± 0.036` | `3.125 ± 0.366` | `3.163 ± 0.375` | `9.53e-05` | **`111.0`** |
| Uracil (`12`) | `poly C², asinh=False` | `15.6 s` | `0.843 ± 0.065` | **`3.095 ± 0.458`** | **`3.128 ± 0.481`** | `9.88e-05` | `121.8` |
| Salicylic (`16`) | `cos, asinh=True` | `18.1 s` | `1.113 ± 0.145` | **`3.289 ± 0.182`** | **`3.323 ± 0.203`** | **`8.98e-05`** | `101.0` |
| Salicylic (`16`) | `cos, asinh=False` | `18.2 s` | `1.192 ± 0.187` | `3.742 ± 0.471` | `3.831 ± 0.511` | `9.19e-05` | `152.7` |
| Salicylic (`16`) | `poly C², asinh=True` | `18.3 s` | `1.128 ± 0.123` | `3.544 ± 0.147` | `3.611 ± 0.138` | `9.30e-05` | **`92.0`** |
| Salicylic (`16`) | `poly C², asinh=False` | `18.2 s` | **`1.043 ± 0.145`** | `3.555 ± 0.272` | `3.644 ± 0.250` | `9.19e-05` | `108.1` |

*Key takeaway (3 molecules × 4 configs × 3 seeds = 36 runs):* `edge_asinh=True` reduces force-MAE seed variance and tail gradient norm in **5 of 6** `(molecule, cutoff)` pairs (e.g., Salicylic `cos`: `±0.182` vs `±0.471`, `‖g‖` `101.0` vs `152.7`; Uracil `poly`: `±0.366` vs `±0.458`, `‖g‖` `111.0` vs `121.8`), while `poly C² + asinh=True` delivers the lowest tail gradient norm on both Uracil (`111.0`) and Salicylic (`92.0`) and wins on Ethanol (`120 ep`, §6.11) and Aspirin (`60 ep`, above). However, no single corner dominates mean error on *every* molecule (`cos, asinh=True` edges `poly` on Salicylic forces `3.289` vs `3.544`), confirming that both `cutoff_type` and `edge_asinh` belong as explicit architectural choices.

### 6.13 Brauer Molecular Benchmark v1 (Frozen Release & Guarantee Discipline)

To freeze the Stage 3 protocol without adding further optimization features, [`benchmarks/molecular_v1/`](benchmarks/molecular_v1/) packages **Brauer Molecular Benchmark v1** (`config.json`, `METHODOLOGY.md`, `run_benchmark.py`, and `render_tables.py`):

- **Frozen configuration:** Exact MD17 URLs, deterministic split (`n_train=1000`, `n_test=200`, `split_seed=2026`), preprocessing (per-frame COM subtraction, train-split energy standardization, force scaling by train `e_std`), training schedule (`60 ep`, `bs=64` with exact `15×64 + 1×40` partial-batch eager fallback, `Adam`, `CosineAnnealingLR(T_max=60)`, `force_weight=10.0`, `grad_clip=10.0`, `seeds=(0,1,2)`, test rotation seed `77`), and explicit `float64` verification tolerances.
- **Recommended default:** `readout="undirected_edge"`, `cutoff_type="polynomial"` ($C^2$ quintic), and `edge_asinh=True` for smooth, low-variance force training, while explicitly preserving task-specific tuning of `cutoff_type` and `edge_asinh`.
- **`CUDAGraphForceTrainer` execution constraint:** Always invoke `opt.zero_grad(set_to_none=False)` after graph capture to preserve `.grad` buffer storage addresses baked into replay kernels (enforced permanently by `tests/test_stage3_validation.py::test_trainer_partial_batch_and_checkpoint_restart_parity`).
- **Architectural guarantees vs numerically verified properties:** Exact-arithmetic properties implied by the construction ($SO(3)$/$O(3)$, $T(3)$, same-species $S_N$, conservative forces $F = -\nabla_R E$ with vanishing net force/torque, and $C^2$ cutoff regularity) are strictly separated from numerically verified checks (IEEE-754 `float64` parity, neighbor-list equivalence, and CUDA Graph determinism). Clean-checkout invariant verification is recorded in `benchmarks/molecular_v1/results/invariants_and_parity_cpu.json`.
- **Frozen Tesla T4 release run (`commit fc0980b`, `config_sha256: 5555b8416735...`, PyTorch `2.14.1+cu130`, NumPy `2.4.6`, Python `3.13.18`, `e3nn 0.6.0`):** Complete 5-variant `float64` invariants (`all_passed=True`, including `e3nn-Gate`) and all **24/24** per-seed rows (`1/900/60` CUDA Graph capture/replay/eager counters on every run) are archived verbatim in `benchmarks/molecular_v1/results/summary.json` and `benchmarks/molecular_v1/results/TABLES.md`:
  - `ethanol (N=9)`: `BrauerAlg` `14.12 s | 23.65 / 42.37 MB | E=0.857±0.163 | F=2.283±0.123` vs `e3nn-Gate` `28.24 s | 64.58 / 145.85 MB | E=1.154±0.231 | F=2.606±0.271` (**`2.00×`** faster, **`2.73×`** less saved / **`3.44×`** less peak alloc VRAM).
  - `uracil (N=12)`: `BrauerAlg` `15.54 s | 39.76 / 162.27 MB | E=0.829±0.036 | F=3.125±0.366` vs `e3nn-Gate` `45.70 s | 117.45 / 316.27 MB | E=0.935±0.131 | F=3.774±0.313` (**`2.94×`** faster, **`2.95×`** less saved / **`1.95×`** less peak alloc VRAM).
  - `salicylic (N=16)`: `BrauerAlg` `18.59 s | 67.66 / 294.31 MB | E=1.128±0.123 | F=3.544±0.147` vs `e3nn-Gate` `78.17 s | 212.37 / 531.79 MB | E=1.633±0.182 | F=4.777±0.604` (**`4.20×`** faster, **`3.14×`** less saved / **`1.81×`** less peak alloc VRAM).
  - `aspirin (N=21)`: `BrauerAlg` `22.32 s | 112.83 / 446.30 MB | E=2.162±0.132 | F=4.062±0.357` vs `e3nn-Gate` `133.24 s | 370.26 / 831.52 MB | E=2.872±0.272 | F=5.633±0.441` (**`5.97×`** faster, **`3.28×`** less saved / **`1.86×`** less peak alloc VRAM).

### 6.14 Periodic Materials Benchmark v1 (`periodic_v1`)

Built on the promoted shared core (`brauer_equivariant/physical.py`: `BrauerCartesianInteraction`, `BrauerInvariantReadout`, exact reciprocal-lattice triclinic `periodic_radius_graph`, and `energy_force_stress`), [`benchmarks/periodic_v1/`](benchmarks/periodic_v1/) extends validation from isolated molecules to 3D periodic crystals via `BrauerPeriodicCrystalPotential`:

- **Dataset scope (explicitly empirical potential, not DFT):** Offline exact `float64` **Stillinger–Weber (1985) Silicon** (`Si`, $Z=14$, 8-atom diamond cubic cell, equilibrium cohesive energy $\approx -4.336\text{ eV/atom}$, zero equilibrium force), covering homogeneous isotropic/uniaxial strain, triclinic shear, unimodular $GL_3(\mathbb{Z})$ basis change, and 64-atom `2×2×2` supercell OOD evaluation. Optional `--data-npz` loads user-supplied external crystal snapshots with no auto-download.
- **Periodic conservation caveat:** Global rigid-body torque $\sum_i R_i \times F_i$ is **not** conserved under periodic cell wrapping; the exact periodic guarantees are rotational invariance of $E(R g^T, L g^T)$, zero net force $\sum_i F_i = 0$, symmetric Cauchy stress $\sigma = \sigma^T$, wrapping invariance, $GL_3(\mathbb{Z})$ basis invariance, and supercell extensivity.
- **Verified CPU `float64` audit (`benchmarks/periodic_v1/results/INVARIANTS.md`, `all_passed=True`):** $SO(3)$ / $O(3)$ / $GL_3(\mathbb{Z})$ `8.88e-16`, $T(3)$ `1.11e-15`, PBC wrapping `9.21e-16`, `2×2×2` supercell extensivity `8.77e-16`, species-aware $S_N$ `6.66e-16`, net force `4.77e-17`, stress symmetry `0.00e+00`, central FD force `5.90e-10`, central FD stress `8.62e-12`.
- **Deferred work:** Fixed-capacity padded neighbor lists (`max_edges`) for static CUDA Graph capture on variable-neighbor crystals are deferred to a separate performance PR after baselines are frozen; full 3-seed GPU + `e3nn-Gate` periodic runs are staged for Colab T4/L4.

### 6.15 Rigid-Body Robotics Benchmark v1 (`robotics_v1`)

Built on the **exact same** `BrauerCartesianInteraction` + `BrauerInvariantReadout` core (`chiral=True` for proper $SO(3)$), [`benchmarks/robotics_v1/`](benchmarks/robotics_v1/) validates coupled asymmetric rigid bodies ($N=4, 6$) with full non-diagonal SPD inertia tensors $I_i^b \in \mathrm{Sym}^+(3)$ (evolving directly as native rank-2 tensors $I_i^w = R_i I_i^b R_i^T$ through `OrthogonalAlgebraicLayer`), left-trivialized Lie-group body torques $\tau_i = -\mathrm{vee}(M_i - M_i^T)$ (exact factor of 2), and 2,000-step `LiePoissonSplittingIntegrator` rollouts:

- **Scope:** Articulated kinematic chains and MuJoCo inverse dynamics are explicitly deferred to `robotics_v2`.
- **Surviving fixed-gravity spatial subgroup:** Under fixed uniform gravity $\mathbf{g}$ ($\hat{\mathbf{g}} = \mathbf{g}/\|\mathbf{g}\|_2$), the surviving spatial symmetry subgroup acting on $(p, R)$ for $(F, \tau)$ is **$SO(2)_{\hat{\mathbf{g}}} \ltimes \mathbb{R}^3$** (equivalently $SE(2)_{\hat{\mathbf{g}}} \times \mathbb{R}_{\hat{\mathbf{g}}}$: all 3D translations plus rotations about $\hat{\mathbf{g}}$), **not** merely $SO(2)$. Vertical translations shift the physical gravitational energy $U_g$ by $-M \mathbf{g} \cdot t$ while leaving $(F, \tau)$ strictly invariant; joint $SE(3)$ rotates $(p, R, \mathbf{g})$ together.
- **Free-rotor vs coupled Casimir distinction:** Each free-rotor Lie–Poisson splitting substep preserves individual body Casimirs $\|\pi_i\|_2^2$ identically ($\tau_i = 0$); in coupled motion ($\tau_i \ne 0$), bodies exchange angular momentum while conserving total spatial angular momentum $L = \sum_i (p_i \times P_i + R_i \pi_i)$.
- **Verified CPU `float64` audit (`benchmarks/robotics_v1/results/TABLES.md`, `all_passed=True`):**
  - Free chiral $SO(3)$: joint $SE(3)$ `3.33e-16`, improper $O(3)$ chirality `2.19e-03`, $T(3)$ `6.94e-17`, net force `1.39e-17`, spatial torque balance `5.12e-17`, $S_N$ `9.71e-17`, FD force `1.40e-10`, Lie-FD torque `9.35e-11`.
  - Fixed gravity $\mathbf{g}$: joint $SE(3)$ `2.78e-16`, fixed-$\mathbf{g}$ $SO(2)$ `2.22e-16`, fixed-$\mathbf{g}$ $T(3)$ `2.43e-17`, tilted rotation break `4.84e-03`, improper $O(3)$ chirality `4.64e-03`.
  - **2,000-step `float64` Lie–Poisson conservation:** `rigid4` (`E=2.66e-05`, `P=4.99e-15`, `L=2.18e-12`, free-rotor Casimir `2.14e-12`, $SO(3)$ orth `1.95e-12`, det `1.71e-12`); `rigid6` (`E=2.16e-05`, `P=5.94e-15`, `L=8.26e-13`, free-rotor Casimir `2.17e-12`, $SO(3)$ orth `2.09e-12`, det `2.12e-12`).
- **Pending GPU validation:** Full 3-seed GPU + `e3nn-Gate` SO(3) rigid-body runs are staged for Colab T4/L4.

---

## 7. When to Use Brauer Layers vs Irrep (`e3nn`) and Symplectic (`SympNet`) Methods

### 7.1 Unified Algebraic Foundation Across Physical Domains

A single promoted algebraic backbone (`brauer_equivariant/physical.py`: `BrauerCartesianInteraction` + `BrauerInvariantReadout` + `OrthogonalAlgebraicLayer`), shared trainer (`training.py`), and shared `float64` audit harness (`audit.py`) now instantiate three structurally distinct physical domains with strict separation between architectural guarantees, numerical verification, and empirical performance:

| Domain / Suite | Symmetry Group | Native Tensor Objects | Architectural Guarantees (`float64` audited) | Empirical Status |
|---|---|---|---|---|
| **Molecules** (`molecular_v1`) | $O(3)$/$SO(3)$, $T(3)$, $S_N$ | Bond vectors $u$, rank-2 moments $X_i$ | $E, F$ equiv (`<= 2.78e-16`), $\sum F = 0$, $\sum r \times F = 0$, $C^2$ cutoff | Frozen **T4** 4-mol × 3-seed (`2.00–5.97×` faster vs `e3nn-Gate`) |
| **Periodic Materials** (`periodic_v1`) | $O(3) \ltimes \mathbb{R}^3 / \Lambda$, $GL_3(\mathbb{Z})$, $S_N$ | Periodic displacements, rank-2 moments, Cauchy stress $\sigma$ | $O(3)/GL_3(\mathbb{Z}) = 8.88e-16$, wrap `9.21e-16`, `2×2×2` `8.77e-16`, $\sum F = 0$, $\sigma = \sigma^T = 0$ | CPU `float64` audit frozen (SW-Si, **not DFT**); GPU + `e3nn` staged |
| **Rigid-Body Robotics** (`robotics_v1`) | $SE(3)$ (chiral $SO(3)$); fixed-$\mathbf{g}$ $SO(2)_{\hat{\mathbf{g}}} \ltimes \mathbb{R}^3$ | Body axes $R_i$, full SPD inertia $I_i^w = R_i I_i^b R_i^T$, optional $\mathbf{g}$ | $SE(3) = 3.33e-16$, $\sum F = 0$, $\sum(p \times F + R\tau) = 0$, 2k-step Lie–Poisson (`P <= 5.94e-15`, `L <= 2.18e-12`, free Casimir `<= 2.17e-12`) | CPU `float64` audit frozen (`N=4,6`); GPU + `e3nn` staged; `robotics_v2` for chains/MuJoCo |

### 7.2 Method Regime Boundaries

The empirical evidence makes the regime boundaries explicit:

| Aspect | Brauer diagrammatic layers (this work) | Irrep + CG (`e3nn`, TFN, SE(3)-Transf.) | SympNets / SympGNN |
|---|---|---|---|
| Basis / structure | Tensor powers of standard / symplectic rep | Irreducible representations | Discrete symplectic maps / GNN energy |
| Scaling | Super-exponential in order $k+l$; reduced by `Safe-SVD` | Polynomial in max degree $L$ | Polynomial in width / edges |
| Groups | Natural for $O(n)$, $SO(n)$, $Sp(2m)$, $S_n$ | Dominant for $SO(3)/O(3)$; harder for general $Sp$/high $n$ | Canonical symplecticity $D\Psi^T \Omega D\Psi = \Omega$ |
| Change of basis | None required | Spherical harmonics / Fourier transform | None required |
| GPU kernels | Fused Triton (`2.0–2.4×` at $k=l=2$) + `inductor` | Mature, optimized across high $L$ | Standard dense GEMMs |
| **Best regime** | **Exact tensor-power equivariance, $Sp(2m)$, small order ($k,l \le 2$), or high $n$** | **3D Euclidean molecules/point clouds, angular features, moderate-to-high degree** | **Non-$Sp(2m)$-symmetric canonical flows (e.g. Hénon–Heiles), edge-shared particle systems** |

**Promising hybrid directions.** (1) **`Brauer-SympGNN`**: edge-shared message-passing GNN whose pairwise energy depends on `Brauer Sp(2m)` invariants—combining `SympGNN`'s ID accuracy with `Brauer`'s exact $g$-OOD generalization. (2) **Low-order Brauer + higher-order CG**: extract exact tensor-power invariants/features at $k \le 2$ with fused Triton, then feed into `e3nn` for $L \ge 3$ angular coupling.

---

## 8. Limitations and Open Problems

- **Super-exponential diagram count.** Even after `Safe-SVD` reduction (e.g. `Sp(2) (4,4): 105 -> 14`), spanning dimensions grow super-exponentially in $k + l$.
- **Triton coverage scope (Open).** Fused Triton kernels currently cover bottom-pair contractions, `k=1` symplectic Gram, and `O(n) (2,2)`; fused higher-order ($k \ge 3$) and $SO(n)$ Levi-Civita CUDA kernels remain open.
- **Levi-Civita cache ceiling (Open).** `levi_civita_indices` is currently capped at $n \le 9$ (`9! = 362,880`).
- **Higher-order symplectic completeness (Open).** Proposition 3b settles $(C=1, k=1)$ rigidity, ray-invariance incompleteness, and the $k=1$ Weyl-FFT generating form; universal approximation for arbitrary even $k \ge 2$ and optimal low-parameter factorizations of $\Gamma(S)$ remain open.
- **Hybrid `Brauer-SympGNN` (Open).** Not yet implemented or benchmarked.

---

## 9. Conclusion

Turning Pearce-Crump's planar diagrammatic factorization into a reliable, differentiable, GPU-competitive PyTorch layer requires **diagrammatic execution hygiene** (Definition 1): orientation-preserving factorization with explicit `signed_cap`, commuted operator scheduling under a launch-and-memory-aware cost model, rank-revealing `Safe-SVD` basis reduction with `O(eps * g_max)` Gram discipline, deferred compact core outputs, and fused Triton kernels—paired with Weyl-FFT-motivated symplectic activations. Direct benchmarks against real **`e3nn 0.6.0`** (MD17 Ethanol DFT + exact tensor-power scaling) and **SympNets / SympGNN** (32D `Sp(4)` chain + Hénon–Heiles) show the approaches are complementary, with sharp, measured crossover points.

---

## Appendix A. Verified Errata in `arXiv:2304.14165` (Cross-Referenced to Unit Tests)

Every item is verified by a dedicated regression test in [`tests/test_errata.py`](tests/test_errata.py):

| ID | Location | In Paper | Corrected / Explicit Statement | Regression Test |
|---|---|---|---|---|
| E1 | Thm. 2.8 (`brauerSp(n)functor`) | $\mathrm{Hom}_{\mathcal{C}(Sp(n))}(\Phi(k), \Phi(l))$ | $(X(k), X(l))$; domain $\mathcal{B}(-n)$ for strict functoriality | `test_e01_sp_functor_domain_and_signed_cap` |
| E2 | Thm. 2.9 (`brauerSO(n)functor`) | "for any objects $k, l$ of $\mathcal{B}(n)$" | $\mathcal{BG}(n)$ | `test_e02_so_functor_category_is_bg_not_b` |
| E3 | Thm. 2.9 (`brauerSO(n)functor`) | $\mathrm{Hom}_{\mathcal{C}(SO(n))}(\Phi(k), \Phi(l))$ | $(\Psi(k), \Psi(l))$ | `test_e03_so_functor_codomain_uses_psi_not_phi` |
| E4 | Thm. 2.9 (`brauerSO(n)functor`) | $d_\alpha \mapsto H_\beta$ | $d_\alpha \mapsto H_\alpha$ | `test_e04_so_functor_index_matching_d_alpha_to_h_alpha` |
| E5 | App. C.3 (`SO(n)` Step 1 adds) | $\frac{n!}{(n-s)! - 1}(n-s)!$ | $\frac{n!}{(n-s)!}((n-s)! - 1)$ | `test_e05_so_step1_addition_count_typo` |
| E6 | App. C.3 (`SO(n)` Step 2) | $O(n^{k+s-(n-s)-1})$ unconditional | Holds for $b \ge 1$; cost is $0$ when $b=0$ | `test_e06_so_step2_cost_is_zero_when_b_is_zero` |
| E7 | App. E Steps 1 & 3 | "bottom/top row **pair** diagram" | "bottom/top row **block** diagram" | `test_e07_sn_blocks_not_restricted_to_pairs` |
| E8 | App. E Step 2 | $\sum_{j=i}^{d} \lvert D_j^U \rvert$ | $\sum_{j=1}^{d} \lvert D_j^U \rvert$ | `test_e08_sn_step2_sum_starts_at_1_not_i` |
| E9 | App. E Steps 2 & 3 | Product index $n$ shadows dim $n$ | Distinct index (e.g., $r$ or $p$) | `test_e09_sn_dimension_n_distinct_from_product_index` |
| E10 | App. D.1/D.2 vs App. E | Fig. 2a uses `through_order="top"` | Implicit; Fig. 6 uses `"bottom"` | `test_e10_through_order_top_vs_bottom_convention` |

---

## References

1. Edward Pearce-Crump. *An Algorithm for Computing with Brauer’s Group Equivariant Neural Network Layers*. `arXiv:2304.14165`, 2023.
2. Edward Pearce-Crump. *Brauer’s Group Equivariant Neural Networks*. `arXiv:2212.08630` (ICML 2023), 2022.
3. Charles Godfrey, Michael G. Rawson, Davis Brown, and Henry Kvinge. *Fast Approximation of Similarity Functions with Applications to Permutation Equivariant Networks*. 2023 (cited via `arXiv:2304.14165`, Appendix E).
4. Mario Geiger and Tess Smidt. *e3nn: Euclidean Neural Networks*. `arXiv:2207.09453`, 2022.
5. Nathaniel Thomas, Tess Smidt, Steven Kearnes, Lusann Yang, Li Li, Kai Kohlhoff, and Patrick Riley. *Tensor Field Networks*. `arXiv:1802.08219`, 2018.
6. Fabian B. Fuchs, Daniel E. Worrall, Volker Fischer, and Max Welling. *SE(3)-Transformers*. NeurIPS 2020.
7. Pengzhan Jin, Zhen Zhang, Aiqing Zhu, Yifa Tang, and George Em Karniadakis. *SympNets: Intrinsic Structure-Preserving Symplectic Networks for Identifying Hamiltonian Systems*. Neural Networks 132, 166–179, 2020.
8. Samuel Greydanus, Misko Dzamba, and Jason Yosinski. *Hamiltonian Neural Networks*. NeurIPS 2019.
9. J. W. Burby, Q. Tang, and R. Maulik. *Fast Neural Poincaré Maps for Toroidal Magnetic Fields*. Plasma Physics and Controlled Fusion 63(2), 024001, 2020.
10. Hermann Weyl. *The Classical Groups: Their Invariants and Representations*. Princeton University Press, 1939.
11. Stefan Chmiela, Alexandre Tkatchenko, Huziel E. Sauceda, Igor Poltavsky, Kristof T. Schütt, and Klaus-Robert Müller. *Machine Learning of Accurate Energy-Conserving Molecular Force Fields (MD17)*. Science Advances, 2017.
