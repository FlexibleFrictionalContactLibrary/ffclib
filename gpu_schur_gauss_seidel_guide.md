# GPU Schur-complement Gauss–Seidel / Jacobi for ffclib — design and coding guide

Audience: the coding agent working in the ffclib repository (and Jonas, for the theory document and
interview preparation). Read the whole guide before writing code; the milestones in §13 give the order of work.

Reference implementation (CPU): `src/ffclib/solver/schur_gauss_seidel.{hpp,cpp}`, `src/ffclib/schur.{hpp,cpp}`,
`src/ffclib/solver/nesterov.hpp`, `src/ffclib/cone.hpp`, `src/ffclib/error.{hpp,cpp}`. The GPU solver must reproduce
its semantics (law, local solver, stopping test, Nesterov with restart, confirmation sweep, final balance) unless this
guide says otherwise.

Target hardware: NVIDIA A100 (sm_80, Grete `grete:shared -G A100:1`), H100 (sm_90) second. FP64 throughout
(baseline). CUDA ≥ 12.4 (first version that accepts GCC 13 as host compiler; Grete builds with `gcc/13.2`),
cuDSS ≥ 0.6 (separate `SOLVE_FWD_PERM` / `SOLVE_FWD` / `SOLVE_DIAG` / `SOLVE_BWD` / `SOLVE_BWD_PERM` phases).

---

## Decisions (2026-12-07)

1. **The relaxed variant is wanted** (hybrid GS–Jacobi, §6.2) in addition to exact colored GS and Jacobi.
2. **Setup counts in the GPU time**, as on the CPU, and CUDA context creation does not. cuDSS's symbolic analysis is
   reported separately and can be reused (§4.1): K does not depend on the contacts, so its pattern is fixed for a scene.
3. **Benchmark scenes** (sizes drive §4.3, §6 and §12.5):

   | scene | nv | nc | nb | n = nv + nb | structure |
   |---|---|---|---|---|---|
   | `domino_000518.hdf5` | 162 816 | 215 256 | 0 | 162 816 | K = M, many rigid bodies |
   | `slinky_000950.hdf5` | 4 956 | 2 683 | 4 950 | 9 906 | one rod (one connected component of K) |
   | `net_wires_002452.hdf5` | 670 458 | 81 873 | 669 016 | 1 339 474 | wires, mixed rod formulation |

4. **Only the SOC projection** (`LocalSolver::ProjectSoc`) is implemented on the GPU, for both laws (Coulomb with De
   Saxcé's shift, convexified). Alart–Curnier and the exact quartic solver are out of scope.

---

## 0. Ground rules for the agent

1. **Do not change the behaviour of existing CPU code**, with one exception: add an optional contact order to the CPU
   Schur Gauss–Seidel solver (§11.1). It is needed for the equivalence test.
2. **Flat layout:** new GPU files go into `src/ffclib/solver/gpu/`, with headers and sources side by side (`.hpp`, `.cuh`,
   `.cu`, `.cpp`) in that one directory, without `include/`/`src/` subtrees.
3. **Public headers do not include CUDA headers.** A CPU-only user must be able to include
   `schur_gauss_seidel_gpu.hpp`. Use a pimpl/opaque `GpuContext`.
4. **When reporting changes**, list every file by path and say what changed. Do not re-deliver the whole tree.
5. CUDA style: name the block size `threadsPerBlock` (not `kThreadsPerBlock`). Check every CUDA, cuDSS and cuSPARSE call
   with a macro that throws `std::runtime_error` with file and line.
6. Every milestone ends with tests that pass under `compute-sanitizer --tool memcheck` (and `racecheck` for kernels
   with shared memory).
7. The default is FP64. Mixed precision is a later, separately tested option (§12.4).
8. Some cuDSS enum names differ between versions (marked *check header*). Use symbolic names only, never numeric
   values: the numeric values of `cudssPhase_t` changed between versions.

---

## 1. What the CPU solver does (notation)

Problem (README): $M v = f + H r + G\lambda$, $G^T v + b + C\lambda = 0$, $u = H^T v + w$, and per contact $c$:
$K^*_{\mu_c} \ni \hat u_c \perp r_c \in K_{\mu_c}$. Coulomb's law uses $\hat u_c = u_c + (\mu_c\|u_{T,c}\|,0,0)$; the
convexified law uses $\hat u_c = u_c$.

KKT matrix $K = \begin{bmatrix} M & G \\ G^T & -C\end{bmatrix}$, $n = n_v + n_b$, factorized once:
$P K P^T = L D L^T$ (1×1 pivots, $D$ diagonal with $n_v$ positive and $n_b$ negative entries when $C \succ 0$).

| symbol | definition | size | meaning |
|---|---|---|---|
| $\hat H$ | $[H; 0]$ | $n \times 3n_c$ | contact directions padded by $n_b$ zero rows |
| $Y$ | $L^{-1} P \hat H$ | $n \times 3n_c$, sparse | forward-substituted contact directions |
| $Y_c$ | 3 columns of contact $c$ | nonzero rows $\mathcal R_c$ | rows on the elimination-tree paths of $H_c$'s rows |
| $W$ | $\hat H^T K^{-1}\hat H = Y^T D^{-1} Y$ | $3n_c\times 3n_c$, never formed | effective Delassus matrix |
| $W_{cc}$ | $Y_c^T D^{-1} Y_c$ | $3\times 3$ | diagonal block |
| $\rho_c$ | $1/\lambda_{\max}(W_{cc})$ | scalar | step/weight per contact (0: skip) |
| $q$ | $w + H^T v_0$, $K[v_0;-\lambda_0]=[f;-b]$ | $3n_c$ | velocity at $r=0$ |
| $t$ | $D^{-1} Y r$ | $n$ | the only global state besides $r$ |

Contact visit (CPU, sequential over $c$):

```
u_c   = q_c + Y_c^T t                                         gather over R_c
r_c  <- proj_K(r_c - ω ρ_c û_c)                                local step (SOC projection; the only one on the GPU)
t    += D^{-1} Y_c (r_c^new - r_c^old)                         scatter over R_c
```

Stopping test (per contact, at the state *before* its update): $d = (r_c - \mathrm{proj}_K(r_c - \omega\rho_c\hat u_c))/(\omega\rho_c)$,
$|d_N| \le \mathrm{atol} + \mathrm{rtol}|u_N|$ and $\|d_T\| \le \mathrm{atol} + \mathrm{rtol}\|u_T\|$.
A passing sweep counts only if its input was *fresh* (not extrapolated, and $t$ recomputed from $r$); otherwise the
solver recomputes $t$, resets the momentum and runs one more sweep. Nesterov (`nesterov.hpp`) extrapolates $r$ and $t$
between sweeps. It restarts on error growth by more than 5 % or on the gradient-mapping test
$(y_k - x_{k+1})^T(x_{k+1}-x_k) > 0$.

---

## 2. Theory (material for the LaTeX document)

Write these as sections of the theory document. Proofs are sketched; complete them there.

### 2.1 The reduced problem

**Proposition 1 (W is positive semidefinite).** $W = \hat H^T K^{-1}\hat H = H^T (K^{-1})_{vv} H$ with
$(K^{-1})_{vv} = M^{-1} - M^{-1}G S^{-1}G^TM^{-1}$, $S = G^TM^{-1}G + C$. For $C\succ0$,
$(K^{-1})_{vv} = (M + G C^{-1}G^T)^{-1} \succ 0$. For $C = 0$ it is $M^{-1/2}(I - \Pi)M^{-1/2}$ with $\Pi$ the orthogonal
projector onto $\mathrm{range}(M^{-1/2}G)$, so it is PSD. Hence $W \succeq 0$, although $D^{-1}$ in $W = Y^TD^{-1}Y$ is
indefinite.
*Numerical remark:* $W_{cc}$ is a difference of positive (velocity rows) and negative (constraint rows) contributions.
Rounding in $t$ therefore cancels less favourably than in an SPD setting, and $t$ must be refreshed periodically (§8.4).

**Convexified law.** $r$ solves $\mathrm{VI}(Wr+q, \mathcal K)$, $\mathcal K = \prod_c K_{\mu_c}$, i.e. it minimizes
$f(r) = \tfrac12 r^TWr + q^Tr$ over $\mathcal K$. **Coulomb's law** is the fixed point of the same projected
iteration with the De Saxcé-shifted velocity. It is not a convex program, so no global convergence statements hold.

### 2.2 One framework: partitioned projected iterations

Let $\{\chi_1,\dots,\chi_m\}$ partition the contacts ("colors"), $P = \mathrm{diag}(\rho_c I_3)$, and
$L_\chi = \lambda_{\max}(P_\chi^{1/2}W_{\chi\chi}P_\chi^{1/2})$. A sweep updates the groups in order $\chi_1,\dots,\chi_m$;
within a group all contacts update **simultaneously** from the same $r$:

$$ r_\chi^{+} = \Pi_{\mathcal K_\chi}\big(r_\chi - \omega_\chi P_\chi\,\hat u_\chi(r)\big). $$

Special cases:

| partition | method | parallelism inside a group |
|---|---|---|
| $m = n_c$ singletons | sequential GS/SOR (CPU) | none |
| exact coloring ($W_{cd}=0$ within a color) | colored GS | color size |
| relaxed coloring ($W_{\chi\chi}$ not block diagonal) | hybrid GS–Jacobi | color size |
| $m = 1$ | projected (preconditioned) gradient = Jacobi | $n_c$ |

**Proposition 2 (block descent, convexified law).** If $\omega_\chi L_\chi < 2$ for every group, then every group update
does not increase $f$:
$$ f(r^+) \le f(r) - \Delta^T\big(\tfrac{1}{\omega_\chi}P_\chi^{-1} - \tfrac12 W_{\chi\chi}\big)\Delta,\qquad \Delta = r^+_\chi - r_\chi .$$
*Proof sketch.* The projection's optimality condition with $z = r_\chi$ gives
$\langle \hat u_\chi, \Delta\rangle \le -\tfrac1{\omega_\chi}\|\Delta\|^2_{P_\chi^{-1}}$. Expand $f$ exactly (it is
quadratic): $f(r^+) = f(r) + \hat u_\chi^T\Delta + \tfrac12\Delta^TW_{\chi\chi}\Delta$. The matrix in the bound is positive
definite iff $\omega_\chi L_\chi < 2$. Sufficient decrease and boundedness of $f$ from below on $\mathcal K$ (the problem
is solvable) give $\Delta\to0$, and limit points are fixed points, i.e. solutions. Cyclic block coordinate gradient
descent has rate $O(1/k)$ in $f$ (Beck & Tetruashvili 2013).

**Why the scalar weight $\rho_c$ and not $W_{cc}^{-1}$.** The projection is taken in the metric $P^{-1}$. Because $P$
is a scalar multiple of $I_3$ per contact, the $P^{-1}$-metric projection onto $\prod_c K_{\mu_c}$ is the Euclidean
projection per contact, which has a closed form. A full $3\times3$ preconditioner $W_{cc}^{-1}$ would turn the step into
the local problem that `LocalSolver::Exact` solves (quartic). This is the theoretical reason the fast path keeps $\rho_c$.

**Corollary 3 (exact coloring).** If $\chi$ is an exact color, $W_{\chi\chi} = \mathrm{blockdiag}(W_{cc})$ and
$L_\chi = \max_c \rho_c\lambda_{\max}(W_{cc}) = 1$, so $\omega < 2$ suffices, as for SOR.

**Lemma 4 (colored GS = sequential GS).** If contacts $c\ne d$ in one color have $W_{cd}=0$, updating $d$ does not
change $u_c$. Therefore the colored sweep produces the same iterates as the sequential sweep in the order
"color 1, color 2, …", in exact arithmetic. This is the basis of the equivalence test (§11.1).

**Lemma 5 (row-disjointness).** $W_{cd} = \sum_{j\in\mathcal R_c\cap\mathcal R_d} D_{jj}^{-1}\, y_{cj}y_{dj}^T$. Hence
$\mathcal R_c\cap\mathcal R_d = \emptyset \Rightarrow W_{cd} = 0$. The row-intersection graph is a safe (super)graph
for coloring, and it can be built without forming $W$.

**Lemma 6 (limits of exact coloring).** Let $m_j = |\{c : j\in\mathcal R_c\}|$ be the row multiplicity. All contacts
touching row $j$ form a clique, so every exact coloring has at least $\max_j m_j$ colors. If $K$ has an irreducible
diagonal block (one connected flexible body, e.g. a rod with compliant constraints), $K^{-1}$ restricted to it is
generically dense. Then $W_{cd}\ne0$ for all contacts acting on that body, and an exact coloring degenerates to one color
per contact on that body.
*Consequences:* many rigid bodies (domino: $K = M$ block diagonal, $|\mathcal R_c|\approx 12$) color well. A slinky (one
rod) does not. For such problems the parallel options are the relaxed coloring (Prop. 2 with $L_\chi>1$) and Jacobi.
This is an *algorithmic* limit, not an implementation one. State it explicitly in the paper.

### 2.3 Jacobi + Nesterov = preconditioned FISTA / APGD

With $m=1$ and step $1/L$, $L = \lambda_{\max}(P^{1/2}WP^{1/2})$:
$x_{k+1} = \Pi_{\mathcal K}(y_k - \tfrac1L P\,\hat u(y_k))$, $y_{k+1} = x_{k+1} + \beta_{k+1}(x_{k+1}-x_k)$. For the
convexified law this is FISTA in the $P^{-1}$ metric, with rate $f(x_k)-f^* = O(L\|x_0-x^*\|^2_{P^{-1}}/k^2)$ (Beck &
Teboulle 2009). The method is APGD as used in Chrono (Mazhar, Heyn, Negrut, Tasora 2015). Use adaptive restart
(O'Donoghue & Candès 2015).
*Gershgorin intuition:* $L \le \max_c\sum_d\|\rho_c^{1/2}W_{cd}\rho_d^{1/2}\|$, roughly the number of contacts coupled to
$c$. Jacobi's step shrinks with the contact coordination number, GS's does not. This is the central
algorithm–architecture trade-off: GS needs fewer sweeps but is less parallel; Jacobi is perfectly parallel but needs
more iterations. Expect the crossover to depend on the scene.
$L$ is computed once per problem by power iteration on $P^{1/2}WP^{1/2}$ (§7.6). Use no backtracking line search:
every backtracking step costs extra global reductions and host decisions (§9).

### 2.4 Nesterov on GS sweeps

The CPU solver treats a sweep $T$ as a fixed-point operator and extrapolates its outputs. For cyclic block methods
there is no classical acceleration guarantee. Accelerated coordinate descent exists in other forms: Nesterov 2012,
Fercoq & Richtárik's APPROX 2015, Beck & Tetruashvili. State this honestly. The restart rules make the scheme robust in
practice. Note in the document that Anderson acceleration of $T$ is a natural alternative, as an outlook.

### 2.5 The stopping test is step-dependent

For a fixed point the natural map $\|x-\Pi(x-\gamma g)\|$ is nondecreasing in $\gamma$, and
$\|x-\Pi(x-\gamma g)\|/\gamma$ is nonincreasing in $\gamma$. The GPU solvers therefore evaluate the stopping test with
the CPU's step $\omega\rho_c$, **independently of the update step** (Jacobi uses $\rho_c/L$). This makes "converged"
mean the same thing for all variants and for the CPU solver.

### 2.6 Cost model (roofline)

Per contact visit: read $Y_c$ (4 B index + 24 B values per row), gather $t$ (8 B per row, L2-resident for
$n\lesssim 10^6$), scatter $t$ (8 B read + 8 B write per row), plus $\approx$100 B of per-contact data. About 0.5 flop
per byte: deeply **memory/latency bound**. A sweep costs $\max(\text{bytes}/\text{BW},\ m\cdot\tau_{\text{sync}})$, with
$m$ the number of grid-wide synchronizations (colors) and $\tau_{\text{sync}}\approx 2$–$5\,\mu$s (kernel boundary or
grid sync).
*Example (domino_000518, order of magnitude):* $n_c = 215\,256$ and $|\mathcal R_c|\le12$ (two bodies × 6 rows), so
$\text{nnz}(Y)\lesssim2.6\cdot10^6$. That is ≈ 115 MB per sweep, ≈ 75 µs at A100 HBM bandwidth, against ≈ 50 colors
× 3 µs ≈ 150 µs of synchronization. The sweep is therefore both bandwidth- and synchronization-bound, so reducing the
cost per color boundary (CUDA Graphs, persistent kernel, tail merging) matters as much as bandwidth. The CPU sweep is
≈ 2.6·10⁶ rows × a few ns ≈ 5–10 ms. Small scenes (slinky: 2 683 contacts) are latency-bound on the GPU. Verify with
Nsight Systems; these numbers are estimates.

---

## 3. Architecture overview

```
SETUP (once per problem; REFACTORIZATION per time step later)
  host: Problem (CSC) ──H2D──► device: K (upper-CSR view of lower CSC), H, f, w, b, mu
  cuDSS: ANALYSIS (nested dissection, no matching, no pivoting; cached per K pattern) → (RE)FACTORIZATION
         check INFO, NPIVOTS == 0, INERTIA == (nv, nb)
  cuDSS SOLVE: [v0; -λ0] = K^-1 [f; -b]        →  q = w + H^T v0 (cuSPARSE, H^T = CSR view of H's CSC)
  cuDSS SOLVE_DIAG(ones)                          →  dInv (internal ordering)
  host: components of K, packing colors of contacts (disjoint components share an RHS column, Lemma 7)
  for chunks of packing colors:  B = dense Σ_c [H_c; 0]  →  cuDSS SOLVE_FWD_PERM|SOLVE_FWD  →  packed Y (dense)
                                 →  extract per contact on its component rows, drop, compact  →  contact-major Y
  (one huge component: sparse forward substitution with the CPU factor on the device, §4.6)
  W_cc, ρ_c (warp per contact, closed-form 3×3 eigenvalue)
  coloring (host, from row sets) → renumber contacts by color → permute all contact arrays
  transposed Y (row-major by j) for Jacobi / refresh
  power iteration → L (Jacobi) or L_χ (relaxed colors)

ITERATION (no host involvement per sweep)
  colored GS : [color kernel]×m_big + [tail kernel] → [control kernel] → [extrapolate r,t kernel]
  Jacobi     : [rows kernel: t = D^-1 Y y] → [contacts kernel: gather, project, error, dot] → [control kernel]
  every check_interval sweeps: async copy of the device control state to pinned host memory (pipelined)

FINISH
  un-permute r; cuDSS SOLVE (+ IR) for (v, λ); D2H; ffclib::errors() on the host (outside the timer)
```

**The iteration does not touch cuDSS at all.** cuDSS is used only in setup and finish. The triangular solves (poorly
parallel on GPUs) become SpMV-like gathers and scatters with $Y$, which parallelize well. In other words, we trade
memory ($\text{nnz}(Y)$) for parallelism. This is the key design decision; state it in the paper and in interviews.

---

## 4. cuDSS: factorization, Y, D⁻¹

### 4.1 Matrix and configuration

- ffclib's `kktMatrix()` builds the **lower** triangle as CSC. Its arrays (`outerIndexPtr`, `innerIndexPtr`,
  `valuePtr`) read as CSR are the **upper** triangle. Pass them unchanged to
  `cudssMatrixCreateCsr(..., CUDSS_MTYPE_SYMMETRIC, CUDSS_MVIEW_UPPER, CUDSS_BASE_ZERO)` with `CUDA_R_32I`,
  `CUDA_R_64F`. This is a zero-copy conversion (factor the `kktMatrix` helper out of `schur.cpp` into `schur.hpp` so
  the GPU code can call it).
- The same trick gives $H^T$ as CSR: H's CSC arrays are $H^T$ in CSR. Use it for $q = w + H^Tv_0$ with
  `cusparseSpMV`.
- Configuration:
  - `CUDSS_CONFIG_PIVOT_TYPE = CUDSS_PIVOT_NONE`. $K$ is quasi-definite for $C\succ0$, so every symmetric ordering
    has an LDLᵀ with 1×1 pivots (Vanderbei 1995). Without local pivoting, cuDSS's internal ordering is exactly its
    reordering permutation.
  - Matching **off** (`CUDSS_CONFIG_MATCHING_ALG` → the "none" value; older versions `CUDSS_CONFIG_MATCHING_TYPE`;
    *check header*). For non-SPD types, AUTO resolves to a max-diagonal-product matching when values are present at
    analysis. That is harmless but adds a scaling and permutation we do not want.
  - Reordering: cuDSS's default nested dissection. A user permutation (`CUDSS_DATA_USER_PERM`, e.g. ffclib's ND for a
    CPU/GPU A/B comparison) is allowed with 1×1 pivots. It loses cuDSS's partition tree and can be slower unless
    `CUDSS_DATA_USER_ND_PARTITION_TREE` is also given. Bunch–Kaufman does not allow a user permutation.
  - `CUDSS_CONFIG_IR_N_STEPS = settings.refinement_steps` only for the *final* solve (§4.5), not for the setup solves.
  - Set a stream (`cudssSetStream`) and a stream-ordered device memory handler (`cudssSetDeviceMemHandler` on
    `cudaMallocAsync`/memory pool) to avoid synchronous allocations.
- **Analysis once per scene, refactorization per problem.** K = [M, G; Gᵀ, −C] does not contain the contacts (they
  enter only through H). Its pattern is therefore fixed over a whole simulation (domino: K = M; rods: the patterns of
  M, G and C are fixed, only values change with the configuration). `GpuContext` caches the cuDSS analysis keyed by a
  hash of K's pattern (`n`, `rowStart`, `colIdx`). On a hit it calls `CUDSS_PHASE_REFACTORIZATION` instead of
  ANALYSIS + FACTORIZATION; the analysis includes the host-side nested-dissection reordering, which is expensive for
  net_wires (n ≈ 1.34·10⁶). The component analysis and packing colors of §4.3 depend only on the pattern of K and H.
  Cache the component labels with the analysis; the contact packing is cheap to recompute. `res.status` states whether
  the analysis was reused, and `res.seconds` includes the analysis only when it ran. Benchmark both ways: cold (one file,
  analysis included) and warm (several steps of a scene, analysis amortized). For fairness, the same option should
  exist on the CPU: Eigen's `analyzePattern` / `factorize` split in `LdltFactor`. Mention it to Jonas as a follow-up,
  but do not change the CPU timing now.
- After FACTORIZATION:
  - `CUDSS_DATA_INFO` must be 0.
  - `CUDSS_DATA_NPIVOTS` (count of perturbed pivots) must be 0. Otherwise throw `std::invalid_argument`, with the same
    message as the CPU (a row without compliance eliminated too early).
  - `CUDSS_DATA_INERTIA` must be $(n_v, n_b)$: Sylvester's law of inertia for quasi-definite $K$. This is a cheap,
    strong correctness check; keep it in release builds.

### 4.2 D⁻¹ in the internal ordering

`dInv = SOLVE_DIAG(1)` (a vector of ones). With 1×1 pivots, $D^{-1}\mathbf 1$ is the diagonal of $D^{-1}$ in cuDSS's
internal ordering. Cross-check in a test: `CUDSS_DATA_DIAG` (original order) permuted by `CUDSS_DATA_PERM_REORDER_ROW`
must equal `1/dInv`.

### 4.3 Y by forward-only solves on packed right-hand sides (setup path `Gpu`)

cuDSS exposes neither L nor the elimination tree. It does expose the forward half of a solve, but only with
**dense** right-hand sides. One dense RHS column per contact component ($n\times3n_c$) does not scale: it means
≈ 840 GB of RHS traffic for domino and ≈ 2.6 TB for net_wires. The fix is to **pack** many contacts into one RHS
column.

**Lemma 7 (packing).** Let $\mathcal C_1,\dots$ be the connected components of the graph of $K$. After any symmetric
permutation, $L$ (and $L^{-1}$) has no entries coupling different components, and the elimination tree is a forest with
one tree per component. Hence $\mathcal R_c$ lies inside the rows of the components that $H_c$ touches. Contacts whose
component sets are disjoint can be **summed into one RHS column**: the forward solve of the sum is the sum of the
forward solves, and each contact's part is recovered **exactly** by restricting to the rows of its components. The other
contacts contribute exact zeros there. Explicit zeros stored by supernode amalgamation give $0\cdot y = 0$, as long as
the values are finite.

This turns the packing into a coloring problem on **components**, which is cheap and independent of the ordering:

1. **Host, once per scene (K's pattern is fixed):** connected components of $K$'s graph (union–find over its pattern,
   $O(\text{nnz})$), giving `comp[i]` for every original row. For each contact, collect the set of components of its
   H rows (1 or 2 in practice: two bodies, or body and ground). Greedily color the contacts so that two contacts
   sharing a component never share a color. The number of **packing colors** is $p \ge$ max contacts per component.
2. Map rows to the internal ordering with `CUDSS_DATA_PERM_REORDER_ROW` (with pivoting and matching off it is the
   complete internal permutation; gate test (b) below confirms it). Build a component → internal-rows CSR on the
   device.
3. **Per chunk of packing colors** ($k$ colors → $3k$ RHS columns): zero a dense column-major $B\in\mathbb R^{n\times3k}$,
   and scatter $\hat H_c e_i$ of every contact $c$ of color $\chi$ into column $3\chi' + i$ (a kernel over H's CSC
   columns; no conflicts by construction). Then `cudssExecute(SOLVE_FWD_PERM | SOLVE_FWD, ..., X = Ychunk, B)`
   (`nrhs = 3k`, `ld = n`).
4. **Extract, drop and compact per contact**, one warp (or block) per contact scanning the internal rows of its
   components in its color's 3 columns. Row $j$ belongs to $\mathcal R_c$ iff
   $\max_i|y_{j,i}| > \delta\cdot\max_{j',i}|y_{j',i}|$ (maximum over the contact's component rows), with
   $\delta$ = `y_drop_tolerance` (default $10^{-14}$). The CPU sees exact zeros from structure and cancellation; on the
   GPU the summation order differs, so they can come out as $10^{-18}$, and without a drop tolerance nnz(Y) explodes
   for rods. Use two passes (count, exclusive scan, fill). Within a component, rows ascend in internal order, so the
   result is contact-major with ascending rows, i.e. the CPU layout.
5. Chunk size: largest $k$ with $3k\cdot n\cdot8\ \text{B}\le$ `y_chunk_bytes` (default: 25 % of free device memory,
   at most 2 GB).

Cost: $\approx 3p\cdot(\text{nnz}(L)\text{ flops} + n\cdot 8\ \text{B})$ instead of $3n_c\cdot(\dots)$. Expected per
scene (verify; the logs must print $p$ and the times):

| scene | components | expected $p$ | dense RHS volume | verdict |
|---|---|---|---|---|
| domino | ≈ 27 000 bodies (6 rows each) | max contacts per body, ~30–60 | 3p · 162 816 · 8 B ≈ 0.1–0.25 GB | cheap |
| slinky | 1 | $n_c$ = 2 683 | 8 049 · 9 906 · 8 B ≈ 0.64 GB | fine (small n) |
| net_wires | ? (one per wire if the wires are not joined) | max contacts per component | 3p · 1.34·10⁶ · 8 B | fine if $p\lesssim$ few hundred; **infeasible if the net is one component** ($p = n_c$: ≈ 2.6 TB) |

If $3p\cdot n\cdot 8\,\text{B}$ exceeds `y_dense_limit_bytes` (default 50 GB of total traffic), **do not** use this
path. The driver switches to the sparse forward substitution (§4.6) or the `Host` path (§4.4) and says so in
`res.status`. Domino does not need cuDSS at all in principle ($K = M$ block diagonal, $Y_c$ = the 6×6-block forward
substitution of two bodies). Keep the generic path anyway, but make sure its cost is visibly negligible there.

**Gate test (do this first, before anything else depends on it).** The undocumented assumption is that the
intermediate vector after `SOLVE_FWD` is a plain length-$n$ vector, in one consistent internal ordering, with
`SOLVE_DIAG` and `SOLVE_BWD` operating on it. Check:

- (a) FWD → DIAG → BWD as three calls equals one SOLVE ($10^{-13}$ relative);
- (b) $W_{cc}$ from the GPU Y equals the CPU `SchurComplement::delassusBlock(c)` (relative $10^{-12}$, all contacts);
- (c) $u = q + Y^TD^{-1}Yr$ for random $r$ equals the CPU `ContactBlocks` result.

If (a)–(c) fail on some cuDSS version, switch to §4.4 or §4.6 and report it.

### 4.4 Setup path `Host` (validation and fallback)

Compute $Y$, $D^{-1}$, $W_{cc}$, $\rho$ and $q$ with the existing CPU code (`SchurComplement`, `ContactBlocks`; expose
the needed accessors) and copy them to the device. The iteration is unchanged: it needs only Y, dInv, q, rho and mu,
not the factor. This isolates "iteration speed-up" from "setup speed-up" in benchmarks and gives a second,
independent Y for tests. The final balance can also come from the CPU factor.

### 4.5 Final balance

Un-permute $r$. Then rhs $= [f + Hr; -b]$ (cuSPARSE SpMV with H), cuDSS SOLVE with `IR_N_STEPS = refinement_steps`,
$v$ = head, $\lambda$ = −tail. Copy to the host. `res.errors = errors(pb, s, rho)` runs on the host after the timer
stops, as on the CPU.

### 4.6 Sparse forward substitution on the device (needed if a large scene is one component)

Use this if packing fails (§4.3: one huge component, possibly net_wires) or cuDSS's phase split turns out unusable.
Upload the CPU `LdltFactor` (L in CSC, permutation, elimination tree, D⁻¹) and run the path-restricted forward
substitution of `LdltFactor::forward` on the device, one warp per contact. The path rows are processed in ascending
order, and the warp parallelizes over the column entries of L at each path row. The contacts are independent, so this
is parallel over $n_c$ with work $\sum_c$ (entries of L on its path), exactly the CPU's work. In this mode the
factorization is the CPU's (Eigen); cuDSS is then only used for $q$ and the final balance, or not at all. Report the CPU
factorization time inside the setup time. Whether this is needed is decided by question (1) in §15.

### 4.7 Y-free Jacobi (fallback operator and baseline)

Jacobi needs only products $Wz = \hat H^T K^{-1}\hat H z$: one `cusparseSpMV` with H, one full cuDSS solve (FWD, DIAG,
BWD) and one `cusparseSpMV` with $H^T$ per iteration, and no Y at all. This costs ≈ 2 nnz(L) of triangular-solve
traffic per iteration (latency-bound level scheduling inside cuDSS) instead of ≈ 2 nnz(Y) of streaming gathers.
Implement it in M2 as `jacobi_operator = CudssSolve`, next to `ExplicitY`. It is the operator of last resort if Y is too
large for device memory, and a baseline that shows how much the explicit Y buys.

### 4.8 Later: Bunch–Kaufman 2×2 pivots (not now)

With BK, D has 2×2 blocks whose positions cuDSS does not expose (`CUDSS_DATA_DIAG` returns only the diagonal of D).
The general remedy needs no pivot structure: compute $Z = D^{-1}Y$ with `SOLVE_DIAG` applied to the dense Y chunk and
store both. Gather with $u_c = q_c + Y_c^Tt$ on $\mathcal R_c$, and scatter with $t \mathrel{+}= Z_c\,\Delta r_c$ on
$\mathrm{rows}(Z_c)\supseteq\mathcal R_c$ (partner rows included). Coloring conflicts then use
$\mathcal R_c\cup\mathrm{rows}(Z_c)$. The 1×1 path is the special case $Z = \mathrm{diag}(\mathtt{dInv})Y$. Keep the data
structures general enough (a scatter-value array that may alias the gather-value array). Also: BK is not allowed with a
user permutation, and pivoting adds a local permutation inside `SOLVE_FWD` (still consistent, since everything stays in
the internal space).

---

## 5. Data structures and memory layout

```cpp
// src/ffclib/solver/gpu/contact_blocks_gpu.cuh  (device-side views are trivially copyable PODs passed by value)
struct ContactBlocksView {
    int nc, n;
    const int* offset;      // nc + 1, contact-major, contacts in COLOR order (renumbered)
    const int* row;         // nnzY, internal cuDSS row index of each stored row
    const double* y;        // 3 * nnzY, row-major triplets (y0, y1, y2) of each stored row
    const double* dInv;     // n
    const double* q;        // 3 nc
    const double* mu;       // nc
    const double* rho;      // nc (0: skip contact)
    const double* stepTest; // nc, relaxation * rho (stopping-test step, §2.5)
    const double* stepUpd;  // nc, update step: relaxation*rho (GS), omega_chi*rho (relaxed), rho/L (Jacobi)
};
struct RowMajorYView {       // transposed structure for the row kernel (Jacobi, refresh, power iteration)
    const int* rowPtr;      // n + 1
    const int* contact;     // nnzY, contact of each entry
    const double* y;        // 3 * nnzY, values duplicated in row order (coalesced reads)
};
```

Decisions and reasons:

- **Renumber contacts by color** (and within a color by $|\mathcal R_c|$, descending). Each color is then a contiguous
  range, so $r$, $q$, $\mu$, $\rho$ reads are coalesced and a kernel needs only `[begin, end)`. Contacts of similar
  length share a warp, which balances load. Keep `perm`/`invPerm` and permute once at setup and once at the end.
- **AoS triplets for y.** A thread group reading consecutive stored rows reads one contiguous range, so the access is
  fully coalesced. SoA would buy nothing here and costs three pointers.
- **dInv separately**, not folded into Y. Optional micro-optimization: store $\hat Y = |D|^{-1/2}Y$ and put the sign of
  $D_{jj}$ into the sign bit of `row` (negate the index). This saves one 8-B gather per row. Only do it after profiling.
- Indices are `int32` (ffclib uses 32-bit everywhere). Assert $\text{nnz}(Y) < 2^{31}$.
- Memory is roughly 28 B × nnz(Y) for the contact-major copy, plus 32 B × nnz(Y) for the transposed copy (only
  allocated if Jacobi, refresh or power iteration need it, i.e. always in practice).
- All device memory goes through RAII `DeviceBuffer<T>` with `cudaMallocAsync`/`cudaFreeAsync` on the solver stream.

---

## 6. Coloring

### 6.1 Exact coloring (host, once per problem)

Copy `offset` and `row` to the host and color greedily without materializing edges ("row-greedy"):

```
colorsAtRow[j]: small list of colors already used at row j
for c in order (contacts sorted by |R_c| descending, ties by index):
    stamp the colors in colorsAtRow[j] for all j in R_c   (mark[color] = c)
    color[c] = smallest color with mark != c
    append color[c] to colorsAtRow[j] for all j in R_c
```

Cost is $O(\sum_j m_j\cdot\#\text{colors at }j)$. **Before coloring**, compute the row multiplicities $m_j$ (a histogram
of `row`) and report $\max_j m_j$ (Lemma 6 lower bound). If $\max_j m_j >$ `max_colors` (default 512), an exact
coloring is pointless. In that case report the bound in `res.status` and either fail fast (exact mode) or switch to the
relaxed coloring if the setting allows it.

Statistics for `res.status`: number of colors, largest/median/smallest color, fraction of contacts in colors with fewer
than 256 contacts, $\max_j m_j$, nnz(Y), rows per contact.

GPU coloring (Jones–Plassmann–Luby with random priorities on the row-intersection relation) is a later optimization,
only if host coloring time matters. cuSPARSE's `csrcolor` is deprecated; do not use it.

### 6.2 Relaxed coloring (for problems where Lemma 6 bites)

Classify rows with $m_j >$ `interface_multiplicity` ($\tau$) as **interface rows**. Build the coloring only from
conflicts on non-interface rows. Within a color, contacts then still share interface rows: their gathers see stale
(Jacobi) values there, and their scatters must use `atomicAdd`.

For each color compute $L_\chi$ by power iteration restricted to the color (§7.6) and set the color's update step to
$\omega_\chi\rho_c$ with $\omega_\chi = \min(\omega,\ \theta/L_\chi)$, $\theta$ = `relaxed_safety` (default 1.9).
Proposition 2 then guarantees monotone descent for the convexified law. Exact colors ($L_\chi = 1$) keep $\omega$.

Tuning: $\tau$ trades fewer colors (fewer synchronizations, more parallel work) against smaller steps (more sweeps).
Provide `--interface-multiplicity` and, optionally, a target color count that bisects over $\tau$. Benchmark a small
grid of $\tau$ per scene and report it.

Note: in the limit $\tau\to0$ there is one color and the method becomes Jacobi with step $\theta/L$. The three GPU
variants are therefore one code path with three partitions. Implement them that way.

---

## 7. Kernels

All device math lives in `src/ffclib/solver/gpu/contact_math.hpp`, marked `FFCLIB_HD` (`__host__ __device__` under
nvcc, empty otherwise), on a plain `struct Vec3 { double x, y, z; }`. It ports `projectOntoFrictionCone`,
the De Saxcé shift, the natural-map test, and `largestEigenvalue` for symmetric 3×3 matrices
(closed-form trigonometric method; compare it with Eigen's `computeDirect` on the host). Keep the **branch structure
identical to `cone.hpp`** so that CPU and GPU agree to rounding. Unit-test these functions on the host against
`cone.hpp`.

### 7.1 Contact visit (shared by all variants)

A cooperative group of `G` lanes (`cg::thread_block_tile<G>`, G ∈ {4, 8, 16, 32}) handles one contact:

```cpp
template <int G, int R>  // G lanes per contact, R stored rows cached per lane in registers
__device__ void visitContact(cg::thread_block_tile<G> g, const ContactBlocksView& cb, int c, double* t,
                             const NesterovView& nv /* x_k, x_{k-1}, beta: §8 */, const Control& ctl, LocalAccum& acc,
                             bool atomicScatter) {
    const int begin = cb.offset[c], end = cb.offset[c + 1];
    int idx[R]; Vec3 yv[R]; Vec3 s{0, 0, 0};
    #pragma unroll
    for (int k = 0; k < R; ++k) {                         // 1. load Y_c into registers and gather
        const int p = begin + g.thread_rank() + k * G;
        idx[k] = p < end ? cb.row[p] : -1;
        if (idx[k] >= 0) { yv[k] = loadY(cb.y, p); s += t[idx[k]] * yv[k]; }
    }
    // rows beyond G*R: loop over the remainder (gather now, re-read later for the scatter)
    s = allReduceSum(g, s);                               // xor butterfly: every lane holds u_c - q_c
    // 2. every lane computes the same local step (no broadcast needed)
    const Vec3 u = load3(cb.q, c) + s;
    const Vec3 r0 = currentR(c, ...);                     // extrapolated input y_k (§8.2)
    const Update upd = socStep(ctl.law, cb.mu[c], cb.stepUpd[c], cb.stepTest[c], r0, u);  // SOC projection only
    // upd.r (new), upd.d (natural map at the test step), errors for normal/tangential parts
    const Vec3 dr = upd.r - r0;
    // 3. scatter t += D^-1 Y_c dr on the cached rows (+ remainder)
    #pragma unroll
    for (int k = 0; k < R; ++k)
        if (idx[k] >= 0) {
            const double inc = cb.dInv[idx[k]] * dot(yv[k], dr);
            if (atomicScatter) atomicAdd(&t[idx[k]], inc); else t[idx[k]] += inc;
        }
    if (g.thread_rank() == 0) { storeR(c, upd.r); acc.add(upd, u, r0, xPrev(c)); }  // error max, restart dot
}
```

- **Register caching** halves the Y traffic: Y_c is read once per visit instead of once for the gather and once for
  the scatter. Pick `R` so that `G*R` covers the 90th percentile of $|\mathcal R_c|$ in the color, and check the
  register count in the `-Xptxas -v` output (watch for spills).
- **Group size per color** comes from the median $|\mathcal R_c|$: ≤ 8 → G=4, ≤ 24 → G=8, ≤ 64 → G=16, otherwise 32.
  For $|\mathcal R_c|\gtrsim 512$ (long rod paths), a whole block per contact with a block-level reduction. Dispatch
  through template instantiations.
- Exact coloring uses no atomics: the rows of contacts in one color are disjoint, so the scatter is race-free and
  deterministic. The relaxed coloring uses `atomicAdd` (native FP64 since sm_60) on all rows, or only on rows flagged
  as interface rows.
- Contacts with `rho == 0` return immediately (they keep their value, as on the CPU).

### 7.2 Colored GS sweep

- **Large colors:** one kernel launch per color over its contiguous contact range, with `threadsPerBlock = 256`,
  `threadsPerBlock / G` contacts per block, and a grid covering the color.
- **Tail colors:** colors that would get a single block are merged into one **single-block tail kernel**. It loops
  over the tail colors with `__syncthreads()` between colors. Within a block, `__syncthreads()` orders global memory
  accesses, so the next color sees the scatters. Greedy colorings have a long tail of tiny colors, and this turns tens
  of launches into one.
- Medium colors (2–8 blocks): measure whether a cooperative kernel with `grid.sync()` between colors beats separate
  launches inside a CUDA Graph (§9.3).

### 7.3 Jacobi iteration (two kernels)

1. **Row kernel** (`RowMajorYView`): $t_j = D^{-1}_{jj}\sum_{(c,p)\in\text{row }j} y_p\cdot y_c^{\text{ext}}$, where
   $y^{\text{ext}}_c = x_{k,c} + \beta(x_{k,c} - x_{k-1,c})$ is formed **on the fly** from $x_k$, $x_{k-1}$ and the
   device scalar $\beta$ (lazy extrapolation: $y$ is never stored). Row lengths are highly imbalanced: separator rows
   of rods are touched by almost all contacts. Bin the rows by length: thread per row, warp per row, block per row.
   Alternatively use merge-path SpMV.
2. **Contact kernel:** gather $u_c = q_c + Y_c^Tt$, local step with update step $\rho_c/L$, test with
   $\omega\rho_c$, write $x_{k+1}$, accumulate the error max and the restart dot. No scatter.

**Baseline first:** before writing (1)–(2), implement Jacobi with two `cusparseSpMV` calls and one projection kernel.
Store $D^{-1}Y$ as an $n\times3n_c$ CSR (dInv folded into the values) and $Y^T$ as a $3n_c\times n$ CSR, and use
`CUSPARSE_SPMV_CSR_ALG2` for deterministic results. Then replace them with the fused kernels and quantify the gain
(fewer bytes, fewer launches). Interview story: vendor-library baseline → fused custom kernels → measured gain.

### 7.4 Refresh kernel

$t = D^{-1}Yr$ from $r$: the row kernel with $\beta = 0$. It is used for the GS confirmation sweep, the periodic
refresh (§8.4) and the initialization.

### 7.5 Reductions

- Error maximum: block reduce, then one `atomicMax` per block on the bit pattern. For nonnegative doubles the IEEE
  order equals the `unsigned long long` order:
  `atomicMax(reinterpret_cast<unsigned long long*>(p), __double_as_longlong(x))`. Apply `fabs` first so that the sign
  bit is 0. A NaN's pattern (`0x7FF8…`) is then larger than `+inf` (`0x7FF0…`), so NaN propagates like `nanMax`. Keep both the relative and
  the absolute error (CPU `SweepError`).
- Restart dot $\sum_c (y_{k,c}-x_{k+1,c})^T(x_{k+1,c}-x_{k,c})$: block reduce, then one `atomicAdd` per block. This is
  not bitwise deterministic. Deterministic mode (§9.5): per-block partials, then a second tiny kernel.
- Accumulators are double-buffered by sweep parity. The control kernel reads buffer `k%2` and zeroes it for sweep
  `k+2`.

### 7.6 Power iteration

$z\leftarrow P^{1/2}WP^{1/2}z/\|\cdot\|$ with $Wz = Y^T(D^{-1}Yz)$ (row kernel + contact gather kernel). 30–50
iterations from a random start, then use $L = 1.05\cdot$ the Rayleigh quotient (a slight overestimate keeps the step
safe). Relaxed colors: the same iteration restricted to the contacts of color $\chi$, sequentially over the colors. The
total cost is about (iterations) × nnz(Y), the same as one global power iteration, because the colors partition the
contacts. For exact colors, assert $L_\chi = 1 \pm 10^{-10}$ in debug builds (this validates ρ and the coloring).

---

## 8. Nesterov, restart and the convergence state machine on the device

### 8.1 Device control state

```cpp
struct Control {               // device memory, one instance; written only by the control kernel
    double a;                  // Nesterov's a_k (1 after a reset)
    double beta;               // extrapolation used by the NEXT sweep (0: none)
    double errBefore;          // absolute error of the previous sweep (+inf at start)
    int sweep, maxSweeps;
    int fresh;                 // the next sweep's input is not extrapolated and t was recomputed
    int phase;                 // Running, Confirming, Converged, Diverged, SweepLimit
    int done;                  // all kernels return immediately when set (early exit)
};
struct Accum { unsigned long long errRelBits, errAbsBits; double restartDot; int changed; };  // ×2 (parity)
```

### 8.2 One sweep (GS) / iteration (Jacobi), all on the device

1. Sweep kernels. Every kernel starts with `if (ctl->done) return;`, a single broadcast load. They read $\beta$, form
   their input $y_k$ lazily where possible, and accumulate the error and the restart dot.
2. **Control kernel** (1 thread). It mirrors `schurGaussSeidel()`'s loop logic exactly:
   NaN → `Diverged`; `errRel <= 1` and `fresh` → `Converged`; `errRel <= 1` and not fresh → request a refresh and reset
   (`beta = 0, a = 1`, next sweep `fresh`); otherwise the Nesterov update with the restart tests
   (`errAbs > 1.05 * errBefore` or `restartDot > 0` → reset). It sets `done` on Converged, Diverged or SweepLimit.
3. GS only: the **extrapolation kernel** $r \leftarrow x + \beta(x - x_{\text{prev}})$,
   $t \leftarrow t + \beta(t - t_{\text{prev}})$. It is skipped (early return) when $\beta = 0$, and it runs the refresh
   instead when requested. Jacobi needs no extrapolation kernel thanks to lazy extrapolation in the row kernel.

`finish()` semantics: if the loop stops right after an extrapolation that no sweep used, return $x$ (not $y$). Keep
$x_{\text{prev}}$/$x$ in ping-pong buffers so that "the last sweep output" is always addressable without copies.

### 8.3 Lagged restart (communication avoidance)

The restart decision of sweep $k$ needs a global reduction over sweep $k$, i.e. a grid-wide barrier. The design above
pays it through the control kernel boundary. Optimization (implement only after profiling): fold the control logic into
the *next* sweep's first kernel. Every block redundantly computes the same $\beta$ from the same (finished) accumulators,
and block 0 writes the new state into the other parity buffer. This saves one launch per sweep. Variant for multi-GPU
(§9.6): use the restart decision from sweep $k-1$ ("lagged restart"). The extra momentum step this may allow is caught
by the error-growth test. In the theory document, note that restarts are a heuristic on top of a scheme whose
convergence (FISTA) does not depend on them.

### 8.4 Drift of t

In GS, $t$ is maintained by scatters and extrapolations, so rounding accumulates (as on the CPU). Refresh $t$ from $r$
every `refresh_interval` sweeps (default 50) and always before a confirmation sweep. The CPU does the latter; the former
is new and cheap. In Jacobi, $t$ is recomputed every iteration, so no drift occurs.

---

## 9. Synchronization and communication (what to optimize, and how to talk about it)

Hierarchy on one GPU (cost per event, order of magnitude):

| level | mechanism | cost | where it is needed |
|---|---|---|---|
| warp | shuffles | ns | gather reduction in a contact group |
| block | `__syncthreads()`, shared memory | ~100 ns | tail colors, block reductions |
| grid | kernel boundary / `grid.sync()` | 2–5 µs | between colors, between Jacobi kernels, after reductions |
| host ↔ device | sync + PCIe/NVLink copy | 10–50 µs | convergence check, final result |

Principle: **no host round trip per sweep, and as few grid barriers per sweep as the algorithm allows.**

### 9.1 Error checks: compute every sweep, read rarely

The natural map is a by-product of the local step: one extra projection for Jacobi, none for GS. With fused
reductions, the device-side convergence test costs almost nothing, so the device evaluates it **every** sweep. What is
expensive is the host *learning* about it. Therefore:

- The host enqueues `check_interval` sweeps, then `cudaMemcpyAsync` of `Control` into pinned memory plus
  `cudaEventRecord`, then enqueues the next batch, and only then waits for the *previous* batch's event (a pipelined,
  one-batch lag). The GPU never idles waiting for the host.
- Overshoot costs nothing, because sweeps after convergence early-exit through `ctl->done` (≈ launch cost only).
- `check_interval`: fixed (10, 50, 100) or adaptive. Estimate the linear rate from the logged error history (device ring
  buffer of `errAbs`), predict the sweeps to tolerance, and use half of that, clamped to [10, 200].
- Log the error every sweep into a device ring buffer (cheap) for convergence plots. Copy it once at the end.

The user's idea of "error only every 10/50/100 iterations" thus becomes "error every iteration on the device, host
visibility every 10/50/100". It is the same communication saving without delayed convergence detection.

### 9.2 Kernel fusion

Each fusion removes one grid barrier and one pass over memory. Lazy extrapolation removes Jacobi's extrapolation pass.
Folding the control kernel into the next kernel saves another launch. Fusing the reductions into the update kernels
saves separate reduction passes.

### 9.3 CUDA Graphs

Capture one sweep (GS: all color kernels, tail kernel, control, extrapolation) or a batch of `check_interval` sweeps
into a CUDA Graph and launch the batch with one `cudaGraphLaunch`. This removes the CPU launch overhead (≈ 2–4 µs
per kernel), which is the dominant cost for domino-like scenes with many colors. Since **CUDA 12.3**, conditional
`WHILE` nodes let the whole loop run inside one graph: the control kernel calls
`cudaGraphSetConditional(handle, !done)`, and the host syncs only at the end. Make this stage 3 (§13). There are
reports of problems with nested conditional loops, so keep it a single, non-nested loop and keep the stream-based
loop as a fallback.

### 9.4 Persistent cooperative kernel (alternative to graphs)

One kernel launched with `cudaLaunchCooperativeKernel`, grid = resident blocks (occupancy API). It loops over the
colors with `cg::this_grid().sync()` between them and does the control logic in block 0 behind a grid sync. This gives
zero launches per sweep. The costs: occupancy is fixed by the largest register demand, and every color, even a tiny
one, costs a full grid barrier. Compare it against the graph variant and report which wins per scene.

### 9.5 Determinism

Exact coloring + deterministic SpMV + deterministic reductions give bitwise reproducible runs. Relaxed coloring
(atomic scatters) and the atomic error/dot reductions do not. Setting `deterministic`: two-phase reductions (per-block
partials, fixed-order final sum) and, for relaxed colors, per-entry scatter buffers followed by a segmented row
reduction. Measure and report the cost.

### 9.6 Multi-GPU outlook (theory document and interviews, not to implement now)

Partition the contacts by connected component (rigid scenes) or by ND top-level subtrees (rods). Interface rows of $t$
(the top separators) are replicated. Per Jacobi iteration there is one `ncclAllReduce` (sum) on the interface rows,
plus the scalars (error max, restart dot, flags) packed into one small buffer: latency-bound messages are fused into
one. Overlap the allreduce with the local part of the next iteration using the lagged restart (§8.3), as in pipelined
CG (Ghysels & Vanroose 2014). GS across GPUs is block-Jacobi between devices, i.e. the relaxed coloring with
"device = color group"; Proposition 2 provides the step rule.

---

## 10. API and integration

### 10.1 Public header `src/ffclib/solver/gpu/schur_gauss_seidel_gpu.hpp` (no CUDA includes)

```cpp
namespace ffclib {
enum class GpuIteration { ColoredGaussSeidel, Jacobi };
enum class GpuColoring { Exact, Relaxed };
enum class GpuSetup { Gpu, Host };   // Y, D^-1, q from cuDSS on the device, or from the CPU factor (§4.4)
enum class JacobiOperator { ExplicitY, CudssSolve };  // W z by gathers with Y, or by one cuDSS solve per iteration

struct SchurGaussSeidelGpuSettings {
    Law law{Law::Coulomb};
    double atol{1e-6}, rtol{0};
    int max_sweeps{10000};
    double relaxation{1};                       // omega (GS); stopping-test step is relaxation * rho_c for all variants
    // local step: SOC projection only (no LocalSolver option on the GPU)
    int refinement_steps{2};
    bool nesterov{true};
    GpuIteration iteration{GpuIteration::ColoredGaussSeidel};
    GpuColoring coloring{GpuColoring::Exact};
    int max_colors{512};                        // exact coloring gives up above this (Lemma 6 bound)
    int interface_multiplicity{32};             // relaxed coloring: rows touched by more contacts are interface rows
    double relaxed_safety{1.9};                 // omega_chi = min(relaxation, relaxed_safety / L_chi)
    double jacobi_step_safety{1.0};             // Jacobi update step = jacobi_step_safety * rho_c / L
    int power_iterations{40};
    int check_interval{0};                      // 0: adaptive (§9.1)
    int refresh_interval{50};                   // GS: recompute t from r every N sweeps
    bool cuda_graphs{true};
    bool deterministic{false};
    GpuSetup setup{GpuSetup::Gpu};              // Gpu: cuDSS + packed forward solves (§4.3); Host: CPU factor + Y (§4.4)
    bool sparse_forward_fallback{true};         // §4.6 when packed dense RHS traffic exceeds y_dense_limit_bytes
    JacobiOperator jacobi_operator{JacobiOperator::ExplicitY};  // or CudssSolve (§4.7, no Y)
    bool reuse_analysis{true};                  // reuse the cached cuDSS analysis if K's pattern matches (§4.1)
    double y_drop_tolerance{1e-14};
    std::size_t y_chunk_bytes{0};               // 0: 25 % of free device memory, at most 2 GB
    double y_dense_limit_bytes{50e9};           // total dense RHS traffic above which §4.3 is not used
    int device{0};
};

class GpuContext;  // opaque: CUDA stream, cuDSS handle, memory pool; reusable across solves (time stepping)
std::unique_ptr<GpuContext, void (*)(GpuContext*)> makeGpuContext(int device);

// Same contract as schurGaussSeidel(); throws std::runtime_error if no device is available.
Result schurGaussSeidelGpu(const Problem& pb, const SchurGaussSeidelGpuSettings& settings, const Solution* guess = nullptr,
                           GpuContext* context = nullptr);
}  // namespace ffclib
```

`res.seconds` includes setup, as on the CPU, but **not** CUDA context creation and `cudssCreate`. These happen in
`makeGpuContext` (or a warm-up when `context == nullptr`) and are reported separately in `res.status`. `res.status`
carries the breakdown: analysis, factorization, Y build, coloring, power iteration, iterations and finish times (CUDA
events), plus nnz(Y), rows per contact, colors (sizes), L or L_χ range, and $\max_j m_j$.

### 10.2 Files (all new unless marked)

| path | content |
|---|---|
| `src/ffclib/solver/gpu/schur_gauss_seidel_gpu.hpp` | public API (above) |
| `src/ffclib/solver/gpu/schur_gauss_seidel_gpu.cu` | driver: setup, loop, finish; host-side state machine and polling |
| `src/ffclib/solver/gpu/cuda_check.hpp` | `FFCLIB_CUDA_CHECK`, `FFCLIB_CUDSS_CHECK`, `FFCLIB_CUSPARSE_CHECK` |
| `src/ffclib/solver/gpu/device_buffer.hpp` | RAII `DeviceBuffer<T>`, pinned host buffer, CUDA event timer |
| `src/ffclib/solver/gpu/kkt_cudss.hpp/.cu` | cuDSS wrapper: analysis, factorization (+ checks), full/partial solves, `dInv`, refactorization |
| `src/ffclib/solver/gpu/packing.hpp/.cpp` | host: connected components of K (union–find), packing colors of contacts (§4.3) |
| `src/ffclib/solver/gpu/contact_blocks_gpu.cuh/.cu` | packed Y build (RHS scatter, extraction per contact, drop, compaction), sparse forward substitution (§4.6), W_cc, ρ, q, transposed Y, renumbering |
| `src/ffclib/solver/gpu/contact_math.hpp` | `FFCLIB_HD` Vec3, SOC cone projection, De Saxcé shift, natural map, 3×3 eigenvalue |
| `src/ffclib/solver/gpu/coloring.hpp/.cpp` | host row-greedy exact/relaxed coloring, multiplicities, statistics |
| `src/ffclib/solver/gpu/sweep_kernels.cuh/.cu` | contact visit, color kernels, tail kernel, Jacobi row/contact kernels, control, extrapolation, reductions |
| `src/ffclib/solver/gpu/power_iteration.cu` | L and L_χ |
| `src/ffclib/schur.hpp`, `schur.cpp` (**modified**) | expose `kktMatrix()`; accessors for the `Host` setup path (contact rows/values, `inverseD`) |
| `src/ffclib/solver/schur_gauss_seidel.hpp/.cpp` (**modified**) | optional contact order (§11.1); move `ContactBlocks` to a header if the Host path needs it |
| `examples/solve.cpp` (**modified**) | solvers `schur-gauss-seidel-gpu`, `schur-gauss-seidel-gpu-relaxed`, `schur-jacobi-gpu`; options `--setup host|gpu`, `--check-interval N`, `--interface-multiplicity N`, `--deterministic`, `--no-graphs` |
| `tests/test_schur_gauss_seidel_gpu.cpp` | §11 (built only with `FFCLIB_WITH_CUDA`; skips with exit code 77 when there is no device) |
| `CMakeLists.txt`, `cmake/FindCUDSS.cmake` (**modified**/new) | §10.3 |
| `README.md` (**modified**) | solver table, build flags |

### 10.3 CMake

```cmake
option(FFCLIB_WITH_CUDA "GPU Schur Gauss-Seidel/Jacobi (CUDA >= 12.4, cuDSS >= 0.6)" OFF)
if(FFCLIB_WITH_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit 12.4 REQUIRED)
    find_package(CUDSS 0.6 REQUIRED)   # cmake/FindCUDSS.cmake: cuDSS's own config package, else CUDSS_ROOT/VIRTUAL_ENV
                                       # (pip wheel nvidia-cudss-cu12, already in the cuOpt venv on Grete)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set_property(TARGET ffclib PROPERTY CUDA_ARCHITECTURES 80 90)
    endif()
    target_sources(ffclib PRIVATE src/ffclib/solver/gpu/schur_gauss_seidel_gpu.cu ...)
    target_link_libraries(ffclib PRIVATE CUDA::cudart CUDA::cusparse CUDSS::CUDSS)
    target_compile_definitions(ffclib PUBLIC FFCLIB_WITH_CUDA)
    target_compile_options(ffclib PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo>)
endif()
```

`-lineinfo` maps Nsight Compute source counters to lines without disabling optimizations. Eigen must not leak into
`.cu` translation units except where needed: keep host Eigen code in `.cpp` files. Keep the version script
(`ffclib_exports.map`) working; kernels are not exported anyway. On Grete: `module load gcc/13.2 cuda/12.x` (choose
≥ 12.4 via `module avail cuda`) in `jobs/env.sh`, building and running with the same modules.

---

## 11. Tests (each milestone adds its tests; all compare against CPU code)

### 11.1 Required change to the CPU solver

Add `std::vector<int> contact_order` (empty: natural order) to `SchurGaussSeidelSettings`, and let `sweep()` iterate
`for (int c : order)`. This is the only behavioural extension of CPU code; with an empty order it is identical to
today.

### 11.2 Test list

| id | test | criterion |
|---|---|---|
| T0 | cuDSS gate (§4.3 a–c), packing exactness (Lemma 7: W_cc from packed vs. one-contact-per-column RHS on slinky and a domino subset), inertia, NPIVOTS, `dInv` vs `CUDSS_DATA_DIAG`+`PERM_REORDER_ROW` | 1e-12 to 1e-13 relative |
| T1 | `contact_math.hpp` vs `cone.hpp` on random and edge cases (μ=0, polar cone, inside, boundary, $\|x_T\|=0$, NaN) | ≤ 2 ulp |
| T2 | coloring: exact colors have pairwise disjoint row sets; relaxed colors only share interface rows; stats | exact |
| T3 | **colored GS (Nesterov off) vs CPU SGS with `contact_order` = color order**: r after k = 1, 5, 50 sweeps | 1e-12 relative (not bitwise: FMA contraction) |
| T4 | same with Nesterov on | same converged flag; sweeps within ±2; final r 1e-10 |
| T5 | Jacobi without momentum: $f(x_k)$ monotone (convexified, random feasible problem); with FISTA: converges to the naive solver's velocity | as `test_schur_gauss_seidel.cpp` (2), (5) |
| T6 | relaxed coloring: $\omega_\chi L_\chi < 2$ for all colors; convexified law converges; exact colors give $L_\chi = 1$ | 1e-10 |
| T7 | the CPU test suite's cases (point mass sticking/sliding/convexified, stiff chain, converged guess → 1 sweep, sweep limit, invalid settings throw) for all three GPU variants, SOC projection only | as on the CPU |
| T8 | Y drop tolerance: W_cc from compacted Y vs dense chunk; nnz(Y) GPU vs CPU | ≤ 1e-13 relative; report the nnz ratio |
| T9 | ffclib-library instances (one domino, one slinky): converge and `res.errors` comparable to the CPU SGS | report |
| T10 | `compute-sanitizer` memcheck, racecheck, synccheck, initcheck on T3, T5, T6 | clean |

---

## 12. Performance plan

### 12.1 Measurement protocol

- Same instances, same tolerances, CPU SGS single-threaded on `standard96s` (Sapphire Rapids, `-march=sapphirerapids`)
  vs GPU on `grete:shared -G A100:1` (and H100). Report median of 5 runs, with a warm-up solve excluded.
- Report time to tolerance (work–precision curves: atol 1e-4 … 1e-10), sweeps, time per sweep, and the setup breakdown
  separately. A GPU win that comes only from setup or only from iterations must be visible.
- Breakeven: per instance, the smallest number of sweeps at which GPU (setup + sweeps) beats the CPU.

### 12.2 Profiling

- NVTX ranges for every phase (setup substeps, sweep batches, finish).
- **Nsight Systems:** launch gaps between color kernels, host polling stalls (there should be none), graph vs stream
  timelines.
- **Nsight Compute** on the color kernel, the row kernel and the contact kernel: DRAM throughput (% of peak), L2 hit rate
  for `t` gathers (expect high), achieved occupancy vs theoretical, registers per thread (spills from register
  caching?), warp stall reasons (expect `long_scoreboard` from the gathers), and branch efficiency in the local step.
- Roofline plot (Nsight Compute) for these kernels: they should sit on the memory slope. If they are far below it, the
  limit is latency or synchronization, not bandwidth, which is the expected result for many-color GS.

### 12.3 Optimization order (stop when profiling says the next item does not matter)

1. Graphs for the sweep batch (launch overhead)
2. Tail-color merging
3. Group size per color + register caching
4. Fused Jacobi kernels instead of cuSPARSE
5. Folding the control kernel into the next kernel
6. Conditional WHILE graph or persistent kernel
7. Sign-folded $\hat Y$ (drop the `dInv` gather)
8. Mixed precision (§12.4)

### 12.4 Mixed precision (later, separate setting)

Store Y in FP32 and accumulate in FP64. This halves the Y traffic. The error is $|W - W_{32}|\sim10^{-7}\|W\|$, which
caps the attainable natural map. Remedy (defect correction): iterate with $W_{32}$ but use
$\tilde q = q + (W - W_{32})x$, recomputed with FP64 Y every `refresh_interval` sweeps. The fixed point then satisfies
the FP64 problem. Only implement this if the profile shows Y traffic is the limit (domino will not; long rod paths
might).

### 12.5 Expectations per scene (to be confirmed by measurement)

- **domino** (K = M, 215 256 contacts, $|\mathcal R_c|\le12$): the showcase for **exact colored GS**. Expect tens of
  colors of thousands of contacts each, no atomics, a cheap setup (packing, $p$ small) and a sweep in the 0.1 ms
  range against ≈ 5–10 ms on one CPU core. Jacobi's $L$ grows with the contacts per body, so it will need many more
  iterations than GS. Domino is where the GS–Jacobi trade-off shows most clearly.
- **slinky** (one rod, 2 683 contacts, n ≈ 10⁴): exact GS is sequential (Lemma 6), so use relaxed GS or Jacobi. It is
  too small to fill an A100: 2 683 contacts × 8 lanes ≈ 21 k threads, against ≈ 220 k resident threads. Every
  iteration is latency-bound (a few µs per kernel). **The GPU may lose to the CPU here.** Report it anyway; it marks the
  lower size limit and is an honest data point (CUDA Graphs help most here).
- **net_wires** (n ≈ 1.34·10⁶, 81 873 contacts): the largest setup (analysis, factorization of a 1.3 M quasi-definite
  matrix, Y). If the wires are separate components, packing works and relaxed GS/Jacobi parallelize over contacts. If
  the net is one component, Y comes from §4.6 and exact GS is again sequential. The amortized-analysis numbers (§4.1)
  matter most for this scene.

---

## 13. Milestones (in this order; the first GPU numbers arrive at M2)

| milestone | content | done when |
|---|---|---|
| **M0** | CMake option, `cuda_check`, `DeviceBuffer`, cuDSS wrapper, factorization checks | T0 (inertia, NPIVOTS, phase split a) passes on Grete |
| **M1** | components + packing colors, packed Y build (GPU path), Host path, dInv, W_cc, ρ, q, final balance, analysis cache | T0 b–c + packing exactness, T8; logs of p, nnz(Y), setup breakdown for all three scenes |
| **M2** | **Jacobi + FISTA** with cuSPARSE baseline (`ExplicitY`) and the Y-free operator (`CudssSolve`, §4.7), contact kernel, device control state, pipelined polling; `solve.cpp` integration | T1, T5, T7 (Jacobi), first CPU-vs-GPU table on all three scenes |
| **M2b** | only if M1 shows net_wires is one huge component: sparse forward substitution on the device (§4.6) | W_cc vs CPU on net_wires |
| **M3** | exact coloring, renumbering, colored GS (simple kernels, G = 32, no register caching), Nesterov + confirmation + refresh | T2, T3, T4, T7 (GS) |
| **M4** | performance: graphs, tail merging, group sizes, register caching, fused Jacobi kernels | Nsight reports; speed-up table |
| **M5** | relaxed coloring with L_χ | T6; τ study on slinky and net_wires |
| **M6** | optional: conditional WHILE graph / persistent kernel, deterministic mode, BK (§4.8), mixed precision | per item |

M2 deliberately precedes GS. Jacobi is the shortest path to a defensible GPU number (no coloring, two kernels) and is
needed anyway as the $m=1$ case of the framework.

---

## 14. Interview talking points (distilled)

- **Algorithm–architecture co-design:** one parameter (the partition into colors) spans sequential GS → colored GS →
  relaxed GS → Jacobi. Proposition 2 gives the step rule ($\omega_\chi L_\chi < 2$) for all of them. Parallelism and
  convergence speed trade off along this axis.
- **Explicit $Y = L^{-1}P\hat H$:** the iteration's triangular solves (sequential, latency-bound on GPUs) become gathers
  and scatters. This trades memory for parallelism, and cuDSS's split solve phases make it possible without access to L.
  Packing contacts on disjoint components of K into shared right-hand sides (Lemma 7) cuts the setup from
  $3n_c$ to $3p$ dense solves: from ≈ 840 GB of traffic to ≈ 0.2 GB on domino.
- **Know the limit:** Lemma 6. For one flexible body the exact dependency graph is complete, so no implementation trick
  gives parallel exact GS. Say this before an interviewer does.
- **Synchronization hierarchy:** warp, block, grid, host. Per-sweep cost is $\max(\text{bytes}/\text{BW}, m\tau_{\text{sync}})$;
  many-color GS on small contact counts is synchronization-bound, hence graphs, persistent kernels and tail merging.
- **Communication avoidance:** device-side convergence state machine, fused reductions, lazy extrapolation, pipelined
  host polling with early-exit kernels, lagged restart, packed scalar allreduces (multi-GPU).
- **Correctness engineering:** gate tests on undocumented library behaviour, inertia check, colored GS ≡ sequential GS
  in color order (Lemma 4) as an exact oracle, sanitizers, deterministic mode.
- **Measure, don't guess:** vendor baseline first (cuSPARSE), then fusion, each step backed by Nsight data and a
  roofline position.

---

## 15. Open points

Decided: see "Decisions (2026-12-07)" at the top. Solver names: `schur-gauss-seidel-gpu` (exact colors),
`schur-gauss-seidel-gpu-relaxed`, `schur-jacobi-gpu`.

Still open (answers change §4.3/§4.6 and the M2b decision):

1. **net_wires:** is the net one connected structure (wires joined by bilateral constraints), or separate wires
   that touch only through contacts? M1's component count answers this automatically, but knowing it earlier decides
   whether M2b is needed.
2. **CPU reference numbers:** the status line of the CPU `schur-gauss-seidel-project-soc` for each scene
   (ordering, nnz L, height, nnz Y, rows per contact, setup time). Use it to size Y on the device and to set the
   expectations in §12.5.

---

## References

- A. Beck, M. Teboulle, A fast iterative shrinkage-thresholding algorithm for linear inverse problems, SIAM J. Imaging Sci. 2 (2009).
- A. Beck, L. Tetruashvili, On the convergence of block coordinate descent type methods, SIAM J. Optim. 23 (2013).
- B. O'Donoghue, E. Candès, Adaptive restart for accelerated gradient schemes, Found. Comput. Math. 15 (2015).
- H. Mazhar, T. Heyn, D. Negrut, A. Tasora, Using Nesterov's method to accelerate multibody dynamics with friction and contact, ACM TOG 34 (2015).
- Yu. Nesterov, Efficiency of coordinate descent methods on huge-scale optimization problems, SIAM J. Optim. 22 (2012).
- O. Fercoq, P. Richtárik, Accelerated, parallel, and proximal coordinate descent (APPROX), SIAM J. Optim. 25 (2015).
- R. J. Vanderbei, Symmetric quasidefinite matrices, SIAM J. Optim. 5 (1995).
- M. T. Jones, P. E. Plassmann, A parallel graph coloring heuristic, SIAM J. Sci. Comput. 14 (1993).
- P. Ghysels, W. Vanroose, Hiding global synchronization latency in the preconditioned conjugate gradient algorithm, Parallel Comput. 40 (2014).
- NVIDIA cuDSS documentation: data parameters (`INERTIA`, `NPIVOTS`, `DIAG`, `PERM_REORDER_ROW`, `USER_PERM`), solve phases, Schur complement mode.
- NVIDIA, Dynamic control flow in CUDA Graphs with conditional nodes (CUDA ≥ 12.3; IF/WHILE).
