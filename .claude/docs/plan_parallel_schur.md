# Plan: parallel Schur Gauss–Seidel (colored, relaxed, Jacobi) on the CPU, then the GPU (2026-12-07)

Source: `gpu_schur_gauss_seidel_guide.md` (repo root, untracked, called "the guide" below). This plan reviews the
guide, puts a CPU/OpenMP stage in front of it, and lists the report work. Nothing is implemented yet.

## Decisions (user, 2026-12-07)

1. The inexact (relaxed) method targets **slinky**-like problems (one flexible body: one contact per exact color),
   and net_wires. Domino uses the exact coloring.
2. **One `Sweep` enum** in the settings, `--sweep` in `ffclib_solve`.
3. **Start from main; ignore `reuse_ldlt`.** No reuse of the analysis of K, neither on the CPU nor on the GPU (no
   cuDSS analysis cache): every solve analyzes and factorizes, and the benchmarks time it that way. Reuse is an
   obvious later improvement, not a goal now.
4. **OpenMP is optional** (`FFCLIB_WITH_OPENMP`): without it ffclib builds and runs as today, single-threaded, and
   all four sweeps still work (serially).
5. **GPU runs on Grete** (A100). Code is written here, pushed by the user, built and run there.
6. **Benchmark problems: the three files in `data/`** (gitignored): `domino_000518.hdf5`, `slinky_000950.hdf5`,
   `net_wires_002452.hdf5` (byte-identical to the library files measured in §2).

## 1. Review of the guide

The guide is sound: the partitioned-iteration framework (§2.2), the explicit Y (§3), cuDSS packing (§4.3) and the
device-side state machine (§8) fit the CPU code. The points below correct it or decide what it left open. Every
number comes from §2 of this plan.

1. **No analysis reuse (decision 3).** Drop the guide's cuDSS analysis cache (§4.1 "analysis once per scene",
   `reuse_analysis`, the pattern hash, the cached component labels) and the `GpuContext*` argument (§10.1). The GPU
   entry point is a free function like the CPU's on main, `schurGaussSeidelGpu(pb, settings, guess)`. It creates
   the CUDA context, stream and cuDSS handle *before* its timer starts and reports that time separately in the
   status (the guide's rule "context creation does not count"); analysis, factorization and Y build are part of
   `res.seconds`, as on the CPU.
2. **Scene names.** "domino_000518" is `domino_small_000518.hdf5` (nv 162 816, nc 215 256: the sizes match).
3. **Domino is not made of 6×6 blocks.** M is *diagonal*: K has 162 816 components (one per row), so R_c is just the
   ≤ 12 rows of H_c (11.9 on average). Packing p = max_j m_j = 22 (the guide expected 30–60); 28 exact colors (the
   guide expected ≈ 50). The guide's conclusion stands: the packed setup is cheap, and exact colored GS is the method
   for this scene.
4. **net_wires_002452 has 920 components** (largest 6 966 rows), p = 875. Packed RHS traffic is
   3·875·1.34·10⁶·8 B ≈ 28 GB, below `y_dense_limit_bytes` = 50 GB. This answers the guide's open point §15(1):
   **M2b (sparse forward substitution on the device) is not needed.** Exact coloring needs at least p = 875 colors
   there, though (all contacts of a wire conflict): net_wires is the main case for the relaxed coloring.
5. **Slinky confirms Lemma 6**: the exact coloring has one contact per color (2 683 colors). Jacobi needs
   ω < 2/L = 0.036 (L = 55.8); on domino ω < 0.22 (L = 9.0).
6. **The guide's relaxed coloring (§6.2) can degenerate.** If rows with m_j > τ are ignored, then at τ = 16 a
   single color collects 2 019 of slinky's 2 683 contacts with L_χ = 55 (as bad as Jacobi). At τ = 64 it works well
   (73 colors of ≤ 54 contacts, L_χ ≤ 3.6). The guide's default τ = 32 lies between these two regimes, so it is a
   risky default. The alternative, a **row-capacity** coloring (at most k contacts of one color per row), is clean
   on domino (L_χ ≈ k, 8 colors at k = 4) but worse on slinky (k = 64: 42 colors, L_χ up to 18), because it also
   counts the weak couplings through the root separators. Neither rule wins on both scenes; decide by measurement
   (C4 below). New lemma for the report: for D ≻ 0 (no bilateral rows) a capacity-k color has L_χ ≤ k (Cauchy–Schwarz
   on z^TWz = Σ_j d_j(Σ_{c∋j} y_cj·z_c)²), which matches the measured L_χ ≈ k on domino.
7. **Step rule with momentum.** Prop. 2 (ω_χ L_χ < 2) is a rule for plain block descent. With Nesterov on (the
   default), the FISTA guarantee for Jacobi needs a step of at most 1/L, i.e. `jacobi_step_safety` ≤ 1. The guide's
   default of 1 is right, but the report must say why. For relaxed colors with momentum (θ = 1.9) there is no
   theory; only the restarts protect it.
8. **No `contact_order` in the public settings** (guide §0.1, §11.1). The test oracle for Lemma 4 is cheaper to get
   in another way. Run the sequential solver on a *contact-permuted copy* of the problem (columns of H, w, μ in color
   order): Y_c and W_cc do not depend on the contact order, so the colored and the sequential iterates must be
   **bitwise** equal. Afterwards the CPU colored solver is the oracle for the GPU colored solver (T3), so the API stays
   smaller.
9. **Serial parts the guide does not mention (CPU Amdahl).** `Nesterov` (`nesterov.hpp`) runs serial vector
   operations over r (3n_c) and t (n) after every sweep, and `ContactBlocks::t(r)` is a serial scatter. For domino
   that is ≈ 0.8·10⁶ doubles per sweep, comparable to a parallel sweep. Both need parallel loops with a fixed chunking,
   so that sums are deterministic for a given thread count. The Y build (`LdltFactor::forward` uses one workspace) and
   the final balance stay serial at first, and the setup time is reported separately.
10. **Toolchain here.** Local nvcc is 12.0 (the guide needs ≥ 12.4), and there is no GPU. cuDSS headers exist in
    `~/venvs/cuopt` (cuDSS 0.7.1, CUDA 12.9 runtime, cuSPARSE) and `~/Downloads/cudss`. With a local CUDA 12.9
    toolkit (side by side with Ubuntu's 12.0) the GPU code compiles here (`CMAKE_CUDA_ARCHITECTURES=80`); it runs only
    on Grete (decision 5).

## 2. Measurements (2026-12-07, main's `schur.cpp`, nested dissection, row-greedy coloring sorted by |R_c|)

Drivers: `/tmp/claude-1000/s/600828901762/scratchpad/coloring/{coloring_stats,lipschitz,components}.cpp` (scratch;
they become report generators in `reports/LaTeX/data/`, see §6).

| problem | nc | components of K | nnz Y (rows/contact) | max m_j | exact colors (largest / median) | Jacobi L | 2/L |
|---|---|---|---|---|---|---|---|
| domino_small_000518 | 215 256 | 162 816 | 2 570 784 (11.9) | 22 | 28 (12 303 / 10 994) | 9.01 | 0.222 |
| domino_small_001296 | 8 471 | 10 176 | 99 750 (11.8) | 22 | 30 (651 / 376) | 9.02 | 0.222 |
| slinky_000500 | 3 474 | 1 | 373 512 (107.5) | 3 474 | 3 474 (1 / 1) | – | – |
| slinky_000950 | 2 683 | 1 | 287 711 (107.2) | 2 683 | 2 683 (1 / 1) | 55.8 | 0.036 |
| net_wires_002452 | 81 873 | 920 (largest 6 966 rows) | – | ≥ 875 | ≥ 875 | – | – |

Exact colors: L_χ = 1.000 for every color (Corollary 3; it also validates ρ_c and the coloring).

Relaxed colorings (L_χ by power iteration per color):

| problem | rule | colors | largest colors (size, L_χ) | L_χ median / max |
|---|---|---|---|---|
| domino 001296 | interface τ = 16 | 24 | (991, 8.48) (642, 2.06) | 1.39 / 8.48 |
| domino 001296 | capacity k = 2 | 15 | (1255, 1.98) | 1.98 / 2.00 |
| domino 001296 | capacity k = 4 | 8 | (2406, 3.96) | 3.97 / 3.98 |
| slinky 000950 | interface τ = 64 | 73 | (54, 3.59) (54, 2.02) | 1.55 / 3.59 |
| slinky 000950 | interface τ = 16 | 16 | (2019, 55.2) (62, 2.07) | 2.04 / 55.2 |
| slinky 000950 | capacity k = 16 | 168 | (16, 13.7) | 5.10 / 13.7 |
| slinky 000950 | capacity k = 64 | 42 | (64, 18.2) | 8.57 / 18.2 |

## 3. One framework, four sweeps

Following guide §2.2, the methods differ only in the partition of the contacts into groups ("colors"). Within a group,
all contacts update simultaneously from the same state, with update step ω_χ ρ_c:

| `Sweep` | partition | step | scatter inside a group | local solvers |
|---|---|---|---|---|
| `Sequential` (today) | singletons, natural order | ω ρ_c | – | all |
| `Colored` | exact coloring (disjoint R_c) | ω ρ_c | race-free, one phase | all (iterates = Sequential in color order) |
| `Relaxed` | coloring that ignores interface rows (rule: §1.6, C4) | min(ω, θ/L_χ) ρ_c | two phases: gather + local step, then scatter (interface rows by a deterministic row reduction) | project-soc, project-alart-curnier |
| `Jacobi` | one group | (θ_J/L) ρ_c, θ_J ≤ 1 with Nesterov (FISTA) | t recomputed: t = D⁻¹Y y (row-parallel with Yᵀ) | project-soc, project-alart-curnier |

`exact-quartic` is rejected (`std::invalid_argument`) for Relaxed and Jacobi: an exact local solve is not a
projected-gradient step, and Prop. 2 / FISTA do not cover it.

Common to all four (unchanged semantics): the stopping test uses the natural map at the test step ω ρ_c (guide
§2.5), independent of the update step. A passing sweep counts only from a fresh input, otherwise there is a
confirmation sweep. Nesterov restarts as before. Jacobi extrapolates only r, since t is recomputed every iteration.

## 4. CPU stage (OpenMP), as small PRs on main

OpenMP (decision 4): option `FFCLIB_WITH_OPENMP`, default ON; ON requires OpenMP (`find_package(OpenMP REQUIRED)`,
`OpenMP::OpenMP_CXX` linked PRIVATE to a shared ffclib), OFF builds today's serial library. The code uses only
`#pragma omp` (ignored without OpenMP) and guards the few `omp_*` calls with `#ifdef _OPENMP`. All four sweeps exist
in both builds; `threads = 1` gives the serial run in the OpenMP build. CI-like check: build and run the tests with
the option ON and OFF.

Proposed settings (to discuss):

```cpp
enum class Sweep { Sequential, Colored, Relaxed, Jacobi };
struct SchurGaussSeidelSettings {
    ...                                   // unchanged
    Sweep sweep{Sweep::Sequential};
    int threads{0};                       // OpenMP threads; 0: OpenMP's default (OMP_NUM_THREADS)
    int interface_multiplicity{64};       // Relaxed: rows shared by more contacts do not restrict the coloring (C4 may change the rule)
    double relaxed_safety{1.9};           // Relaxed: omega_chi = min(relaxation, relaxed_safety / L_chi)
    double jacobi_step_safety{1};         // Jacobi: update step jacobi_step_safety * rho_c / L
    int power_iterations{40};             // L and L_chi
};
```

`ffclib_solve`: `--sweep sequential|colored|relaxed|jacobi`, `--threads N`, `--interface-multiplicity N`. The solver
names stay unchanged (the family is named by its local solver).

| PR | content | files | tests |
|---|---|---|---|
| **C1 coloring** | row-greedy exact coloring and relaxed coloring from (offset, row), multiplicities m_j, statistics (colors, sizes, max m_j); pure host code, used by CPU and GPU | `src/ffclib/coloring.{hpp,cpp}` (new), `CMakeLists.txt`, `tests/test_coloring.cpp` | exact colors have disjoint row sets; relaxed colors share only interface rows; τ ≥ max m_j gives the exact coloring (guide T2) |
| **C2 OpenMP + colored** | `FFCLIB_WITH_OPENMP` (above); `ContactBlocks` stored in color order; one `omp parallel` region per sweep with `omp for` per color (barrier = color boundary); parallel `t(r)` (per color, race-free) and parallel Nesterov vector operations with fixed chunking | `CMakeLists.txt`, `cmake/ffclibConfig.cmake.in` (static install: `find_dependency(OpenMP)`), `solver/schur_gauss_seidel.{hpp,cpp}`, `solver/nesterov.hpp`, `examples/solve.cpp`, `README.md` | colored vs sequential on the contact-permuted problem: **bitwise** equal r after 1, 5, 50 sweeps, Nesterov off and on, 1 and 4 threads; the existing Schur tests with `Sweep::Colored` |
| **C3 Jacobi** | transposed Y (row-major, for t = D⁻¹Y y and the power iteration), power iteration for L, Jacobi step, stopping test at ω ρ_c | `solver/schur_gauss_seidel.cpp` (+ a small `power_iteration` helper if it grows) | f(x_k) monotone without momentum (convexified, random feasible problem); with FISTA it converges to the naive solver's velocity; L vs a dense λ_max on small problems; the point-mass closed forms; limits |
| **C4 relaxed** | relaxed partition, L_χ per color, ω_χ, two-phase color update, deterministic interface reduction; **choose the partition rule** (τ threshold with protection against a giant color, or row capacity k) by measuring slinky_000950 and net_wires_002452 | `coloring.{hpp,cpp}`, `solver/schur_gauss_seidel.cpp` | ω_χ L_χ < 2 for all colors; exact colors give L_χ = 1 ± 1e-10; convexified convergence; consistency: τ ≥ max m_j equals Colored, a single group equals Jacobi (no momentum, same step) |
| **C5 (optional)** | parallel Y build (per-thread workspaces of `LdltFactor::forward`), only if setup dominates after C2–C4 | `schur.{hpp,cpp}` | Y unchanged (bitwise) |

Benchmarks (CPU): the three files in `data/` (decision 6). Report sweeps, time per sweep, setup, and
time to atol 1e-4 … 1e-8 for 1, 2, 4, 8, 16 threads, Coulomb and convexified. Thread scaling should run on the cluster
(Grete's CPU nodes, so that CPU and GPU numbers come from one cluster), not on the shared workstation (CLAUDE.md:
one thread). Locally only 1-thread checks plus a short
4-thread correctness run. Expected: domino scales almost linearly (28 colors of ~11 000 contacts, t fits in L2/L3);
slinky gains little (relaxed colors of ≤ 54 contacts, so per-color barriers dominate); net_wires gains with relaxed
colors.

## 5. GPU stage (the guide's milestones, adjusted)

The guide's M0–M6 hold, with these changes:

- **Detailed timing report (user, 2026-12-07)**, every part separately, CUDA events on the solver stream (host-only
  parts with a steady clock), in `res.status` and in a machine-readable form for the report's generators: context
  and handle creation (outside `res.seconds`), H2D upload, cuDSS symbolic analysis (reordering + symbolic
  factorization), numeric factorization, solve for v_0 and q, D⁻¹ (SOLVE_DIAG), Y build (packed forward solves,
  extraction and compaction separately), W_cc and ρ, coloring and renumbering (host), transposed Y, power iteration
  (L, L_χ), the sweeps (total, per sweep, and per kernel class: color kernels, tail, control, extrapolation, refresh),
  host polling waits, the final balance (solve + refinement), D2H. The CPU solver reports the same coarse parts
  (analysis, factorization, contact blocks, coloring, sweeps, balance) since C2, so the two can be put side by side.

- **API**: free function `schurGaussSeidelGpu(pb, settings, guess)` in a header without CUDA includes; no
  analysis cache (decision 3). The settings reuse `Sweep` (`Colored`, `Relaxed`, `Jacobi`; `Sequential` is rejected) and add the GPU-only fields of
  guide §10.1. CLI: solver `schur-gauss-seidel-gpu` with the same `--sweep` (instead of three names).
- **Coloring**: the host coloring from C1, not a separate GPU copy. Relaxed rule: the one chosen in C4.
- **Oracles**: T3/T4 compare the GPU colored solver against the CPU `Sweep::Colored` with the same coloring (up to
  FMA). T5 against CPU Jacobi, T6 against CPU relaxed (same partition, same ω_χ).
- **M2b dropped** (net_wires: 920 components, p = 875). Keep the guide's switch to the Host path (§4.4) for
  problems above `y_dense_limit_bytes`.
- **Order**: M0 (cuDSS gate) → M1 (packed Y, Host path) → M2 (Jacobi + FISTA, cuSPARSE baseline, Y-free operator) → M3
  (colored GS) → M4 (performance) → M5 (relaxed) → M6 (optional items). M3 and M5 become ports of C2 and C4, with
  CPU oracles that already exist.
- Domino on the GPU: 28 colors × ≈ 3 µs synchronization ≈ 84 µs per sweep against ≈ 75 µs of Y traffic (2.57·10⁶
  rows), so the sweep is synchronization-bound, as the guide says. Here capacity k = 2 (15 colors, L_χ = 2) is an
  option worth measuring: half the barriers for a step of 1/2.

## Progress

- **C1 done** (2026-12-07): `src/ffclib/coloring.{hpp,cpp}`, `tests/test_coloring.cpp`. Exact coloring only; the
  relaxed rule comes with C4. The scan of a contact's rows runs from the highest row down and stops when all colors
  are taken: same coloring, slinky 0.26 s → 0.019 s. Cost on net_wires: 2.1 s (contacts on two wires rarely take
  all colors; it grows with Σ_j m_j²); the relaxed coloring ignores exactly these rows.
- **C2 done** (2026-12-07): `Sweep::Colored`, `threads`, `FFCLIB_WITH_OPENMP`, contacts renumbered by color, parallel
  t(r) and Nesterov chunks, timing breakdown in the status, `--sweep`, `--threads`. Both builds (OpenMP and serial)
  warning-free, all 8 tests pass; sequential results identical to main.
  One-off local timings (shared machine, 300 sweeps from the file's guess, Coulomb):

  | problem | sequential | colored, 1 thread | colored, 4 threads | colors (lower bound) | setup: analysis / factorization / blocks / coloring |
  |---|---|---|---|---|---|
  | domino_000518 | 22.5 ms/sweep | 25.4 ms | 6.9 ms | 28 (22) | 0.048 / 0.001 / 0.074 / 0.06 s |
  | slinky_000950 | 0.62 ms/sweep | 0.64 ms | 0.66 ms | 2 683 (2 683) | 0.007 / 0.001 / 0.013 / 0.019 s |
  | net_wires_002452 | – | 39 ms (20 sweeps) | – | 875 (875), 1–181 per color | 0.750 / 0.147 / 0.383 / 2.1 s |

- **C3 + C4 done** (2026-12-08): one group framework (`GroupLayout`: exclusive rows scattered at once, shared rows
  reduced row by row in contact order), `Sweep::Relaxed` (τ = `interface_multiplicity` 64), `Sweep::Jacobi`, L_χ by
  power iteration, ω_χ = min(ω, step_bound/L_χ), step_bound 1. Measurements (local, atol 1e-6 unless noted):
  slinky sequential 7129 sweeps; relaxed τ 64: 73 colors, L_χ ≤ 3.59, 7292 sweeps (step 1) / 6025 (1.9); τ 128:
  7548 / 6694; τ 256: 7190 / 5770; τ 16, 32: giant colors (L_χ 55, 52), no convergence; Jacobi L 55.5, none in 20000.
  domino (4 threads, Coulomb error after 300 / 1000 sweeps): colored 4.15e-4 / 3.63e-4, Jacobi(1) 2.34e-3 / 3.21e-4,
  Jacobi(1.9) 2.58e-2 / 8.6e-3, relaxed τ16(1) 1.53e-3 / 5.7e-4, relaxed τ16(1.9) 7.09e-3 / 1.2e-3 → step_bound 1.
  net_wires (200 sweeps, 4 threads): colored 875 colors, coloring 2.27 s, error 0.115; relaxed τ 64: 71 colors, 2–1764
  contacts per color, L_χ ≤ 2.16, coloring 0.55 s, power 0.24 s, error 0.092; τ 16: 23 colors, L_χ 39, error 0.59;
  Jacobi L 47, error 0.82.
- **GPU written** (2026-12-08, M0–M5 in one go, compiled with CUDA 12.9 for sm_80, not run): `src/ffclib/solver/gpu/`,
  `cmake/FindCUDSS.cmake`, `FFCLIB_WITH_CUDA`, `tests/test_schur_gauss_seidel_gpu.cpp` (GPU vs CPU after 1/5/50 sweeps,
  all sweeps, both setups, with and without Nesterov). Grete job script: `reports/LaTeX/data/grete/`. To verify there:
  cuDSS phases SOLVE_DIAG / FWD_PERM / FWD, INERTIA with PIVOT_NONE, refinement after the factorization.

## 6. Report (`reports/LaTeX/report.tex`, its own git repository)

New sections after "Nesterov's acceleration", each table and figure from a generator in `data/` (LaTeX/README.md
rule: change the generator, never the output):

1. **Parallel sweeps: one framework.** Partitioned projected iteration; Prop. 2 (block descent, ω_χ L_χ < 2) with
   proof; Corollary 3 (exact colors: L_χ = 1); Lemma 4 (colored = sequential in color order); Lemma 5
   (row-disjointness ⇒ W_cd = 0, a supergraph you can color without forming W); Lemma 6 (the limit: max_j m_j colors,
   one rod gives one contact per color) with the slinky numbers; why ρ_c and not W_cc⁻¹ (closed-form projection).
2. **Relaxed coloring.** The interface rule and the capacity rule; the new lemma L_χ ≤ k for D ≻ 0 (and with
   bilateral rows the bound with the positive part of W_cc); the measured tables of §2 (both rules, both scenes) and
   the failure mode (giant color).
3. **Jacobi = preconditioned FISTA/APGD.** Step 1/L, power iteration, Gershgorin intuition (L ~ coupled contacts:
   9 on domino, 56 on slinky), the stopping test independent of the step (§2.5 of the guide), restart as a
   heuristic, Nesterov on GS sweeps without guarantees (Anderson as outlook).
4. **CPU implementation (OpenMP).** Data layout in color order; one parallel region per sweep; the two-phase relaxed
   update and its deterministic interface reduction; determinism (bitwise for exact colors, fixed thread count for
   the rest); Amdahl (serial setup, Nesterov vectors made parallel).
5. **GPU implementation.** Explicit Y trades memory for parallelism (no triangular solves in the iteration); cuDSS
   setup (quasi-definite K, 1×1 pivots, inertia check, D⁻¹ by SOLVE_DIAG); packing Lemma 7 with p and the traffic per
   scene (domino 22, slinky 2 683 → 0.64 GB, net_wires 875 → 28 GB); kernels (contact visit by cooperative groups,
   register caching, tail colors, Jacobi row/contact kernels with lazy extrapolation); device state machine and
   pipelined polling; synchronization hierarchy and the cost model max(bytes/BW, m·τ_sync); CUDA Graphs or a
   persistent kernel; determinism; multi-GPU outlook.
6. **Benchmarks.** Tables: colors and L per scene (generators: the drivers of §2 → `data/coloring_stats.cpp`,
   `data/lipschitz.cpp`, `data/components.cpp`); sweeps / time per sweep / speed-up over threads (CPU); GPU setup
   breakdown and time to tolerance against the CPU; work–precision figures. Each script records its code state.
7. Updates: Table tab:solvers (colored sweeps: implemented; relaxed, Jacobi, GPU), the solver paragraph in
   Section 2 (the `--sweep` option), and "Summary and open points".

ffclib side: `README.md` solver table and options, `.claude/docs/design.md` (decisions: one `Sweep` enum, coloring
module shared with the GPU, OpenMP option), `.claude/docs/status.md`.

## 7. Workflow with Grete

Code is written and compiled here (CUDA 12.9 toolkit for compile checks, no GPU), left uncommitted; the user commits
and pushes, then builds and runs on Grete (`module load gcc/13.2 cuda/<≥12.4>`; cuDSS from the cuOpt venv's
`nvidia-cudss-cu12` wheel). Every GPU milestone ships with a Slurm job script that builds, runs the tests (also under
`compute-sanitizer`) and the benchmarks, and writes its raw output in the format the report's generators read.
Results come back as files for `reports/LaTeX/data/`.
