# Status and next steps (2026-12-09)

## Done

- Committed by the user (95a4017 "Major restructuring and simplifications."): `src/ffclib/` problem, io, error,
  cone.hpp; tests; `FORMAT.md`; everything else in `extras/`. Problems split off into the local clone of
  `ffclib-library` (staged there, not committed or pushed).
- Uncommitted (working tree): `src/ffclib/solver/` with `solver.hpp` (Law, Result with status), `gauss_seidel`,
  `conic/` (`cone_program`, `clarabel`, `scs`, `qoco`, `conicxx`, `cuopt`; CPU ones built by default); `velocity()` in problem; `cmake/ConicSolvers.cmake`
  (+ `FindCUOPT.cmake`, `scs_exports.map` from extras); `examples/solve.cpp` with `--solver` (an unknown name lists the built solvers); `test_gauss_seidel`,
  `test_conic`; the closed-form point mass and the feasible random problem in `tests/common.hpp`.
- On the real problems (step 500, one thread):
  - Gauss–Seidel from the file's guess, tolerance 1e-4: domino Coulomb 1,390 sweeps / 2.1 s, convexified 2,720 /
    3.0 s; slinky not converged after 20,000 sweeps (Coulomb 7.7e-4, convexified 2.1e-3).
  - Clarabel (defaults): domino Solved, 25 iterations, 2.4 s, convexified error 1.7e-5; slinky Solved, 20 it,
    0.4 s, 1.2e-4. SCS (defaults): domino "solved", 0.34 s, 1.2e-3; slinky "solved" after 25 iterations with error
    1.1e3 (1e-6: 3.8e2, 1e-8: 16.5 after 3,950 iterations / 3.2 s). cuOpt: no GPU here.
  - QOCO (defaults): domino Solved, 21 it, 1.8 s, 8.6e-5; slinky Solved, 18 it, 0.25 s, 9.2e-4. ConicXX: domino
    Solved, 27 it, 2.1 s, 2.3e-5; slinky Solved, 20 it, 0.27 s, 2.4e-4.
  - Coulomb and the zero-shift law differ by ~0.2 m/s (domino) and ~0.05 m/s (slinky).
- 2026-11-20: errors redesigned (design.md): `Errors{balance, bilateral, coulomb, convexified}` at the candidate's
  own v, `errors(pb, solution)`; the solvers return their own v. Findings on `net_wires_000030` (nv 670,458,
  nb 669,016, nc 7,240, masses 4.9e-10 … 850) that led to it, with the old evaluation at M⁻¹(f + Hr + Gλ):
  Clarabel/ConicXX at 1e-10 balance residual 1e-8 → bilateral error 1e-2 (3e-7 at their v); SCS defaults 2e-4 → 47
  (9e-6). Contact error ≈ √(gap/(nc ρ_c)): QOCO gap 3e-3 → 3e-6 lowered it only 3e-2 → 1.6e-3 ("Solved" at 1e-10: gap
  relative to the objective 6.9e4). The user plans to change ConicXX's stopping test to infinity norms.
- CardilloCxx's `tests/test_ffclib_export.cpp` (fetches ffclib `main`) calls `errors(pb, r, lambda)` and compares
  `coulomb` with max(engine Coulomb, bilateral) and a contact shift: needs `errors(pb, sol)` and direct comparisons.
- 2026-11-20: `cmake/Dependencies.cmake`: Eigen and HDF5 from an installation or fetched (Eigen 3.4.0, since 2026-12-09 Eigen 5.0.1; HDF5 1.14.6
  tarball with SHA256, static, PIC, with zlib 1.3.1 that HDF5 fetches itself). Eigen's build tree in the user package
  registry broke a remote configure that had failed at HDF5 before; the search now ignores the registry and a fetched
  Eigen no longer registers itself (CMP0090).

## Accuracy of the conic solvers (2026-11-24)

Uncommitted (2026-11-30, one isolated change against ConicXX bba8063): ρ_c from the effective Schur block
(`schur.{hpp,cpp}` from `schur-newton-solvers`, `contactRho()`), computed outside the solvers' timing and passed to
`coneProgram(pb, rho)` and `errors(pb, solution, rho)`; contact rows scaled by σ_c = √ρ_c. Postponed: ConicXX `ctol`
(`tol_comp` and per-cone weights `comp_scale` = 1/σ_c in the ConicXX working tree, uncommitted; the ffclib side
removed again; design open: weights, scalar or callback). Tested and **removed** (user, 2026-11-25): the free-velocity
shift of the cone program, variable Δv = v − M⁻¹f, q = 0, b′ = b + GᵀM⁻¹f, w′ = w + HᵀM⁻¹f. The findings below
are kept because they explain why the solvers' stopping tests fail on net_wires.

Why the shift: the objective ½vᵀMv − fᵀv = −½fᵀM⁻¹f + ½ΔvᵀMΔv is dominated by the free motion, which contacts
and joints cannot change. Correction energy / objective at the stored solutions: net_wires 100 1.5e-10,
net_wires 1025 1.3e-6, net_detailed 200 4.4e-5, domino 500 9e-4, slinky 500 ≈ 1. The solvers' relative gap (and
their normalization by ‖q‖ = ‖f‖) then measures the free motion; the absolute gap, a difference of costs ~1e5,
cancels below ~1e-11.

Convexified contact error, base (σ scaling) → shift, atol = rtol as given, no `ctol` (one thread; SCS not run on
net_wires; S = Solved, aS = AlmostSolved, SI = SolvedInaccurate, NE = NumericalError, max = max_iters):

| problem | tol | Clarabel | QOCO | ConicXX | SCS |
|---|---|---|---|---|---|
| net_wires 100 | 1e-8 | 1.8e-2 → **9.1e-6** | 1.0e-2 → **5.1e-5** | 1.6e-2 → **2.9e-5** | – |
| net_wires 100 | 1e-12 | 3.7e-8 aS → 1.7e-3 aS (1e-11: 1.1e-7 S) | 5.1e-5 → 1.3e-6 SI | 5.5e-7 → **4.1e-8** (20 → 13 it) | – |
| domino 500 | 1e-8 | 2.3e-5 → 8.5e-6 | 3.1e-4 SI (both) | 2.3e-5 → 9.2e-6 | 2.0e-8 → 5.5e-8 |
| domino 500 | 1e-12 | 6.4e-8 → 2.5e-8 | 3.1e-4 SI (both) | 1.5e-7 → 4.2e-9 aS | 4.0e-11 → timeout 300 s |
| domino 950 | 1e-12 | 4.0e-7 → 2.5e-6 aS | 2.2e-4 SI (both) | 1.2e-8 → 1.9e-8 (aS both) | 8.5e-10 → 9.5e-8 (max both) |
| domino 0 | 1e-12 | 5.6e-5 → 3.9e-5 (aS both) | 1.6e-5 SI (both) | 1.8e-8 → 2.5e-8 | 3.5e-12 → 4.2e-11 |
| slinky 500 | 1e-12 | 1.0e-6 → 9.5e-7 | 1.2e-4 SI (both) | 1.0e-6 (both) | 2.7e-9 → 3.0e-7 |
| net_detailed 200 | 1e-12 | 5.3e-7 aS → 7.6e-7 S | NE 5.1e-2 (both) | 1.6e-6 aS (both) | 2.8e-6 → 8.3e-7 (max both) |

- The shift is the decisive change for net_wires: all interior point methods gain three orders at 1e-8, and the
  balance (2e-8 → 1e-13) and bilateral rows (3e-7 → 1e-15) become exact. Elsewhere (correction energy ≥ 1e-5 of the
  objective) the interior point methods are about unchanged, within a factor of 2 either way.
- SCS gets worse with the shift (more iterations, larger contact error): its relative stopping test divides by
  ‖b‖ and ‖c‖, and the shift moves the free motion from c = q into b. Its base results are the best of all solvers
  on domino; on net_detailed it reaches max_iters.
- Clarabel at 1e-12 on net_wires 100 with the shift: its progress check (primal residual 7.8e-15 → 8.1e-10 in one
  step) ends it with AlmostSolved; 1e-9 / 1e-10 / 1e-11 give 9.1e-6 / 6.3e-7 / 1.1e-7, all Solved.
- QOCO: SolvedInaccurate at a fixed iteration on domino and slinky whatever the tolerance; NumericalError on
  net_detailed. Its limits are inside QOCO.
- Remaining floors: degenerate contacts (error ~ √gap) on domino around 1e-8 (ConicXX), net_detailed ~1e-6 for every solver.
- The shift does not always win. net_wires 1025 (heavy bodies in contact, correction energy / objective 1.3e-6),
  ConicXX at atol = rtol = 1e-8: without `ctol` 1.6e-2 (20 it) → 5.3e-4 (36 it), only 30×; with `ctol` 1e-8
  7.6e-8 (50 it, aS) → **1.4e-5** (106 it, aS), 200× worse. Not yet understood. Candidates: the cold start x = 0 is
  now v = M⁻¹f instead of v = 0 (b′ and w′ carry the free motion, so many contacts start far from feasible), and
  the homogeneous embedding's path depends on q and b, so it is not the same path shifted.
- What the shift removes is only the free motion. Inside the correction energy, contacts of heavy and light bodies
  still differ by many orders (masses 4.9e-10 … 850 on net_wires), so a gap test resolves the heavy contacts first;
  the light ones still need a per-contact test (`ctol`).

Cost of the shift for a solver (the concern behind it; ffclib is a benchmark, its error measure may be expensive,
the solver may not):
- It needs M⁻¹f: one factorization of M and one solve, before the solver's own KKT factorizations. Diagonal and
  rigid-body (block-diagonal) M: negligible. Consistent FEM mass matrices: one sparse Cholesky of M, a principal
  block of the KKT matrix, so at most about one KKT factorization next to the 15–100 of an interior point method
  (a few percent), plus the memory of a second factor. (`coneProgram` currently factorizes M twice, once in
  `contactRho`; sharing the factor removes that.)
- The shift need not be exact: any v₀ gives q = Mv₀ − f, and the constant left in the objective is
  ½(f − Mv₀)ᵀM⁻¹(f − Mv₀), i.e. shrinks with the square of v₀'s error in the M-norm. Cheap choices without a
  factorization: a few Jacobi-preconditioned CG steps (consistent FEM mass matrices are spectrally equivalent to their
  diagonal, condition number of the scaled matrix bounded independently of the mesh size), or, in a time stepper,
  the previous velocity (f = M v_n + h f_ext, so v₀ = v_n leaves q = −h f_ext); the latter is producer knowledge,
  which ffclib's format does not have.
- In a solver whose stopping test we control (ConicXX) the shift should be unnecessary: it acts only through the
  stopping tests (relative gap against |cost| ~ 1e5, normalization by ‖q‖, cancellation of the cost difference).
  Measuring the gap as s'z/τ² and normalizing without the free motion gives the same effect without any solve with M.

Proposed next (to discuss):
1. Decided: no shift in ffclib (it helps the black-box interior point methods on net_wires 100, hurts SCS and
   ConicXX with `ctol` on net_wires 1025, and costs a solve with M); fix ConicXX's stopping test instead (3.).
2. ConicXX `ctol` with the shift: rerun the ctol table; then decide weights / scalar / callback (callback is exact
   for μ ≠ 1 and the Coulomb law).
3. ConicXX: the gap as s'z/τ² instead of the cost difference (no cancellation).
4. net_detailed's floor: retry the mass (Jacobi) scaling of the variables now that q = 0 (it hurt net_wires'
   bilateral rows before the shift).
5. The Coulomb law: a fixed-point loop over convex problems (w shifted by μ‖u_T‖) around any conic solver.

## Primal and dual cone program (2026-12-02)

`dualProgram()` (generic dual of any cone program) and `ConicSettings::form`; Clarabel, SCS, QOCO, ConicXX with both
forms on domino 716, slinky 500, net_detailed 200 (snapshots of 2026-12-01; net_wires 2009 dropped, too slow),
tolerances 1e-8 / 1e-12, raw data `reports/ffclib_report/data/conic_bench.txt`:
- Contact error about the same in both forms (within a factor 2–3 either way; ConicXX at 1e-12 on domino 2e-8 dual
  against 3e-7 primal, on net_detailed 4.9e-6 dual against 5.3e-7 primal).
- Bilateral error much worse in the dual form: ConicXX slinky 1e-2 (primal 1e-13), net_detailed 3e-3 (2e-9); QOCO
  slinky 1.7e-4 (6e-14). In the dual program the bilateral rows are no constraints but part of its optimality
  conditions (its stationarity in z), which the solvers meet only to their relative tolerance.
- The dual is 10–40 % slower for the interior point methods (more variables, an equality block [P Aᵀ]); SCS is
  10–100× slower and does not converge on slinky (100 000 iterations) and gives no result within 300 s on domino.
- So the primal (velocity) form is the better default; cuOpt needs a dual form (no duals with cone constraints) and
  takes both, the dual (default) and the reduced dual (2026-12-03; untested, no GPU).
- Reduced dual (`reducedDualProgram()`, the former hand-built cuOpt form: (v, λ, t), ½λᵀCλ in the objective, no
  copies π and no rows C_KKπ = C_K:λ; nb variables and rows fewer than the dual), `reports/ffclib_report/data/conic_bench_reduced.txt`:
  domino identical to the dual (no bilateral rows). Clarabel: bilateral rows accurate (slinky 1e-13, net_detailed
  8e-11, primal 2e-9), contact error as primal, time between primal and dual. ConicXX: worse (bilateral slinky 1e-2,
  net_detailed 0.43; contact error net_detailed 6.7e-4 at 1e-8). QOCO identical to the dual, SCS as poor. No form is
  best for every solver: primal for ConicXX, QOCO, SCS; primal or reduced dual for Clarabel.

## Schur solvers: orderings, condensed variant, Nesterov (2026-12-03)

Uncommitted, on top of the Schur draft (backup of the tree before: scratchpad of session 2fb2ccc0, `backup/`):
- `ordering.{hpp,cpp}` (new): `Ordering::{AMD, NestedDissection, METIS}`, `eliminationOrder()`, own nested dissection
  (George–Liu level-structure bisection, leaves of <= 32 rows by AMD, ~150 lines, no dependency). The Eigen ordering
  adapter `NestedDissectionOrdering<I>` was removed (user, 2026-12-03: only a test used it; CardilloCxx's
  BlockSparseLDLT takes a plain order, `eliminationOrder()`). METIS only with `-DFFCLIB_WITH_METIS=ON` (`cmake/Metis.cmake`:
  an installed METIS with metis.h, otherwise METIS 5.2.1 + GKlib v0.0.1 fetched and compiled into the static target
  `ffclib_metis`; both paths tested 2026-12-03, the installed one with a prefix emulating libmetis-dev). Ordering code
  restructured into named steps (user, 2026-12-03); orders, W_cc and solver results bitwise unchanged.
- `schur.{hpp,cpp}`: `LdltFactor` (LDLᵀ of P A Pᵀ in a given ordering, `forward()` along the elimination tree,
  `height()`, `permutation()`, `matrixL()`); `SchurComplement` on top of it, default ordering nested dissection
  (also for `contactRho()`).
- `schur_gauss_seidel`: the default solver of the library and of `ffclib_solve` (user, 2026-12-03); `ordering`,
  `nesterov`. The condensed variant (`Elimination::PerSweep`, CardilloCxx's condensed solver) was removed again
  (user, 2026-12-03; sources before the removal: scratchpad of session 2fb2ccc0, `backup_before_landing/tree.tar`).
  `solver/nesterov.hpp` (new, O'Donoghue–Candès restart), also `GaussSeidelSettings::nesterov`.
  `ffclib_solve`: solver names of the report (`schur-gauss-seidel-project-soc`, `-exact-quartic`,
  `condensed-gauss-seidel-*`; renamed 2026-12-03 from `schur-pgs`, `schur-nsgs`, `condensed-pgs`, `condensed-nsgs`),
  `--ordering amd|nd|metis`, `--no-nesterov` (Nesterov is the default of all Gauss-Seidel solvers since 2026-12-03,
  user). Settings: `LocalSolver::ProjectSoc` (renamed from
  `Projection`), `LocalSolver::ProjectAlartCurnier` (2026-12-03, `cone.hpp: projectAlartCurnier()`, Coulomb's law
  only; CLI `schur-gauss-seidel-project-alart-curnier`; on slinky, net_detailed, domino within ±5 % of project-soc) and
  `LocalSolver::Exact` (kept, user). Separate rho_N, rho_T for Alart-Curnier as CardilloCxx's contact_rho (split,
  diagonal) were tried and removed again (user): with Nesterov spectral fastest on 9 of 11 problems, split up to 2.3x
  slower on slinky; without Nesterov 1-13 % faster. Report bullet in `data/variants.tex`; `data/ac_steps.patch`
  re-adds the option.
- Nesterov fixes (2026-12-03, found when making it the default): `finish()` replaced a converged sweep output by the
  previous one (naive GS only; Schur resets before its confirming sweep); the direction test now covers all
  percussions (r and lambda; before only r, blind when all contacts are open); the growth test uses the absolute error
  (the relative one saturates at 1/rtol). Without them naive GS + Nesterov stalled with rtol and omega = 1.5.
- Tests: `test_ordering` (new), Nesterov in `test_gauss_seidel`, `test_schur_gauss_seidel`.
- Report (since 2026-12-03 its own repository `reports/LaTeX/`, formerly `reports/ffclib_report/`): sections ordering (with the chain example), Nesterov, benchmark
  (`data/variants.tex`, raw data `data/bench_variants.txt`), figures via `data/chain_example.py`,
  `data/ordering_figures.py` (dumps from `data/dump_ordering.cpp`, ~40 MB, not kept in the repository).

Findings:
- The ordering does not change the iterates but the reaches |R_c| (cost per sweep, memory of Y). AMD turns rods and
  wires into paths: slinky 500 height 9895 of 9906 rows, 3266 rows per contact; net_wires 2009 4348 (Y ~8 GB). Nested
  dissection: heights 67 / 61, 108 / 113 rows per contact, for 1.3–1.7× nnz L; setup faster. Own ND ≈ METIS.
- Benchmark (11 problems, Coulomb, atol 1e-5, warm start): Nesterov cuts Schur sweeps 5.5–11×; Schur PGS + Nesterov is
  the fastest variant on every problem with bilateral rows (slinky 0.75–3.5 s, net_detailed 0.14–0.31 s), 1.4–16×
  faster than condensed + Nesterov, which needs 2.1–4.7× more sweeps. NSGS 20–55× slower than PGS + Nesterov.
- Setup of the Schur solver on net_wires_tmp 45 (n = 1.34 M, 7240 contacts, ~1.0 s; driver and raw output in the
  scratchpad of session 2fb2ccc0, `mf/`): assembling K 0.10 s, ND ordering 0.63 s, permuting 0.05 s, symbolic 0.09 s,
  numeric 0.14 s, contact blocks 0.02 s. L's largest column has 18 entries (fronts ≤ 19 × 19). `MultifrontalLDLT`
  (Eigen master) on the same ND-permuted K: numeric 0.62 s at the default pivot threshold 0.01 (171k 2×2 pivots, nnz L
  2×), 0.20 s at 1e-8, plus 0.2–0.35 s for `matrixL()`; slower than `SimplicialLDLT` (0.15 s). Its value stays the
  pivoting for rows without compliance (item 4 below), not speed. K's pattern is identical in net_wires_tmp steps
  2–46: ordering and symbolic analysis (0.72 s) could be done once per pattern, leaving ~0.3 s per problem
  (estimate). Not implemented: an API change (discuss).
- test_conic: SCS reduced dual on the random problem fails its balance bound (1.4e-9 > 1e-9) because ρ differs from
  the old code in the last bits (different elimination order); borderline test, not changed.

Solver improvements, after the current changes have landed (user, 2026-12-03):
- Condensed against CardilloCxx on net_wires_tmp (nv 670,458, nb 669,016, nc 7,240; warm start from the file,
  atol 2e-4 to match CardilloCxx's accuracy): same algorithm (exact bilateral solve per sweep, mass-only contact
  blocks, Gauss-Seidel, Nesterov, warm start); sweeps ~30 ms on both sides. CardilloCxx's net_wires scene has no
  `solver.criterion`, so it stops on VelocityRms (RMS of the velocity change over all nV, tol 1e-4) at a natural map
  of 1e-4 to 2e-4 after 2-10 iterations, 0.52-0.88 s. ffclib condensed: 1-9 sweeps, 1.07-1.24 s, of which ~1.0 s is
  setup; ffclib Schur: 1-4 sweeps, 1.10-1.14 s, error 2.8-4.2e-5 (5-7x smaller). The gap is the setup, not the
  sweeps. CardilloCxx factorizes S_bb with its own BlockSparseLDLT, ffclib with scalar SimplicialLDLT (AMD).
  The impression "CardilloCxx is much faster" came from different targets (report atol 1e-5 on other problems,
  user's run on net_wires_002452 at atol 1e-10).
- Reuse the analysis (proposal, not discussed in detail yet): split `LdltFactor` into an analysis (ordering, pattern
  of P K P^T, map from the entries of M, G, C into it, symbolic factorization, elimination tree) and a numeric
  refactorization; a solver object keeps the analysis while the patterns of M, G, C stay the same (generic, no
  producer knowledge); `ffclib_solve` with several files solves them with one analysis and reports analysis and
  per-problem time. Expected ~0.3 s setup per problem on net_wires_tmp instead of ~1.0 s (estimate from the split
  above), i.e. Schur ~0.4 s per step. The condensed variant's S factorization (AMD) is reusable the same way.
- Orderings, once the analysis is reused (the ordering may then be expensive): what it still affects per problem is
  the numeric factorization (ND 2.1e8 flops, 0.14 s; AMD 7e7, 0.09 s) and the rows per contact (sweeps, contact
  blocks; ND ~100, AMD 4348). Ideas: choose among candidates (ND with other leaf sizes, METIS with several trials) by
  a cost model from the symbolic analysis only (fill plus mean depth of the velocity rows); weight the velocity rows
  by the contacts that hit them (pattern of H) and keep them high in the tree. Expected gain small (~0.1 s per step);
  the reuse itself is the large one.
- `MultifrontalLDLT`: not for speed here (see above), and not needed for rows without compliance either (section of
  2026-12-09).

Open questions for the user:
- Drop tolerance for Y rows (relative to the column): the exact test keeps round-off rows (AMD slinky 3266 vs 964 with
  the old 1e-12 rule); effect with ND not measured.

## Rows without compliance, blocked contacts, Eigen 5 (2026-12-09)

The new problems in `ffclib-library/Global/CardilloCxx/` (cardhouse, chain_fountain, chute, cilia_walker, domino,
leaning_tower, printer3d, rubber_band, slinky, stacked_spheres, strandbeest) contain rows with C_kk = 0 ("perfect"):
chain_fountain 795, strandbeest 48, cilia_walker 156, printer3d 230 per step. K is nonsingular in all of them.
- Zero pivots (cilia_walker every step, printer3d every step): nested dissection puts a perfect row before **all** of
  its velocities (cilia_walker 3, printer3d 62–91 rows); its row of L is then empty and d_k = −C_kk = 0 exactly. Before
  only some of them (chain_fountain 312 rows) it worked, d_k < 0, but that is no guarantee. Not singularity, not
  rounding.
- Fix (implemented 2026-12-09, below; prototype `reports/LaTeX/data/perfect_rows/moved_and_mf.patch`): the **moved ordering**, ND with each perfect row
  moved right behind its last velocity. If G restricted to the perfect rows has full column rank, every leading block
  of the permuted K has inertia (velocities, bilateral rows), so the LDLᵀ with 1×1 pivots exists, d > 0 on velocities
  and d < 0 on bilateral rows: an inertia check (count of d ≤ 0 on velocities or d ≥ 0 on bilateral rows) reports
  redundant perfect rows instead of a meaningless "zero pivot". Keeps the elimination tree, the diagonal D, the paths
  of Y_c and the GPU's 1×1 pivots. Measured (one step per scene): every scene factorizes; nnz L and rows per contact
  equal to ND where nothing moves, chain_fountain nnz L 9,436 vs 13,066 and 34.8 vs 36.3 rows per contact,
  strandbeest nnz L +7 % with equal rows; sweeps equally fast.
- `MultifrontalLDLT` (Eigen master, ported into the prototype: 2×2 blocks diagonalized by a 2×2 rotation, rows of Y_c
  by a reach over L's graph plus partner rows) also factorizes every scene but with up to 30× more nnz L and 23× more
  rows per contact (printer3d 9.6 M / 4,308 rows unscaled), 2×2 pivots even on quasi-definite K (slinky 1,398). With
  Ruiz equilibration 1.1–11× nnz L; with pivot threshold 1e-6 nearly 1×1 pivots but wrong on printer3d (contact error
  324). Not needed; report section `sec:perfect`.
- Equilibration (symmetric Ruiz, D K D): W_cc is invariant in exact arithmetic. Ratio of the largest to the smallest
  scale factor 1e5 (chain_fountain) to 5e13 (cilia_walker). Not needed by the LDLᵀ in the moved order; useful as a
  diagnostic of badly chosen units. Eigen has only the unsupported `IterScaling` (unsymmetric API).
- **Blocked contacts**: W_cc = 0 when H_c lies in the range of the perfect rows (both bodies welded together). Only
  printer3d has them: 152 contacts in 49 of 50 steps, λ_max(W_cc)/λ_max(H_cᵀM⁻¹H_c) ≤ 1.8e-16 in magnitude, every
  other contact of all scenes ≥ 1.1e-2 (M is diagonal in all 550 files). Cause on the CardilloCxx side (collision
  filter of beam hulls), see `printer3d_blocked_contacts.md`.
  Their ρ_c is the inverse of rounding noise; the result of the step depends on it (printer3d_017409: 1.6e-4 vs 4.2e-5).
- Eigen 5 (uncommitted): `cmake/Dependencies.cmake` requests Eigen3 5 (accepts every 5.x) or fetches 5.0.1 with
  `EIGEN_BUILD_CMAKE_PACKAGE`; `ffclibConfig.cmake.in` `find_dependency(Eigen3 5)`; README. ConicXX calls
  `find_package(Eigen3 3.4)` unconditionally and took the system's 3.4 next to ours: `cmake/ConicSolvers.cmake` hands
  it ffclib's target through an empty package configuration in the build tree. Upstream fix for ConicXX:
  `if(NOT TARGET Eigen3::Eigen) find_package(Eigen3 ...)`. Builds warning-free; tests as before (test_conic's SCS
  reduced dual bound: fixed, see below).
- `ffclib_solve` (uncommitted): exceptions end in a message and exit status 1 instead of a core dump (uncaught zero
  pivot on cilia_walker); invalid usage, also an invalid number, exit status 2.
- Implemented (uncommitted, user 2026-12-09):
  - `LdltFactor`: the moved ordering (rows of zero diagonal behind their last neighbour with a nonzero diagonal; rows
    behind the same velocity in their order in K: chain_fountain 34.8 instead of 38.9 rows per contact in their ND
    order). All 300 files of the six scenes with bilateral rows factorize.
  - Blocked contacts: `SchurComplement::delassusBlock()` throws (std::invalid_argument, "possibly ill-posed") if
    λ_max(W_cc) < √ε λ_max(H_cᵀ diag(M)⁻¹ H_c) (user: diag(M) instead of M, since M⁻¹H is dense for a non-diagonal
    M; rejected: the size of the terms of W_cc, Σ_j |D_jj⁻¹| y_cj y_cjᵀ, which needs an extra output of
    `LdltFactor::forward`, and a constant, which depends on the units). The reference is `freeContactRho()`
    (error.hpp; ρ_c^free = 1/λ_max(H_cᵀ diag(M)⁻¹ H_c), each entry a merge of two columns of H_c), computed once in
    the constructor of `SchurComplement`; the test is λ_max(W_cc) ρ_c^free < √ε. At most 6 % of the setup
    (factorization and blocks; slinky, `perfect_rows/block_cost.txt`). Open (user, 2026-12-09): use ρ^free as the
    error's weight instead of contactRho() (no factorization, but a different measure). On
    all 550 files of the 11 scenes: exactly the 49 printer3d steps; ratio ≥ 1.1e-2 for every other contact, ≤ 1.8e-16
    in magnitude for the 152 blocked ones (`reports/LaTeX/data/perfect_rows/beta_diag.txt`).
  - `kktMatrix()` public in `schur.hpp` (used by the report's drivers).
  - `test_conic`: balance and bilateral bound 10 × the native tolerance (measured up to 1.4e-9 at 1e-9, SCS reduced
    dual); failure messages print the errors.
  - Tests: `test_ordering` (held chain: fails without the move; perfect-row KKT in every ordering, with the signs of
    D of the proposition), `test_error` (welded pair: blocked, compliant, against the ground).
- Removed again (user, 2026-12-09: they only diagnose bad inputs and enlarge the source): Ruiz equilibration
  (`ruizScaling()`, `ffclib_solve --equilibration`), the sign check of D and the size (cancellation) test of the
  pivots of rows without compliance. Findings and code: `removed_checks.md`. Consequence: redundant rows without
  compliance are reported only through an exactly zero pivot.
- Scaling W and the percussions (one factor per contact, the only scaling that keeps the cones) leaves the Schur
  Gauss–Seidel iterates unchanged (per-contact steps ρ_c; report sec:equil). Clarabel and SCS equilibrate by
  default; QOCO's `ruiz_iters` defaults to 0 and ffclib leaves it: worth a try (open).

## Next steps

0. Parallel sweeps and the GPU solver (2026-12-08, `plan_parallel_schur.md`): CPU colored, relaxed and Jacobi sweeps
   done and tested; GPU solver written and compiled, first run, tests (also `compute-sanitizer`) and benchmarks on
   Grete with `reports/LaTeX/data/grete/job.sh`; thread scaling there too.
1. cuOpt on bwUniCluster (build on a GPU node with `-DFFCLIB_WITH_CUOPT=ON`; `test_conic` then runs it).
2. CardilloCxx export follows the new format (no metadata, no shift, `.hdf5`, ffclib names); then re-export domino
   and slinky into ffclib-library and update its README.
3. More solvers (the user's plan); the benchmark from `extras/` on top of the new library.
4. Rows without compliance: re-export printer3d after the CardilloCxx fix of its collision filter
   (`printer3d_blocked_contacts.md`).

## Open questions for the user

- Before the first push of ffclib-library: CardilloCxx export committed and the families re-exported (the files
  carry `producer_version = 5e112296f652-dirty`, absolute paths in the old `export.config`), license chosen for
  both repositories (fclib is Apache 2.0).
- The local directory is still `cfcbench` (CardilloCxx's `.gitignore` has `cfcbench*`, the worktree's
  `cmake/Cfc.cmake` defaults to it): rename to `ffclib` together with the CardilloCxx export.
- CardilloCxx's export (worktree `CardilloCxx-cfc`, `-DCARDILLO_WITH_CFC=ON`) no longer builds against this
  repository (it uses `cfc::cfc`, `Record::meta`, `Problem::shift`).
