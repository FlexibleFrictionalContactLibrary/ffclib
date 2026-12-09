# Design decisions (user, 2026-11-19)

## Scope

A library for black-box solvers of one snapshot problem. A solver cannot know the history that produced the
problem, so the file holds only the problem (plus fclib's solution, guesses and info strings). Dropped from the
previous `cfc` library: the `/cfc` metadata (contacts, bodies, bilateral rows, provenance, reference residuals,
sequence), the frozen De Saxcé shift, the six other residuals and the relative scale, the JSON helper, the tools.
Structure a solver needs (bodies, colouring, articulated components) comes from the sparsity patterns.

## Name and layout

`ffclib` everywhere (namespace, target `ffclib::ffclib`, `<ffclib/...>`, options `FFCLIB_*`), like fclib uses
`fclib`. Flat layout as CardilloCxx's `src/cardillo/`: `src/ffclib/` with headers and sources side by side. Files end
in `.hdf5` (fclib's ending), no infix.

## Format (FORMAT.md)

- fclib's global problem + optional `/fclib_global/C`. No version, no extra group. Other groups are ignored, so
  the old exports (with `/cfc`, `desaxce_shift`) still read.
- Sizes `nv`, `nc`, `nb` (user). C symmetric PSD, both triangles stored: symmetry is checked (catches one-triangle
  storage), semidefiniteness only assumed (user). Why it is needed: K = [M, G; Gᵀ, −C] (the symmetric form for
  (v, −λ)) is congruent to blkdiag(M, −S), S = GᵀM⁻¹G + C; C ⪰ 0 gives S ⪰ 0, convex conic formulations and
  convergent Gauss–Seidel. LDLᵀ of K exists iff S is nonsingular, which redundant perfect constraints violate
  legitimately (v unique, λ not); Bunch–Kaufman exists for every symmetric matrix. So no check beyond M ≻ 0.
- Reader strict like fclib: `/solution` and guesses need v, r (and l if nb > 0). Pointers of compressed matrices
  are checked (no out-of-bounds reads on corrupt files). M is checked where it is factorized (MassInverse:
  positive diagonal, or LDLᵀ with positive pivots); its symmetry is not checked (fclib collection files store M
  in single precision).
- Own HDF5 reader instead of linking fclib: fclib exits the process on HDF5 errors and cannot read C. fclib is
  compiled only in `test_io` to prove both directions of compatibility.
- Arrays compressed (shuffle + gzip 4, chunks of 2^20 values): halves the files.

## Error measures (error.hpp)

Redesigned 2026-11-20 (user): the errors of a candidate (v, r, λ), one per condition, each evaluated at the
candidate's own v, no max over them (a max is easy to add later): balance ‖Mv − (f + Hr + Gλ)‖∞ (momentum units,
user's choice), bilateral ‖Gᵀv + b + Cλ‖∞, contacts max_c ‖r_c − proj_K(r_c − ρ_c û_c)‖/ρ_c for Coulomb and the
convexified law, Euclidean norm. Contacts with H_c = 0 are skipped. NaN propagates to the errors that use it.
`errors(pb, solution)`: every solver and every stored solution has a v; `errors(pb, solution, rho)` with ρ computed
once by the caller.

ρ_c = 1/λ_max(W_cc) with the effective Delassus block W_cc = H_cᵀM⁻¹H_c − H_cᵀM⁻¹G S⁻¹ GᵀM⁻¹H_c,
S = GᵀM⁻¹G + C, evaluated as H_cᵀ(K⁻¹)_vvH_c = Ĥ_cᵀK⁻¹Ĥ_c (no M⁻¹, S or C⁻¹ formed), the bilateral rows
eliminated (user, 2026-11-30; `schur.hpp` from the branch `schur-newton-solvers`, one factorization of
K = [M, G; Gᵀ, −C]): the mobility the contact actually has, joints included; H_cᵀM⁻¹H_c, which ignores the joints,
overstates it on slinky, net_detailed and net_wires by a factor 3…20 (median 6–8; domino has no bilateral rows,
identical). Contacts with H_c = 0 get ρ_c = 0 and are skipped. A contact that the rows block completely (W_cc = 0
up to rounding: λ_max(W_cc) < √ε λ_max(H_cᵀ diag(M)⁻¹ H_c), the mobility without bilateral rows with M replaced by its
diagonal, since M⁻¹H is dense for a non-diagonal M; W_cc has units, so a constant threshold would depend on the
producer's units: legitimate λ_max(W_cc) 0.36…1.8e7, printer3d's noise up to 9.5e-11) throws with the hint that the
problem is possibly ill-posed (user, 2026-12-09: almost always a modeling error, e.g. printer3d). No regularization
of the rows without compliance (user): it would change the measure, and for a completely blocked contact it would turn
W_cc = 0 into a tiny W_cc, i.e. a huge ρ_c that hides its percussion errors. Rows without compliance: the LDLᵀ moves
each behind its last velocity (exists for non-redundant rows; user, 2026-12-09; report sec:perfect); a zero pivot
throws. No checks of the pivots' signs or sizes and no equilibration in the library: they only diagnose bad inputs
(user, 2026-12-09; `removed_checks.md`). ρ_c belongs to the error measure (the benchmark),
not to the solvers: every solver that does not use it itself computes it before its timing starts (`Result::seconds`); the Schur solvers,
which use W_cc for their own steps, count it. For FEM-sized problems the factorization of K is the cost of the
benchmark, accepted (user).

Replaced: evaluation at v̄ = M⁻¹(f + Hr + Gλ) with (r, λ) only (Claude's proposal of 2026-11-19). It amplified the
conic solvers' balance residual by M⁻¹ into the bilateral error (net_wires: residual 1e-8 → bilateral 1e-2, at the
solver's v 3e-7). No solver needed it: cuOpt has no duals, but its dual cone program has v as a variable.

## Solvers

- Layout (user): solvers in `src/ffclib/solver/`, conic ones in `solver/conic/`; many more solvers will come.
- `solver/solver.hpp`: `Law` and `Result` (solution with the solver's own v, converged, status,
  iterations, both errors, wall time) are common; each solver has its own settings struct and one function.
- Naive Gauss–Seidel / SOR on the global problem: v kept equal to M⁻¹(f + Hr + Gλ); per sweep each bilateral
  row solved exactly ((G_kᵀM⁻¹G_k + C_kk) Δλ_k = −residual_k, couplings through C via the current λ), each contact one projection
  r_c ← proj_K(r_c − ωρ_c û_c), û with Coulomb's shift from the current u or zero (convexified); stop (user, as CardilloCxx's
  projection solvers) when every update of a sweep met atol + rtol |ξ|: rows |residual| vs ξ = Gᵀv + b, contacts
  the step's natural map d = Δr/(ωρ_c) with normal and tangential parts separately vs ξ = u (relative velocity);
  `Result::errors` evaluated once at the end. All solvers take `atol`, `rtol` (conic: mapped to native tolerances). For the convexified law it is block coordinate
  descent on the convex dual (every update decreases it for 0 < ω < 2); for Coulomb no guarantee. Implemented
  (`gauss_seidel.*`, `test_gauss_seidel`, `examples/solve.cpp`).
- Conic solvers (user: Clarabel, SCS, cuOpt, then QOCO, ConicXX; the CPU ones built by default at top level, OFF as
  a subproject so that CardilloCxx's export pulls in nothing), zero shift = convexified law, `ConicSettings` {tolerance,
  max_iterations, time_limit, verbose}, 0 = the solver's default; `converged` = the solver's success status (its own
  tolerances do not bound our error: Clarabel 4e-6 at native 1e-9 on the random test problem, SCS "solved" on slinky
  with error 1e3). Contacts with H_c = 0 are left out (r_c = 0), consistent with GS and the error measure.
  - Clarabel, SCS, QOCO, ConicXX: velocity form (`cone_program`), v from x, percussions = duals, λ = −z also for
    compliant rows (user: perfect rows have no primal π) (`solutionFromConeProgram`); form F
    dropped. No shift of the variable by the free velocity M⁻¹f (user, 2026-11-25): it helped the black-box interior
    point methods on net_wires 100 but hurt SCS and ConicXX with `ctol` on net_wires 1025, and it costs a solve with
    M that a solver should not need (status.md, "Accuracy of the conic solvers"). Contact rows scaled by σ_c = √ρ_c
    (`contactRho`, the weight of the error measure, passed to `coneProgram(pb, rho)`): s and z of a contact share
    units, the solver's complementarity measure is σ_c × the contact error (in the SOC metric); the central path and
    the solution are unchanged. A contact tolerance for ConicXX (`ctol`) is postponed. QOCO: equality rows (A, y) and
    cone rows (G, z) split; no time limit; static `qocostatic`. ConicXX pinned to bba8063 (its `main`), its LDLᵀ is
    C++ in its namespace (no symbol clash).
  - `dualProgram()` (user, 2026-12-02): the dual of any cone program as a cone program in y = (x, z),
    min ½xᵀPx + bᵀz s.t. Px + Aᵀz = −q (zero rows), z_K ∈ K* (rows −z_K + s = 0; the cones are self-dual, the zero
    rows' duals free); its variables are the primal x and dual z, so the solution is read from them. Clarabel, SCS,
    QOCO and ConicXX get either form through `ConicSettings::form` (`--form primal|dual`); results:
    `reports/ffclib_report/data/conic_bench*`. `reducedDualProgram(pb, cp)`: the dual without the copies π of the compliant multipliers
    (variables (v, λ, t), ½λᵀCλ in the objective), the former hand-built cuOpt form, as `ConicForm::ReducedDual`.
  - cuOpt: no cone type (a second-order cone is a quadratic constraint Σ s_i² − s_0² ≤ 0, s_0 ≥ 0) and no duals for
    problems with quadratic constraints, so the percussions must be variables: it gets one of the two dual forms by
    `ConicSettings::form`, `dualProgram(coneProgram(pb, ρ))` (the default) or `reducedDualProgram()` (user, 2026-12-03;
    the velocity form throws `std::invalid_argument`), mapped generically: zero rows as equalities, a slack per cone row,
    Q = P/2 (cuOpt's objective has no ½). Built and linked here, not run (no GPU).
  - SCS: shared `scsdir` with a version script exporting only `scs_*` (its vendored AMD/QDLDL clash with QOCO/ConicXX),
    serial, LAPACK if found. Clarabel: Rust core in cargo's release profile (RelWithDebInfo presented as Release).
  - With a conic solver the library is not installed: the CMake export cannot carry the solvers' targets yet.
  - Later question: should CardilloCxx use ffclib's conic solvers instead of its own wrappers?

## License and packaging (2026-11-20)

- Self-contained build (user): Eigen and HDF5 from an installation or a parent project, otherwise fetched
  (`cmake/Dependencies.cmake`). Fetched HDF5 is static and PIC, carried by the shared `libffclib`; installing a static
  ffclib with a fetched HDF5 is refused (its package would have to hand HDF5 on).
- Apache-2.0 (as fclib; chosen by Claude on the user's request), `LICENSE` + `NOTICE` (third-party licenses).
  ConicXX and CardilloCxx are GPL-3.0: binaries with `FFCLIB_WITH_CONICXX` are GPL combined works (fine for the user:
  ConicXX is only a test of the user's own solver).
- Top level: shared `libffclib` (`FFCLIB_SHARED`), Clarabel (its Rust static library), QOCO and ConicXX linked in
  with PIC, version script `cmake/ffclib_exports.map` exports only `ffclib::*`; `libscsdir` (shared, hides its
  AMD/QDLDL) installed next to it, RPATH `$ORIGIN`. Subproject/FetchContent: static, no tests/examples/install.
  Solver fetches use `EXCLUDE_FROM_ALL` from CMake 3.28 (no foreign install rules, no unused SCS libraries).
- Verified: install to a prefix + `find_package(ffclib)` consumer, FetchContent consumer with Clarabel and SCS.
