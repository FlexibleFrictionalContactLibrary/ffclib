# ffclib — Flexible Frictional Contact Library

fclib's global frictional contact problem, extended by **compliant bilateral constraints**: one time step of a
multibody or finite element system with frictional contacts, in velocities and percussions (impulses over the step).

```
M v = f + H r + G λ                    balance                       (momentum)
Gᵀ v + b + C λ = 0                     bilateral rows                (velocity)
u = Hᵀ v + w                           contact velocities            (velocity)
K*_μc ∋ û_c ⊥ r_c ∈ K_μc               contact law, each contact c
```

| symbol | size | meaning |
|---|---|---|
| v | nv | the velocities at the end of the step (unknown) |
| M | nv × nv | the mass matrix, symmetric positive definite |
| f | nv | the momentum without contact and bilateral percussions (e.g. M v_start + h × applied forces) |
| r | 3 nc | the contact percussions (unknown), r_c = (r_N, r_T1, r_T2) in the contact's local frame (normal, two tangents) |
| H | nv × 3 nc | the contact force directions; Hᵀ maps v to the contacts' relative velocities |
| w | 3 nc | the contact velocities' constant part, u = Hᵀv + w |
| λ | nb | the bilateral percussions (unknown) |
| G | nv × nb | the bilateral force directions |
| b | nb | the constant part of the bilateral rows |
| C | nb × nb | the rows' compliance, symmetric positive semidefinite; C = 0: perfect rows (plain fclib) |
| μ | nc | the friction coefficients (μ_c = 0: frictionless) |

Per contact c (local frame: normal N, tangents T1, T2) the contact quantities are blocks of three,
r = (r_1, …, r_nc), r_c = (r_c,N, r_c,T1, r_c,T2) ∈ ℝ³ (likewise u_c, w_c), and H = (H_1, …, H_nc) with
H_c ∈ ℝ^(nv×3) the contact's three force directions, so H r = Σ_c H_c r_c and u_c = H_cᵀ v + w_c.

Contact law. The friction cone of contact c and its dual are

```
K_μ  = { x = (x_N, x_T1, x_T2) ∈ ℝ³ : ‖x_T‖ ≤ μ x_N, x_T = (x_T1, x_T2) }     (percussions)
K*_μ = { y = (y_N, y_T1, y_T2) ∈ ℝ³ : μ ‖y_T‖ ≤ y_N, y_T = (y_T1, y_T2) }     (velocities)
```

and `K* ∋ û ⊥ r ∈ K` means r ∈ K_μ, û ∈ K*_μ and ûᵀr = 0 (complementarity). With De Saxcé's shift
û_c = u_c + (μ_c ‖u_T,c‖, 0, 0) this is **Coulomb's law**: no contact force when the contact separates (u_N > 0),
sticking (u = 0) with any r in the cone, or sliding (u_N = 0) with r on the cone's boundary opposite to u_T. Without
the shift (û_c = u_c), the **convexified law** (associated friction): the same cone conditions, but a sliding contact
also separates, u_N = μ‖u_T‖. It is the optimality condition of a convex cone program and is what the conic solvers
solve; Coulomb's law is not convex.

The C++ library reads and writes such problems in fclib's HDF5 layout plus the matrix `C` (`FORMAT.md`) and
evaluates the errors of a candidate solution. The problems themselves are in the separate
repository [ffclib-library](https://github.com/FlexibleFrictionalContactLibrary/ffclib-library) (Git LFS), as
fclib keeps its collection in fclib-library.

**Status:** being refactored. Done: file format, reading and writing, error measures, solvers (Schur-complement
Gauss–Seidel, the default; naive Gauss–Seidel/SOR; Clarabel, SCS, QOCO, ConicXX and cuOpt for the convexified law),
`examples/solve.cpp`. `extras/` holds the previous benchmark,
untouched and not built.

## Library

| file | content |
|---|---|
| `src/ffclib/problem.hpp` | `Problem` (M, H, G, C, f, w, b, μ), `Solution` (v, r, λ), `check()`, `MassInverse` |
| `src/ffclib/io.hpp` | `read()`, `write()` of a `Record`: problem, fclib's info strings, solution, guesses |
| `src/ffclib/error.hpp` | `errors()`: balance, bilateral rows, contacts with Coulomb's and the convexified law |
| `src/ffclib/cone.hpp` | projection onto the friction cone |
| `src/ffclib/schur.hpp` | `SchurComplement`: LDLᵀ of K = [M, G; Gᵀ, −C], contact blocks of the effective Delassus matrix (error measure, Schur Gauss–Seidel) |
| `src/ffclib/ordering.hpp` | fill-reducing orderings of K: nested dissection (default, keeps the elimination tree low), AMD, METIS (optional) |
| `src/ffclib/coloring.hpp` | `colorContacts()`: greedy coloring of the contacts by their rows of Y (exact, or ignoring rows shared by many contacts), `groupLayout()`: the contacts and rows of each group for the parallel sweeps |
| `src/ffclib/solver/solver.hpp` | what all solvers share: `Law` (Coulomb or convexified), `Result` |
| `src/ffclib/solver/schur_gauss_seidel.hpp` | `schurGaussSeidel()`, **the default solver**: Gauss–Seidel on the contacts (local solvers: one projection onto the friction cone, Alart and Curnier's projections, or the exact local solution), bilateral rows eliminated exactly through an LDLᵀ of K, Nesterov's extrapolation; sequential, colored, relaxed or Jacobi sweep (contacts of a group in parallel, OpenMP) |
| `src/ffclib/solver/gpu/schur_gauss_seidel_gpu.hpp` | `schurGaussSeidelGpu()`: the same solver on an NVIDIA GPU (cuDSS, CUDA kernels), with a timing report; behind `FFCLIB_WITH_CUDA` |
| `src/ffclib/solver/gauss_seidel.hpp` | `gaussSeidel()`: naive projected Gauss–Seidel / SOR on the global problem (contacts and bilateral rows) |
| `src/ffclib/solver/local.hpp` | `solveLocal()`: one contact's 3×3 problem (both laws) in closed form up to a quartic root |
| `src/ffclib/solver/conic/cone_program.hpp` | the convexified problem as a cone program (`coneProgram()`), the dual of any cone program (`dualProgram()`), the reduced dual (`reducedDualProgram()`), `ConicSettings` |
| `src/ffclib/solver/conic/clarabel.hpp`, `scs.hpp`, `qoco.hpp`, `conicxx.hpp`, `cuopt.hpp` | `clarabel()`, `scs()`, `qoco()`, `conicxx()` (CPU), `cuopt()` (GPU), each behind `FFCLIB_WITH_<NAME>` |

```cpp
#include <ffclib/io.hpp>
#include <ffclib/solver/conic/clarabel.hpp>
#include <ffclib/solver/schur_gauss_seidel.hpp>

const ffclib::Record rec = ffclib::read("slinky_000500.hdf5");   // plain fclib files work too (C = 0)
ffclib::SchurGaussSeidelSettings settings;                       // Coulomb's law, atol 1e-6, rtol 0
const ffclib::Result res = ffclib::schurGaussSeidel(rec.problem, settings, &rec.guesses.front());
// res.solution (v, r, lambda), res.converged, res.status, res.iterations, res.seconds, res.errors.{balance, bilateral, coulomb, convexified}
const ffclib::Result conic = ffclib::clarabel(rec.problem);      // the convexified law, Clarabel's defaults
const ffclib::Errors e = ffclib::errors(rec.problem, *rec.solution);  // of any candidate (v, r, lambda)
```

`examples/solve.cpp` is this as a program: `build/ffclib_solve FILE [--solver NAME] [--atol A] [--rtol R] ...`
(default solver `schur-gauss-seidel-project-soc`); `ffclib_solve --help` lists the options and the solvers of the build.

**Solvers.** Each returns a `Result` with the errors of its solution and takes an absolute and a relative
tolerance, `atol` and `rtol`. The Gauss–Seidel solvers solve either law (Coulomb's law with the shift taken from the
current velocity in every update; no outer fixed point is needed) and stop when every update of a sweep met them: the
natural map of the projection step (its increment divided by the step), normal and tangential parts separately,
against atol + rtol × the relative contact velocity, as CardilloCxx's projection solvers. The conic solvers solve the
convexified law and pass `atol`, `rtol` to their own stopping tests, which do not bound the error (`ConicSettings`,
0: the solver's default). Clarabel, SCS, QOCO and ConicXX get either the cone program in the velocity form (v the
variables, the percussions the duals of the cone rows, `coneProgram()`) or its dual cone program (v and the
percussions the variables, `dualProgram()`, built generically from any cone program) or the dual without the copies
π = λ of the compliant multipliers (`reducedDualProgram()`), chosen by `ConicSettings::form`
(`--form primal|dual|reduced-dual`). cuOpt gets one of the two dual forms, the dual (its default) or the reduced dual:
it has no cone type (a second-order cone is a quadratic constraint for it) and returns no duals for problems with
quadratic constraints, so the percussions must be variables; the velocity form throws (`cuopt.hpp`).

**Parallel sweeps.** `SchurGaussSeidelSettings::sweep` (`--sweep`, `--threads N`) chooses how the contacts are
visited. The contacts are split into groups; the groups are visited one after another, the contacts of a group in
parallel (OpenMP), all reading the same t on the rows of Y they share with other contacts of the group.

| sweep | groups | iterates |
|---|---|---|
| `sequential` (default) | one contact each | Gauss–Seidel |
| `colored` | colors: no two contacts of a color share a row of Y | the sequential sweep in color order, bit for bit |
| `relaxed` | colors ignoring the rows of Y shared by more than `interface_multiplicity` (64) contacts | Gauss–Seidel between groups, Jacobi on the shared rows inside a group |
| `jacobi` | all contacts in one group | projected Jacobi |

A group whose contacts share rows takes the step ω_χ = min(ω, `step_bound` / L_χ), L_χ the largest eigenvalue of the
group's block of W scaled by ρ (power iteration in the setup); with ω_χ L_χ < 2 a sweep lowers the objective of the
convexified law, and Nesterov's extrapolation needs ω_χ L_χ ≤ 1 (`step_bound` = 1). `colored` pays off when the
contacts are spread over many bodies (domino_000518: 28 colors of up to 12 303 contacts); on one rod every contact
shares the rows near the root of the elimination tree, the exact coloring has one contact per color, and `relaxed`
gives few large groups (slinky_000950: 73 colors, L_χ ≤ 3.6, as many sweeps as sequential). `jacobi` has L_χ ≈ 50 on
these problems and converges much more slowly. The status gives the groups, the shared rows, L_χ and the wall times
of setup (analysis, factorization, contact blocks, coloring, power iteration), sweeps and balance.

**GPU** (`FFCLIB_WITH_CUDA`, `--solver schur-gauss-seidel-gpu`): factorization and Y on the CPU, copied to the device,
one warp per contact, the control of the iteration (stopping test, confirmation sweep,
Nesterov's restart) in a kernel, `check_interval` sweeps per CUDA graph. Sweeps `colored` (default), `relaxed`,
`jacobi`; the iterates agree with the CPU solver to rounding. `--gpu-setup device` builds factorization and Y with cuDSS and packed forward
substitutions on the device instead (much slower on the benchmark problems, likely to be removed),
`--timings` prints the time of every phase (context, upload, analysis, factorization, forward solves, extraction,
contact blocks, coloring, power iteration, sweeps, balance, download).

**Errors** (`error.hpp`) of a candidate (v, r, λ), one per condition of the problem, each at the candidate itself:

```
balance      ‖M v − (f + H r + G λ)‖∞                           momentum
bilateral    ‖Gᵀv + b + Cλ‖∞                                    velocity
contacts     max_c ‖r_c − proj_K_μc(r_c − ρ_c û_c)‖₂ / ρ_c      velocity
             Coulomb's law: û_c = u_c + (μ_c ‖u_T,c‖, 0, 0)     convexified law: û_c = u_c
```

proj_K_μc is the Euclidean projection onto contact c's friction cone (`cone.hpp`). The contact error is the natural map
of the law: it vanishes exactly where the law holds, and divided by ρ_c it is a velocity. The weight is
ρ_c = 1 / (largest eigenvalue of W_cc), with the contact's **effective Delassus block**

```
W_cc = H_cᵀ M⁻¹ H_c − H_cᵀ M⁻¹ G S⁻¹ Gᵀ M⁻¹ H_c,     S = Gᵀ M⁻¹ G + C
```

the contact's free mobility minus what the bilateral rows take away; S is the Schur complement of M in the KKT matrix
K = [M, G; Gᵀ, −C] of the balance and the bilateral rows. S is invertible for compliant and for perfect rows (C = 0)
as long as the perfect rows are not redundant; without bilateral rows W_cc = H_cᵀ M⁻¹ H_c. By the block inverse of K,
the bracket M⁻¹ − M⁻¹ G S⁻¹ Gᵀ M⁻¹ is (K⁻¹)_vv, the top left nv × nv block of K⁻¹ (its velocity rows and columns), so

```
W_cc = H_cᵀ (K⁻¹)_vv H_c = Ĥ_cᵀ K⁻¹ Ĥ_c,     Ĥ_c = [H_c; 0] ∈ ℝ^((nv+nb)×3),
```

which is how the code evaluates it: `contactRho()` factorizes K once (LDLᵀ, `schur.hpp`) and forms neither M⁻¹ nor S.
The LDLᵀ uses 1×1 pivots in a fill-reducing ordering in which every perfect row follows its velocities; then it exists
whenever the perfect rows are not redundant (`schur.hpp`).
A contact that the perfect rows **block** (its two sides joined rigidly: W_cc = 0, so its percussion is not
determined) is reported as an error, `std::invalid_argument` with the hint that the problem is possibly ill-posed: the
test is λ_max(W_cc) < √ε λ_max(H_cᵀ diag(M)⁻¹ H_c), i.e. W_cc against the mobility of the contact without bilateral
rows, with M replaced by its diagonal (sparse and cheap; equal to M for a diagonal M). Contacts with H_c = 0 are
skipped. The solvers compute ρ outside their timing, as part of the error, not of the solve.

Every solver returns its own v (the conic solvers their velocity variable in either form, Gauss–Seidel
M⁻¹(f + Hr + Gλ), the Schur Gauss–Seidel v from K and r); the percussions are the duals of the cone rows (in the dual
program and in the Gauss–Seidel solvers: variables).

**Contact scaling of the cone programs.** The cone program scales the rows of contact c by σ_c = √ρ_c (and the
tangential rows by μ_c, which maps K_μ to the unit second-order cone): the slack is s_c = σ_c S_c u_c and the dual
z_c = S_c⁻¹ r_c / σ_c, S_c = diag(1, μ_c, μ_c). Any row factor a leaves the product s_cᵀz_c = u_cᵀr_c (an energy)
unchanged and turns the natural map of the pair into ‖z_c − proj(z_c − s_c)‖ = ‖r − proj(r − a² u)‖ / a (exactly for
μ_c = 1, in the cone's metric otherwise). Only a = √ρ_c puts ffclib's weight ρ_c inside the projection, and only then
do s_c and z_c have the same units (√energy); a = 1 would subtract a velocity from a percussion, a = ρ_c would weight
with ρ_c². The scale changes neither the solution nor an interior point method's central path (the Nesterov–Todd
scaling absorbs positive factors per cone), only the units in which the solvers' stopping tests see the contacts.

**Conic tolerances and these errors.** The conic solvers stop on the residuals of their KKT conditions, scaled by the
largest data and iterates (‖f‖, ‖v‖, the percussions; QOCO's gap relative to the objective ½vᵀMv − fᵀv). The errors
above are these residuals unscaled: the stationarity is the balance, the zero rows are the bilateral rows, cone
membership and complementarity the contacts. An interior point method stops with r_c·u_c ≈ gap/nc at every contact,
so the contact error ≈ √(gap/(nc ρ_c)) falls only with the square root of the gap.

## File format

An ffclib file is fclib's HDF5 file of a global problem plus the optional compliance `/fclib_global/C`; `FORMAT.md`
documents every dataset. In short:

```
/fclib_global/spacedim                          int: 3
/fclib_global/M  H  G  C                        matrix groups: M (nv × nv), H (nv × 3nc), G (nv × nb), C (nb × nb)
/fclib_global/vectors/f  w  mu  b               f (nv), w (3nc), μ (nc), b (nb)
/fclib_global/info/title  description  math_info
/solution/v  l  u  r                            v (nv), λ (nb), u = Hᵀv + w (3nc), r (3nc)
/guesses/number_of_guesses, /guesses/1, …       each as /solution
```

λ is stored as **`l`**: that is fclib's name (`struct fclib_solution`), and fclib's reader requires it whenever G
exists. In C++ it is `Solution::lambda`.

**Sparse matrices.** A matrix is a group of the fields of CSparse's `struct cs`, which fclib writes one dataset per
field. `nz` selects the storage; indices are 0-based, 32-bit ints:

| dataset | compressed columns, CSC (`nz = −1`) | compressed rows, CSR (`nz = −2`) | triplets, COO (`nz ≥ 0`) |
|---|---|---|---|
| `m`, `n` | rows, columns | rows, columns | rows, columns |
| `nz` | −1 | −2 | number of triplets |
| `nzmax` | length of `i`, `x` (≥ `p[n]`) | length of `i`, `x` (≥ `p[m]`) | capacity (≥ `nz`) |
| `p` | column pointers, n + 1 | row pointers, m + 1 | column index of each entry, nz |
| `i` | row index of each entry | column index of each entry | row index of each entry, nz |
| `x` | values | values | values, nz |

In CSC the entries of column j are k = `p[j]`, …, `p[j+1] − 1`, at row `i[k]` with value `x[k]`; CSR is the same with
rows and columns exchanged (the CSC arrays of Aᵀ). CSC and triplets are CSparse's forms; CSR is fclib's addition.
For example

```
    ⎡1 0 4 0⎤
A = ⎢0 2 0 0⎥   CSC: nz = −1, p = [0 2 3 5 6],  i = [0 2 1 0 2 2], x = [1 3 2 4 5 6]
    ⎣3 0 5 6⎦   CSR: nz = −2, p = [0 2 3 6],    i = [0 2 1 0 2 3], x = [1 4 2 3 5 6]
                COO: nz = 6,  p = [0 0 1 2 2 3], i = [0 2 1 0 2 2], x = [1 3 2 4 5 6]   (nzmax = 6 in all three)
```

ffclib writes CSC (sorted, no duplicates, `nzmax = p[n]`) and reads all three (duplicates summed). For triplets it
follows CSparse (row `i`, column `p`); the comment in fclib's `struct fclib_matrix` says the opposite (`FORMAT.md`).

## Build and install

Needs a C++17 compiler, CMake ≥ 3.21 (≥ 3.28 keeps the dependencies' own install rules out) and, for Clarabel,
Rust/cargo. Eigen 5 and HDF5 (C; the tests also need its high-level library) are taken from an installation or
a parent project, otherwise fetched: Eigen 5.0.1, and HDF5 1.14.6 with zlib 1.3.1 built as static libraries that
the shared `libffclib` carries (no system HDF5 or zlib needed). Installing a static ffclib needs an installed HDF5.
A different HDF5 installation: `-DHDF5_ROOT=<prefix>`.

```bash
cmake -S . -B build -DFFCLIB_WITH_CLARABEL=ON -DFFCLIB_WITH_SCS=ON -DFFCLIB_WITH_QOCO=ON -DFFCLIB_WITH_CONICXX=ON
cmake --build build -j
ctest --test-dir build              # test_io (incl. compatibility with fclib, fetched), test_error, test_ordering, test_coloring, test_gauss_seidel, test_schur_gauss_seidel, test_local, test_conic (+ test_schur_gauss_seidel_gpu)
cmake --install build --prefix <prefix>
```

Conic solvers (all OFF by default): `-DFFCLIB_WITH_CLARABEL=ON` (needs Rust/cargo), `-DFFCLIB_WITH_SCS=ON`,
`-DFFCLIB_WITH_QOCO=ON`, `-DFFCLIB_WITH_CONICXX=ON` (fetched; a local checkout: `-DFETCHCONTENT_SOURCE_DIR_<NAME>=<dir>`),
`-DFFCLIB_WITH_CUOPT=ON -DCUOPT_ROOT=<venv or conda prefix>` (cuOpt ≥ 26.10.1, e.g. pip `libcuopt-mathopt-cu12`; solves
only with an NVIDIA GPU). A top-level build makes the shared `libffclib`, which carries Clarabel, QOCO and ConicXX
and exports only `ffclib::` symbols; SCS's `libscsdir` is installed next to it. The built solvers are visible to
users as the compile definitions `FFCLIB_WITH_<NAME>`.

**OpenMP** (`FFCLIB_WITH_OPENMP`, default ON; needs a compiler with OpenMP): threads for the parallel sweeps. With
`-DFFCLIB_WITH_OPENMP=OFF` ffclib builds without it and runs everything in one thread, with the same results.

**CUDA** (optional, `-DFFCLIB_WITH_CUDA=ON`): the GPU solver. Needs the CUDA toolkit ≥ 12.4 and cuDSS ≥ 0.6 (pip
`nvidia-cudss-cu12`, conda `libcudss`, or NVIDIA's archive; another prefix: `-DCUDSS_ROOT=<prefix>`); architectures
`-DCMAKE_CUDA_ARCHITECTURES` (default 80;90). `test_schur_gauss_seidel_gpu` is skipped without a GPU.

```bash
cmake -S . -B build-cuda -DFFCLIB_WITH_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCUDSS_ROOT=<prefix>
```

**METIS** (optional, `-DFFCLIB_WITH_METIS=ON`): the ordering `Ordering::METIS` (`--ordering metis`). ffclib's own
nested dissection orders the current problems as well as METIS, so it is not needed. An installed METIS 5 is used
if CMake finds `metis.h` and the library (another prefix: `-DCMAKE_PREFIX_PATH=<prefix>`); otherwise METIS 5.2.1 and
GKlib are fetched and compiled into ffclib. Installing it:

```bash
sudo apt install libmetis-dev        # Debian, Ubuntu
sudo dnf install metis-devel         # Fedora, RHEL (EPEL)
sudo pacman -S metis                 # Arch
brew install metis                   # macOS
conda install -c conda-forge metis   # conda, any platform (then -DCMAKE_PREFIX_PATH=$CONDA_PREFIX)
```

Debian and Ubuntu package METIS 5.1.0 with 32-bit indices (`libmetis5` alone has no header); ffclib works with 32- and
64-bit indices.

**Installed:**

```cmake
find_package(ffclib 0.1 REQUIRED)            # CMAKE_PREFIX_PATH=<prefix>
target_link_libraries(app PRIVATE ffclib::ffclib)
```

**FetchContent** (ffclib is then a static library without tests and examples; solvers as above):

```cmake
include(FetchContent)
set(FFCLIB_WITH_CLARABEL ON)                 # optional solvers
FetchContent_Declare(ffclib GIT_REPOSITORY https://github.com/FlexibleFrictionalContactLibrary/ffclib.git GIT_TAG main)
FetchContent_MakeAvailable(ffclib)
target_link_libraries(app PRIVATE ffclib::ffclib)
```

## License

Apache License 2.0 (`LICENSE`), as fclib. The optional solvers keep their licenses (`NOTICE`): Clarabel and cuOpt
Apache 2.0, SCS MIT, QOCO BSD 3-Clause, **ConicXX GNU GPL v3.0** — binaries built with `FFCLIB_WITH_CONICXX` are a
combined work under the GPL v3.0.
