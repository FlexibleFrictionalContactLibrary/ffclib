#pragma once

#include <string>

#include <ffclib/solver/schur_gauss_seidel.hpp>

// The Schur-complement Gauss-Seidel solver on an NVIDIA GPU (CUDA, cuDSS), with the group sweeps of
// schur_gauss_seidel.hpp: Sweep::Colored, Relaxed or Jacobi. Its functions are built with FFCLIB_WITH_CUDA (defined
// for users of such a build); the header includes no CUDA headers and can be included by every build.
//
// The method is the CPU solver's, given by the same SchurGaussSeidelSettings (law, tolerances, relaxation, Nesterov's
// extrapolation with its restarts, the confirmation sweep, the group sweep and its parameters), with the projection as
// the only local solver (LocalSolver::ProjectSoc). The contacts are grouped and stored as on the CPU (coloring.hpp:
// colorContacts, groupLayout), so a GPU solve computes the CPU's iterates up to rounding (the sums run in another
// order, and the device may contract products into fused multiply-adds).
//
// Setup (GpuSetup):
// - Host (default): the CPU's factorization and Y (schur.hpp), copied to the device.
// - Device: K = [M, G; G^T, -C] is analyzed and factorized by cuDSS in the CPU's elimination order (schur.hpp:
//   factorOrder with settings.ordering; rows without compliance behind their velocities), without pivoting (1 x 1
//   pivots; checked by the inertia (nv, nb) and no perturbed pivots). q = w + H^T v_0 from one
//   solve, D^-1 from cuDSS's diagonal solve. Y = L^-1 P Hh by forward solves (cuDSS's forward permutation and forward
//   substitution, no diagonal and backward phase) on dense right-hand sides into which the contacts are packed:
//   contacts whose rows lie in different connected components of K share a column (L couples no two components, so
//   each contact's part is recovered exactly on the rows of its components); the packing is a coloring of the
//   contacts by their components (coloring.hpp), with at least as many colors as contacts on one component. Rows of
//   Y_c with max_i |y_ji| <= y_drop_tolerance * max_(j,i) |y_ji| are dropped (zeros of the exact Y that come out as
//   rounding noise in another summation order). Blocked contacts are rejected as on the CPU (schur.hpp). Slower than
//   Host on the benchmark problems (cuDSS's analysis; net_wires_002452 on an A100: 8.2 s against 4.0 s for the CPU
//   setup with one thread) and likely to be removed.
//
// Iteration. One CUDA stream, no host decision per sweep: a sweep is one kernel per group (a warp per contact:
// gather, projection, scatter on its exclusive rows), one per group with shared rows, runs of small groups merged into
// one single-block kernel with block barriers between them, then a one-thread control kernel that mirrors the CPU loop
// (stopping test, confirmation, Nesterov's restart, divergence) and writes the next action, and the kernels of that
// action (recompute t from r; extrapolate or reset the momentum). The shared rows of a group with kernels of its own
// are updated by a warp per contact adding its terms with atomicAdd (atomic_shared_rows, the default): balanced over
// the contacts where a few rows are shared by many of them, but the order of a row's terms, and so its rounding, varies
// from run to run. Without it, and in the single-block kernel, a warp per shared row adds them in the order of the
// contacts (the CPU's order, the same rounding in every run). Either way the iteration is the same. All kernels return
// at once after the control kernel has stopped the iteration. The host enqueues the sweeps in batches of
// check_interval (one CUDA graph per batch), reads the control state after each batch while the next one runs, and
// stops when it says done.
//
// Timings (GpuTimings): the parts of the solve measured with CUDA events on the solver stream (host parts with a steady
// clock). The context (CUDA context, stream, cuDSS handle) is created before the timer starts and is not part of
// Result::seconds; everything else is, as on the CPU. The status lists them.
namespace ffclib {

// Where the setup runs (above).
enum class GpuSetup { Device, Host };

struct GpuSettings {
    GpuSetup setup{GpuSetup::Host};
    int check_interval{10};          // sweeps per batch between two reads of the control state; >= 1
    bool cuda_graphs{true};          // launch each batch as one CUDA graph (fewer launch costs)
    bool atomic_shared_rows{true};   // groups with kernels of their own: shared rows by contact with atomicAdd (above)
    double y_drop_tolerance{1e-14};  // Device setup: relative threshold of the rows of Y_c (above); >= 0
    double y_chunk_bytes{0};         // Device setup: dense right-hand sides per forward solve; 0: a quarter of the free memory, at most 2 GB
    int device{0};
};

// Wall times (seconds) and sizes of a GPU solve.
struct GpuTimings {
    double context{0};        // CUDA context, stream, cuDSS handle (not part of Result::seconds)
    double upload{0};         // the problem (Device) or Y, D^-1, q, rho (Host) to the device
    double analysis{0};       // elimination order (host) and symbolic factorization of K (cuDSS; Host: Eigen)
    double factorization{0};  // numeric factorization of K
    double solve{0};          // Device: v_0 and q, D^-1, the internal ordering
    double packing{0};        // Device: components of K and packing colors (host)
    double forward{0};        // Device: packed right-hand sides and forward solves
    double extraction{0};     // Device: Y_c from the packed solves (drop, compaction, gather in contact order)
    double blocks{0};         // W_cc and rho (Host: all of Y on the CPU)
    double coloring{0};       // rows of Y to the host, coloring, group layout, transposed Y (host)
    double arrangement{0};    // the layout to the device, Y renumbered
    double power{0};          // power iteration for L_chi
    double sweeps{0};         // the iteration
    double waiting{0};        // host waits for the control state during the iteration (part of sweeps)
    double balance{0};        // the final (v, lambda)
    double download{0};       // the solution to the host
    long nnzY{0};             // nonzero rows of the Y_c (3 values each), summed over the contacts
    int packingColors{0}, components{0}, colors{0}, sharedRows{0};

    double setup() const { return upload + analysis + factorization + solve + packing + forward + extraction + blocks + coloring + arrangement + power; }
};

// True if a CUDA device is available.
bool gpuAvailable();

// As schurGaussSeidel(), on the device. Throws std::invalid_argument for invalid settings (also Sweep::Sequential and
// local solvers other than ProjectSoc), a guess that does not match, a K that cannot be factorized without pivoting, or
// a blocked contact; std::runtime_error if CUDA or cuDSS fail (also without a device). `timings`, if given, receives the timings.
Result schurGaussSeidelGpu(const Problem& pb, const SchurGaussSeidelSettings& settings, const GpuSettings& gpu = {}, const Solution* guess = nullptr, GpuTimings* timings = nullptr);

// The timings as "name value" lines (seconds; sizes as counts), for scripts.
std::string timingReport(const GpuTimings& timings);

}  // namespace ffclib
