#pragma once

#include <cuda_runtime.h>

// The kernels of the GPU solver (kernels.cu) and their launchers, for the host driver (schur_gauss_seidel_gpu.cpp).
// Views are plain structs of device pointers, passed by value. All contact arrays are in the group order of the
// layout (coloring.hpp: GroupLayout), rows of t in the order of the factorization.
namespace ffclib::gpu {

// The contact blocks in their layout (GroupLayout), D^-1, q, mu, rho, the groups and the transposed Y (for each row of
// t its positions and contacts, contacts ascending).
struct BlocksView {
    int nc{0}, n{0};
    const int* offset{nullptr};  // nc + 1
    const int* split{nullptr};   // nc
    const int* row{nullptr};     // per position
    const double* y{nullptr};    // per position: 3 values (row j of Y_c)
    const double* inverseD{nullptr};
    const double* q{nullptr};
    const double* mu{nullptr};
    const double* rho{nullptr};
    const int* groupStart{nullptr};   // groups + 1
    const int* sharedStart{nullptr};  // groups + 1
    const double* omega{nullptr};     // groups
    const int* sharedRow{nullptr};
    const int* sharedEntryStart{nullptr};
    const int* sharedPosition{nullptr};
    const int* sharedContact{nullptr};
    const int* rowStart{nullptr};  // n + 1, transposed Y
    const int* rowPosition{nullptr};
    const int* rowContact{nullptr};
};

// The state of the iteration: r and t, the changes of r within a group (shared rows), and Nesterov's x_k of r and t.
struct StateView {
    double* r{nullptr};
    double* t{nullptr};
    double* dr{nullptr};
    double* rPrevious{nullptr};
    double* tPrevious{nullptr};
};

// The method's constants.
struct Method {
    bool coulomb{true};
    bool nesterov{true};
    double relaxation{1}, atol{0}, rtol{0};
    double errorGrowth{0};       // Nesterov::kErrorGrowth
    double divergenceGrowth{0};  // kDivergenceGrowth (solver.hpp)
    int maxSweeps{0};
};

// Actions the control kernel requests after a sweep (bits).
constexpr int kRefresh = 1;      // t from r
constexpr int kReset = 2;        // drop the momentum: x_k = the state
constexpr int kExtrapolate = 4;  // y = x + beta (x - x_k), x_k = x

enum Status { kRunning = 0, kConverged = 1, kDiverged = 2, kSweepLimit = 3 };

// The device state of the loop of schurGaussSeidel() (written only by the control kernel).
struct Control {
    int iterations{0};
    int fresh{1}, freshAtStart{1};
    int done{0}, status{kRunning};
    int action{0};
    int extrapolated{0};
    double a{1}, beta{0}, errorBefore{0};  // errorBefore: +inf at the start (set by the host)
    double errorFirst{0};                  // the absolute error of the first sweep
};

// The sums of a sweep: the largest excess of an error over its tolerance (0: converged) and the largest absolute error
// (bit patterns of nonnegative doubles, whose order is that of the values; a NaN is larger than all), the restart
// test's direction, whether r changed.
struct Accumulator {
    unsigned long long excess{0}, absolute{0};
    double direction{0};
    int changed{0};
};

// One group's contact visits (a warp per contact) and, if it has shared rows, their update: a warp per row, the terms
// in the order of the contacts; or with atomicShared a warp per contact, atomicAdd on the rows.
void launchGroup(const BlocksView& b, const StateView& s, const Method& m, const Control* control, Accumulator* acc, int begin, int end, int sharedBegin, int sharedEnd, double omega,
                 bool atomicShared, cudaStream_t stream);
// The groups firstGroup, ..., lastGroup - 1 in one block, block barriers between the phases.
void launchTail(const BlocksView& b, const StateView& s, const Method& m, const Control* control, Accumulator* acc, int firstGroup, int lastGroup, cudaStream_t stream);
void launchControl(const Method& m, Control* control, Accumulator* acc, cudaStream_t stream);
// t = D^-1 Y r if `force` or the control requests it.
void launchRefresh(const BlocksView& b, const StateView& s, const Control* control, bool force, cudaStream_t stream);
// The momentum action of the control (reset or extrapolation) on r (3 nc) and t (n).
void launchNesterov(const StateView& s, int n3, int n, const Control* control, cudaStream_t stream);

// Power iteration on group [begin, end) with shared rows [sharedBegin, sharedEnd): x = D^-1 Y_chi P^1/2 z (s: the scaled
// z, x zero on entry), w = P^1/2 Y_chi^T x, sums[0] += z^T w, sums[1] += w^T w, x cleared; then z = w / ||w||.
void launchPowerStep(const BlocksView& b, int begin, int end, int sharedBegin, int sharedEnd, const double* z, double* s, double* x, double* w, double* sums, cudaStream_t stream);
void launchNormalize(double* z, const double* w, int begin3, int size3, const double* sums, cudaStream_t stream);

// Setup (GpuSetup::Device).
// q = w + H^T v (H by its compressed columns, 3 nc columns).
void launchQ(const int* colStart, const int* rowIndex, const double* value, int columns, const double* v, const double* w, double* q, cudaStream_t stream);
// The packed right-hand sides: for the contacts c = contacts[k], k < count, column 3 slot[k] + i of B (n rows) receives
// column 3 c + i of H.
void launchPackRhs(const int* colStart, const int* rowIndex, const double* value, const int* contacts, const int* slot, int count, double* B, int n, cudaStream_t stream);
// Y_c of c = contacts[k] from the forward solves X (n rows, columns 3 slot[k] + i): the rows of the contact's components
// (contactComponentStart, contactComponents; componentStart, componentRows: internal rows, ascending), kept if
// max_i |y_ji| > drop * max over the contact. Count: rowCount[k]. Fill: rows and values (3 per row) from base[k] on.
void launchExtractCount(const double* X, int n, const int* contacts, const int* slot, int count, const int* contactComponentStart, const int* contactComponents, const int* componentStart,
                        const int* componentRows, double drop, int* rowCount, cudaStream_t stream);
void launchExtractFill(const double* X, int n, const int* contacts, const int* slot, int count, const int* contactComponentStart, const int* contactComponents, const int* componentStart,
                       const int* componentRows, double drop, const int* base, int* rows, double* values, cudaStream_t stream);
// Copies contact contacts[k]'s rows and values from (from + base[k]) to (offset[c]) of the final arrays.
void launchGatherY(const int* contacts, int count, const int* base, const int* fromRows, const double* fromValues, const int* offset, int* rows, double* values, cudaStream_t stream);
// rho_c = 1 / lambda_max(W_cc), W_cc = Y_c^T D^-1 Y_c (0 if not positive).
void launchRho(const int* offset, const int* row, const double* y, const double* inverseD, int nc, double* rho, cudaStream_t stream);
// out[k] = in[source[k]] for k < count, `width` values per entry.
void launchGatherValues(const double* in, const int* source, int count, int width, double* out, cudaStream_t stream);
// out = [f + H r; -b] with H by its compressed rows (nv rows).
void launchBalanceRhs(const int* rowStart, const int* colIndex, const double* value, int nv, int nb, const double* f, const double* b, const double* r, double* out, cudaStream_t stream);

}  // namespace ffclib::gpu
