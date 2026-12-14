#include <ffclib/solver/gpu/kernels.cuh>

#include <algorithm>
#include <cstddef>

#include <ffclib/solver/gpu/contact_math.hpp>
#include <ffclib/solver/gpu/cuda_util.hpp>

namespace ffclib::gpu {

namespace {

constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kWarp = 32;
constexpr int threadsPerBlock = 256;       // 8 warps: a contact or a row per warp
constexpr int tailThreadsPerBlock = 1024;  // the single block of the tail kernel
constexpr int kMaxBlocks = 4096;           // grid-stride loops beyond

int blocksFor(long long items, int itemsPerBlock) {
    return static_cast<int>(std::max<long long>(1, std::min<long long>((items + itemsPerBlock - 1) / itemsPerBlock, kMaxBlocks)));
}

__device__ int laneIndex() {
    return threadIdx.x & (kWarp - 1);
}
__device__ int globalWarp() {
    return static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / kWarp);
}
__device__ int warpCount() {
    return static_cast<int>(gridDim.x * blockDim.x / kWarp);
}

__device__ double nanMax(double a, double b) {
    return isnan(a) || isnan(b) ? nan("") : fmax(a, b);
}

__device__ double warpSum(double v) {
    for (int offset = kWarp / 2; offset > 0; offset /= 2) v += __shfl_xor_sync(kFullMask, v, offset);
    return __shfl_sync(kFullMask, v, 0);  // every lane the same value (lane 0's order of the sums)
}
__device__ Vec3 warpSum(Vec3 v) {
    return {warpSum(v.x), warpSum(v.y), warpSum(v.z)};
}
__device__ double warpMax(double v) {
    for (int offset = kWarp / 2; offset > 0; offset /= 2) v = fmax(v, __shfl_xor_sync(kFullMask, v, offset));
    return v;
}

__device__ Vec3 load3(const double* x, long long i) {
    return {x[3 * i], x[3 * i + 1], x[3 * i + 2]};
}
__device__ void store3(double* x, long long i, Vec3 v) {
    x[3 * i] = v.x;
    x[3 * i + 1] = v.y;
    x[3 * i + 2] = v.z;
}

// The sums of one thread (lane 0 of the warps that visit contacts), merged per block and then into the Accumulator.
struct Local {
    double excess{0}, absolute{0}, direction{0};
    int changed{0};

    __device__ void addContact(Vec3 d, Vec3 u, double atol, double rtol) {
        add(fabs(d.x), fabs(u.x), atol, rtol);
        add(tangentialNorm(d.y, d.z), tangentialNorm(u.y, u.z), atol, rtol);
    }
    __device__ void add(double error, double scale, double atol, double rtol) {
        excess = nanMax(excess, error - (atol + rtol * scale));
        absolute = nanMax(absolute, error);
    }
};

__device__ unsigned long long bits(double x) {
    return static_cast<unsigned long long>(__double_as_longlong(x));
}

// Merges the Local of lane 0 of every warp of the block into acc (one atomic each per block). All threads call it.
__device__ void blockReduce(const Local& local, Accumulator* acc) {
    __shared__ double excess[32], absolute[32], direction[32];
    __shared__ int changed[32];
    const int warp = threadIdx.x / kWarp;
    if (laneIndex() == 0) {
        excess[warp] = local.excess;
        absolute[warp] = local.absolute;
        direction[warp] = local.direction;
        changed[warp] = local.changed;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    Local sum;
    for (int k = 0; k < static_cast<int>(blockDim.x / kWarp); ++k) {
        sum.excess = nanMax(sum.excess, excess[k]);
        sum.absolute = nanMax(sum.absolute, absolute[k]);
        sum.direction += direction[k];
        sum.changed |= changed[k];
    }
    atomicMax(&acc->excess, bits(sum.excess));
    atomicMax(&acc->absolute, bits(sum.absolute));
    if (sum.direction != 0) atomicAdd(&acc->direction, sum.direction);
    if (sum.changed) atomicOr(&acc->changed, 1);
}

// One contact visit by a warp (all lanes call it with the same c): gather, projection step, scatter on the exclusive
// rows, the change into dr (storeDr). Lane 0 keeps the sums.
__device__ void visitContact(const BlocksView& b, const StateView& s, const Method& m, double omega, int c, bool storeDr, Local& local) {
    const int lane = laneIndex();
    if (b.rho[c] == 0) {
        if (storeDr && lane < 3) s.dr[3 * c + lane] = 0;
        return;
    }
    const int begin = b.offset[c], split = b.split[c], end = b.offset[c + 1];
    Vec3 gathered;
    for (int p = begin + lane; p < end; p += kWarp) gathered = gathered + s.t[b.row[p]] * load3(b.y, p);
    const Vec3 u = load3(b.q, c) + warpSum(gathered);
    const Vec3 r0 = load3(s.r, c);
    const ContactStep step = projectionStep(m.coulomb, b.mu[c], b.rho[c], m.relaxation, omega, r0, u);
    const Vec3 change = step.r - r0;
    if (lane == 0) {
        local.addContact(step.naturalMap, u, m.atol, m.rtol);
        if (s.rPrevious) local.direction += dot(r0 - step.r, step.r - load3(s.rPrevious, c));
        if (storeDr) store3(s.dr, c, change);
    }
    if (isZero(change)) return;
    for (int p = begin + lane; p < split; p += kWarp) {
        const int j = b.row[p];
        s.t[j] += b.inverseD[j] * dot(load3(b.y, p), change);
    }
    if (lane == 0) {
        store3(s.r, c, step.r);
        local.changed = 1;
    }
}

// Shared row i by a warp: out_j += s sum_e y_e^T in_c, s = D^-1_jj or 1.
__device__ void sharedRow(const BlocksView& b, int i, const double* in, double* out, bool withInverseD) {
    double sum = 0;
    for (int e = b.sharedEntryStart[i] + laneIndex(); e < b.sharedEntryStart[i + 1]; e += kWarp) sum += dot(load3(b.y, b.sharedPosition[e]), load3(in, b.sharedContact[e]));
    sum = warpSum(sum);
    if (laneIndex() == 0) {
        const int j = b.sharedRow[i];
        out[j] += withInverseD ? b.inverseD[j] * sum : sum;
    }
}

__global__ void __launch_bounds__(threadsPerBlock) groupContactsKernel(BlocksView b, StateView s, Method m, const Control* control, Accumulator* acc, int begin, int end, double omega, bool storeDr) {
    if (control->done) return;
    Local local;
    for (int c = begin + globalWarp(); c < end; c += warpCount()) visitContact(b, s, m, omega, c, storeDr, local);
    blockReduce(local, acc);
}

__global__ void sharedRowsKernel(BlocksView b, const Control* control, const double* in, double* out, bool withInverseD, int begin, int end) {
    if (control && control->done) return;
    for (int i = begin + globalWarp(); i < end; i += warpCount()) sharedRow(b, i, in, out, withInverseD);
}

// The shared rows of the contacts begin, ..., end - 1 by contact (a warp per contact): t_j += D^-1_jj y_p^T dr_c on its
// positions p behind its exclusive ones, with atomicAdd (the order of the terms of a row varies from run to run).
__global__ void sharedScatterKernel(BlocksView b, StateView s, const Control* control, int begin, int end) {
    if (control->done) return;
    for (int c = begin + globalWarp(); c < end; c += warpCount()) {
        const Vec3 dr = load3(s.dr, c);
        if (isZero(dr)) continue;
        for (int p = b.split[c] + laneIndex(); p < b.offset[c + 1]; p += kWarp) {
            const int j = b.row[p];
            atomicAdd(&s.t[j], b.inverseD[j] * dot(load3(b.y, p), dr));
        }
    }
}

// At most 64 registers per thread, so that the block of tailThreadsPerBlock threads fits on one multiprocessor.
__global__ void __launch_bounds__(tailThreadsPerBlock) tailKernel(BlocksView b, StateView s, Method m, const Control* control, Accumulator* acc, int firstGroup, int lastGroup) {
    if (control->done) return;
    Local local;
    const int warp = threadIdx.x / kWarp, warps = blockDim.x / kWarp;
    for (int g = firstGroup; g < lastGroup; ++g) {
        const int sharedBegin = b.sharedStart[g], sharedEnd = b.sharedStart[g + 1];
        const bool shared = sharedBegin < sharedEnd;
        for (int c = b.groupStart[g] + warp; c < b.groupStart[g + 1]; c += warps) visitContact(b, s, m, b.omega[g], c, shared, local);
        __syncthreads();
        if (shared) {
            for (int i = sharedBegin + warp; i < sharedEnd; i += warps) sharedRow(b, i, s.dr, s.t, true);
            __syncthreads();
        }
    }
    blockReduce(local, acc);
}

// The loop of schurGaussSeidel() after a sweep (one thread).
__global__ void controlKernel(Method m, Control* control, Accumulator* acc) {
    Control c = *control;
    const Accumulator sums = *acc;
    *acc = Accumulator{};
    c.action = 0;
    if (c.done) {
        *control = c;
        return;
    }
    c.extrapolated = 0;  // the sweep started from its input (Nesterov::beforeSweep)
    const double excess = __longlong_as_double(static_cast<long long>(sums.excess));
    const double absolute = __longlong_as_double(static_cast<long long>(sums.absolute));
    ++c.iterations;
    if (c.iterations == 1) c.errorFirst = absolute;
    if (sums.changed) c.fresh = 0;
    if (isnan(excess) || !isfinite(absolute) || absolute > m.divergenceGrowth * c.errorFirst) {  // diverged() of solver.hpp
        c.done = 1;
        c.status = kDiverged;
    } else if (excess == 0) {
        if (c.freshAtStart) {
            c.done = 1;
            c.status = kConverged;
        } else {  // confirm from the exact t, without momentum
            c.action = kRefresh;
            if (m.nesterov) {
                c.action |= kReset;
                c.a = 1;
            }
            c.fresh = 1;
        }
    } else if (m.nesterov) {  // Nesterov::afterSweep
        const double a1 = 0.5 * (1 + sqrt(1 + 4 * c.a * c.a));
        const double beta = (c.a - 1) / a1;
        const bool restart = !(absolute <= m.errorGrowth * c.errorBefore) || sums.direction > 0;
        c.errorBefore = absolute;
        if (restart) {
            c.action = kReset;
            c.a = 1;
        } else {
            c.action = kExtrapolate;
            c.beta = beta;
            c.a = a1;
            c.extrapolated = beta != 0;
        }
        if (c.extrapolated) c.fresh = 0;
    }
    if (!c.done && c.iterations >= m.maxSweeps) {
        c.done = 1;
        c.status = kSweepLimit;
    }
    c.freshAtStart = c.fresh;
    *control = c;
}

// t_j = D^-1_jj sum over row j of Y of y^T r_c, a warp per row.
__global__ void refreshKernel(BlocksView b, StateView s, const Control* control, bool force) {
    if (!force && !(control->action & kRefresh)) return;
    for (int j = globalWarp(); j < b.n; j += warpCount()) {
        double sum = 0;
        for (int e = b.rowStart[j] + laneIndex(); e < b.rowStart[j + 1]; e += kWarp) sum += dot(load3(b.y, b.rowPosition[e]), load3(s.r, b.rowContact[e]));
        sum = warpSum(sum);
        if (laneIndex() == 0) s.t[j] = b.inverseD[j] * sum;
    }
}

__device__ void momentum(double* x, double* previous, int i, int action, double beta) {
    if (action & kExtrapolate) {
        const double output = x[i];
        x[i] = output + beta * (output - previous[i]);
        previous[i] = output;
    } else {
        previous[i] = x[i];
    }
}

__global__ void nesterovKernel(StateView s, int n3, int n, const Control* control) {
    const int action = control->action;
    if (!(action & (kReset | kExtrapolate))) return;
    const double beta = control->beta;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < max(n3, n); i += gridDim.x * blockDim.x) {
        if (i < n3) momentum(s.r, s.rPrevious, i, action, beta);
        if (i < n) momentum(s.t, s.tPrevious, i, action, beta);
    }
}

__global__ void powerScatterKernel(BlocksView b, int begin, int end, const double* z, double* s, double* x) {
    for (int c = begin + globalWarp(); c < end; c += warpCount()) {
        const Vec3 sc = sqrt(b.rho[c]) * load3(z, c);
        if (laneIndex() == 0) store3(s, c, sc);
        for (int p = b.offset[c] + laneIndex(); p < b.split[c]; p += kWarp) {
            const int j = b.row[p];
            x[j] += b.inverseD[j] * dot(load3(b.y, p), sc);
        }
    }
}

__global__ void powerGatherKernel(BlocksView b, int begin, int end, const double* z, const double* x, double* w, double* sums) {
    double zw = 0, ww = 0;
    for (int c = begin + globalWarp(); c < end; c += warpCount()) {
        Vec3 gathered;
        for (int p = b.offset[c] + laneIndex(); p < b.offset[c + 1]; p += kWarp) gathered = gathered + x[b.row[p]] * load3(b.y, p);
        const Vec3 wc = sqrt(b.rho[c]) * warpSum(gathered);
        if (laneIndex() == 0) {
            store3(w, c, wc);
            zw += dot(load3(z, c), wc);
            ww += dot(wc, wc);
        }
    }
    if (laneIndex() == 0 && (zw != 0 || ww != 0)) {
        atomicAdd(&sums[0], zw);
        atomicAdd(&sums[1], ww);
    }
}

__global__ void clearRowsKernel(BlocksView b, int begin, int end, int sharedBegin, int sharedEnd, double* x) {
    for (int c = begin + globalWarp(); c < end; c += warpCount())
        for (int p = b.offset[c] + laneIndex(); p < b.split[c]; p += kWarp) x[b.row[p]] = 0;
    for (int i = sharedBegin + blockIdx.x * blockDim.x + threadIdx.x; i < sharedEnd; i += gridDim.x * blockDim.x) x[b.sharedRow[i]] = 0;
}

__global__ void normalizeKernel(double* z, const double* w, int begin3, int size3, const double* sums) {
    const double norm = sqrt(sums[1]);
    if (!(norm > 0)) return;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size3; i += gridDim.x * blockDim.x) z[begin3 + i] = w[begin3 + i] / norm;
}

__global__ void qKernel(const int* colStart, const int* rowIndex, const double* value, int columns, const double* v, const double* w, double* q) {
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < columns; j += gridDim.x * blockDim.x) {
        double sum = w[j];
        for (int e = colStart[j]; e < colStart[j + 1]; ++e) sum += value[e] * v[rowIndex[e]];
        q[j] = sum;
    }
}

__global__ void packRhsKernel(const int* colStart, const int* rowIndex, const double* value, const int* contacts, const int* slot, int count, double* B, int n) {
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < 3 * count; k += gridDim.x * blockDim.x) {
        const int contact = k / 3, i = k % 3, column = 3 * contacts[contact] + i;
        double* target = B + static_cast<std::size_t>(n) * (3 * slot[contact] + i);
        for (int e = colStart[column]; e < colStart[column + 1]; ++e) target[rowIndex[e]] = value[e];
    }
}

// The largest |y_ji| of row j of the contact's three columns of X.
__device__ double rowMax(const double* X, int n, int slot, int j) {
    double m = 0;
    for (int i = 0; i < 3; ++i) m = fmax(m, fabs(X[j + static_cast<std::size_t>(n) * (3 * slot + i)]));
    return m;
}

// The threshold of the contact's rows: drop * the largest entry over its component rows (0 rows if that is 0).
__device__ double contactThreshold(const double* X, int n, int slot, int c, const int* contactComponentStart, const int* contactComponents, const int* componentStart, const int* componentRows,
                                   double drop) {
    double m = 0;
    for (int k = contactComponentStart[c]; k < contactComponentStart[c + 1]; ++k) {
        const int component = contactComponents[k];
        for (int e = componentStart[component] + laneIndex(); e < componentStart[component + 1]; e += kWarp) m = fmax(m, rowMax(X, n, slot, componentRows[e]));
    }
    m = warpMax(m);
    return m > 0 ? drop * m : -1;  // -1: no row is kept
}

__global__ void extractKernel(const double* X, int n, const int* contacts, const int* slot, int count, const int* contactComponentStart, const int* contactComponents, const int* componentStart,
                              const int* componentRows, double drop, int* rowCount, const int* base, int* rows, double* values) {
    const int lane = laneIndex();
    for (int k = globalWarp(); k < count; k += warpCount()) {
        const int c = contacts[k];
        const double threshold = contactThreshold(X, n, slot[k], c, contactComponentStart, contactComponents, componentStart, componentRows, drop);
        int kept = 0;
        for (int q = contactComponentStart[c]; q < contactComponentStart[c + 1]; ++q) {
            const int component = contactComponents[q];
            for (int first = componentStart[component]; first < componentStart[component + 1]; first += kWarp) {
                const int e = first + lane;
                const int j = e < componentStart[component + 1] ? componentRows[e] : -1;
                const bool keep = j >= 0 && threshold >= 0 && rowMax(X, n, slot[k], j) > threshold;
                const unsigned ballot = __ballot_sync(kFullMask, keep);
                if (rows && keep) {
                    const int at = base[k] + kept + __popc(ballot & ((1u << lane) - 1));
                    rows[at] = j;
                    for (int i = 0; i < 3; ++i) values[3 * static_cast<std::size_t>(at) + i] = X[j + static_cast<std::size_t>(n) * (3 * slot[k] + i)];
                }
                kept += __popc(ballot);
            }
        }
        if (!rows && lane == 0) rowCount[k] = kept;
    }
}

__global__ void gatherYKernel(const int* contacts, int count, const int* base, const int* fromRows, const double* fromValues, const int* offset, int* rows, double* values) {
    for (int k = globalWarp(); k < count; k += warpCount()) {
        const int c = contacts[k], size = offset[c + 1] - offset[c];
        for (int p = laneIndex(); p < size; p += kWarp) {
            rows[offset[c] + p] = fromRows[base[k] + p];
            for (int i = 0; i < 3; ++i) values[3 * static_cast<std::size_t>(offset[c] + p) + i] = fromValues[3 * static_cast<std::size_t>(base[k] + p) + i];
        }
    }
}

__global__ void rhoKernel(const int* offset, const int* row, const double* y, const double* inverseD, int nc, double* rho) {
    for (int c = globalWarp(); c < nc; c += warpCount()) {
        double w[6] = {0, 0, 0, 0, 0, 0};  // a00 a01 a02 a11 a12 a22
        for (int p = offset[c] + laneIndex(); p < offset[c + 1]; p += kWarp) {
            const double d = inverseD[row[p]];
            const Vec3 v = load3(y, p);
            w[0] += d * v.x * v.x;
            w[1] += d * v.x * v.y;
            w[2] += d * v.x * v.z;
            w[3] += d * v.y * v.y;
            w[4] += d * v.y * v.z;
            w[5] += d * v.z * v.z;
        }
        for (double& entry : w) entry = warpSum(entry);
        if (laneIndex() == 0) {
            const double lambdaMax = largestEigenvalue(w[0], w[1], w[2], w[3], w[4], w[5]);
            rho[c] = lambdaMax > 0 ? 1 / lambdaMax : 0;
        }
    }
}

__global__ void gatherValuesKernel(const double* in, const int* source, int count, int width, double* out) {
    for (long long k = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; k < static_cast<long long>(count) * width; k += static_cast<long long>(gridDim.x) * blockDim.x)
        out[k] = in[static_cast<long long>(source[k / width]) * width + k % width];
}

__global__ void balanceRhsKernel(const int* rowStart, const int* colIndex, const double* value, int nv, int nb, const double* f, const double* b, const double* r, double* out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nv + nb; i += gridDim.x * blockDim.x) {
        if (i >= nv) {
            out[i] = -b[i - nv];
            continue;
        }
        double sum = 0;
        for (int e = rowStart[i]; e < rowStart[i + 1]; ++e) sum += value[e] * r[colIndex[e]];
        out[i] = f[i] + sum;
    }
}

int warpBlocks(long long items) {
    return blocksFor(items, threadsPerBlock / kWarp);
}
int threadBlocks(long long items) {
    return blocksFor(items, threadsPerBlock);
}

}  // namespace

void launchGroup(const BlocksView& b, const StateView& s, const Method& m, const Control* control, Accumulator* acc, int begin, int end, int sharedBegin, int sharedEnd, double omega,
                 bool atomicShared, cudaStream_t stream) {
    const bool shared = sharedBegin < sharedEnd;
    if (end > begin) groupContactsKernel<<<warpBlocks(end - begin), threadsPerBlock, 0, stream>>>(b, s, m, control, acc, begin, end, omega, shared);
    if (shared && atomicShared)
        sharedScatterKernel<<<warpBlocks(end - begin), threadsPerBlock, 0, stream>>>(b, s, control, begin, end);
    else if (shared)
        sharedRowsKernel<<<warpBlocks(sharedEnd - sharedBegin), threadsPerBlock, 0, stream>>>(b, control, s.dr, s.t, true, sharedBegin, sharedEnd);
    FFCLIB_CUDA_CHECK(cudaGetLastError());
}

void launchTail(const BlocksView& b, const StateView& s, const Method& m, const Control* control, Accumulator* acc, int firstGroup, int lastGroup, cudaStream_t stream) {
    tailKernel<<<1, tailThreadsPerBlock, 0, stream>>>(b, s, m, control, acc, firstGroup, lastGroup);
    FFCLIB_CUDA_CHECK(cudaGetLastError());
}

void launchControl(const Method& m, Control* control, Accumulator* acc, cudaStream_t stream) {
    controlKernel<<<1, 1, 0, stream>>>(m, control, acc);
    FFCLIB_CUDA_CHECK(cudaGetLastError());
}

void launchRefresh(const BlocksView& b, const StateView& s, const Control* control, bool force, cudaStream_t stream) {
    refreshKernel<<<warpBlocks(b.n), threadsPerBlock, 0, stream>>>(b, s, control, force);
    FFCLIB_CUDA_CHECK(cudaGetLastError());
}

void launchNesterov(const StateView& s, int n3, int n, const Control* control, cudaStream_t stream) {
    nesterovKernel<<<threadBlocks(std::max(n3, n)), threadsPerBlock, 0, stream>>>(s, n3, n, control);
    FFCLIB_CUDA_CHECK(cudaGetLastError());
}

void launchPowerStep(const BlocksView& b, int begin, int end, int sharedBegin, int sharedEnd, const double* z, double* s, double* x, double* w, double* sums, cudaStream_t stream) {
    const int blocks = warpBlocks(end - begin);
    powerScatterKernel<<<blocks, threadsPerBlock, 0, stream>>>(b, begin, end, z, s, x);
    if (sharedBegin < sharedEnd) sharedRowsKernel<<<warpBlocks(sharedEnd - sharedBegin), threadsPerBlock, 0, stream>>>(b, nullptr, s, x, true, sharedBegin, sharedEnd);
    powerGatherKernel<<<blocks, threadsPerBlock, 0, stream>>>(b, begin, end, z, x, w, sums);
    clearRowsKernel<<<blocks, threadsPerBlock, 0, stream>>>(b, begin, end, sharedBegin, sharedEnd, x);
    FFCLIB_CUDA_CHECK(cudaGetLastError());
}

void launchNormalize(double* z, const double* w, int begin3, int size3, const double* sums, cudaStream_t stream) {
    normalizeKernel<<<threadBlocks(size3), threadsPerBlock, 0, stream>>>(z, w, begin3, size3, sums);
    FFCLIB_CUDA_CHECK(cudaGetLastError());
}

void launchQ(const int* colStart, const int* rowIndex, const double* value, int columns, const double* v, const double* w, double* q, cudaStream_t stream) {
    qKernel<<<threadBlocks(columns), threadsPerBlock, 0, stream>>>(colStart, rowIndex, value, columns, v, w, q);
    FFCLIB_CUDA_CHECK(cudaGetLastError());
}

void launchPackRhs(const int* colStart, const int* rowIndex, const double* value, const int* contacts, const int* slot, int count, double* B, int n, cudaStream_t stream) {
    if (count == 0) return;
    packRhsKernel<<<threadBlocks(3LL * count), threadsPerBlock, 0, stream>>>(colStart, rowIndex, value, contacts, slot, count, B, n);
    FFCLIB_CUDA_CHECK(cudaGetLastError());
}

void launchExtractCount(const double* X, int n, const int* contacts, const int* slot, int count, const int* contactComponentStart, const int* contactComponents, const int* componentStart,
                        const int* componentRows, double drop, int* rowCount, cudaStream_t stream) {
    if (count == 0) return;
    extractKernel<<<warpBlocks(count), threadsPerBlock, 0, stream>>>(X, n, contacts, slot, count, contactComponentStart, contactComponents, componentStart, componentRows, drop, rowCount, nullptr,
                                                                     nullptr, nullptr);
    FFCLIB_CUDA_CHECK(cudaGetLastError());
}

void launchExtractFill(const double* X, int n, const int* contacts, const int* slot, int count, const int* contactComponentStart, const int* contactComponents, const int* componentStart,
                       const int* componentRows, double drop, const int* base, int* rows, double* values, cudaStream_t stream) {
    if (count == 0) return;
    extractKernel<<<warpBlocks(count), threadsPerBlock, 0, stream>>>(X, n, contacts, slot, count, contactComponentStart, contactComponents, componentStart, componentRows, drop, nullptr, base, rows,
                                                                     values);
    FFCLIB_CUDA_CHECK(cudaGetLastError());
}

void launchGatherY(const int* contacts, int count, const int* base, const int* fromRows, const double* fromValues, const int* offset, int* rows, double* values, cudaStream_t stream) {
    if (count == 0) return;
    gatherYKernel<<<warpBlocks(count), threadsPerBlock, 0, stream>>>(contacts, count, base, fromRows, fromValues, offset, rows, values);
    FFCLIB_CUDA_CHECK(cudaGetLastError());
}

void launchRho(const int* offset, const int* row, const double* y, const double* inverseD, int nc, double* rho, cudaStream_t stream) {
    if (nc == 0) return;
    rhoKernel<<<warpBlocks(nc), threadsPerBlock, 0, stream>>>(offset, row, y, inverseD, nc, rho);
    FFCLIB_CUDA_CHECK(cudaGetLastError());
}

void launchGatherValues(const double* in, const int* source, int count, int width, double* out, cudaStream_t stream) {
    if (count == 0) return;
    gatherValuesKernel<<<threadBlocks(static_cast<long long>(count) * width), threadsPerBlock, 0, stream>>>(in, source, count, width, out);
    FFCLIB_CUDA_CHECK(cudaGetLastError());
}

void launchBalanceRhs(const int* rowStart, const int* colIndex, const double* value, int nv, int nb, const double* f, const double* b, const double* r, double* out, cudaStream_t stream) {
    balanceRhsKernel<<<threadBlocks(nv + nb), threadsPerBlock, 0, stream>>>(rowStart, colIndex, value, nv, nb, f, b, r, out);
    FFCLIB_CUDA_CHECK(cudaGetLastError());
}

}  // namespace ffclib::gpu
