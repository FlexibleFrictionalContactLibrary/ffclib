#include <ffclib/solver/gpu/schur_gauss_seidel_gpu.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <ffclib/coloring.hpp>
#include <ffclib/error.hpp>
#include <ffclib/schur.hpp>
#include <ffclib/solver/gpu/cuda_util.hpp>
#include <ffclib/solver/gpu/cudss_factor.hpp>
#include <ffclib/solver/gpu/kernels.cuh>
#include <ffclib/solver/nesterov.hpp>

namespace ffclib {

namespace {

using gpu::DeviceBuffer;
using gpu::StreamTimer;

// A group runs inside the single-block tail kernel if its contacts and shared rows together are at most this many: one
// round of the 32 warps of the block. Larger groups get kernels of their own, spread over all multiprocessors.
constexpr int kTailItems = 32;
// Iterations of the power iteration between two reads of its Rayleigh quotients.
constexpr int kPowerBatch = 10;

double secondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void checkSettings(const Problem& pb, const SchurGaussSeidelSettings& st, const GpuSettings& gs, const Solution* guess) {
    if (!(st.relaxation > 0 && st.relaxation < 2) || !(st.atol > 0) || !(st.rtol >= 0) || st.max_sweeps < 0 || st.refinement_steps < 0 || st.interface_multiplicity < 1 ||
        !(st.step_bound > 0 && st.step_bound < 2) || st.power_iterations < 1 || gs.check_interval < 1 || !(gs.y_drop_tolerance >= 0) || !(gs.y_chunk_bytes >= 0))
        throw std::invalid_argument("ffclib Schur Gauss-Seidel GPU: invalid settings");
    if (st.sweep == Sweep::Sequential) throw std::invalid_argument("ffclib Schur Gauss-Seidel GPU: the sequential sweep runs on the CPU only");
    if (st.local_solver != LocalSolver::ProjectSoc) throw std::invalid_argument("ffclib Schur Gauss-Seidel GPU: the projection is the only local solver");
    if (guess && guess->r.size() != 3 * pb.nc()) throw std::invalid_argument("ffclib Schur Gauss-Seidel GPU: the guess does not match the problem");
}

// The per-contact entries (`size` per contact) of x in the given order of the contacts (as schur_gauss_seidel.cpp).
std::vector<double> toOrder(const double* x, const std::vector<int>& order, int size) {
    std::vector<double> out(order.size() * static_cast<std::size_t>(size));
    for (std::size_t k = 0; k < order.size(); ++k)
        for (int i = 0; i < size; ++i) out[size * k + i] = x[size * static_cast<std::size_t>(order[k]) + i];
    return out;
}

// The contact blocks Y_c in the problem's contact order (rows: those of the factorization), D^-1, q and rho, on the
// device and the host (offset, rows, q and rho for the layout and the errors).
struct Blocks {
    int n{0};
    std::vector<int> offset, row;
    std::vector<double> q, rho;
    DeviceBuffer<double> y, inverseD;
};

// The device parts of the problem the final balance needs (Device setup).
struct DeviceProblem {
    DeviceBuffer<int> hColStart, hRowIndex, hRowStart, hColIndex;
    DeviceBuffer<double> hColValue, hRowValue, f, w, b;
};

// The connected components of the graph of A (lower triangle): component[i] of row i, and their number.
std::vector<int> components(const CSC& lowerA, int& count) {
    const int n = static_cast<int>(lowerA.rows());
    std::vector<int> parent(static_cast<std::size_t>(n));
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](int i) {
        while (parent[i] != i) i = parent[i] = parent[parent[i]];
        return i;
    };
    for (int j = 0; j < n; ++j)
        for (CSC::InnerIterator it(lowerA, j); it; ++it) {
            const int a = root(static_cast<int>(it.row())), b = root(j);
            if (a != b) parent[std::max(a, b)] = std::min(a, b);
        }
    std::vector<int> component(static_cast<std::size_t>(n), -1), label(static_cast<std::size_t>(n), -1);
    count = 0;
    for (int i = 0; i < n; ++i) {
        const int r = root(i);
        if (label[r] < 0) label[r] = count++;
        component[i] = label[r];
    }
    return component;
}

// GpuSetup::Device (schur_gauss_seidel_gpu.hpp): factorization, q, D^-1 and Y by cuDSS.
Blocks deviceSetup(const Problem& pb, const CSC& H, Ordering ordering, const GpuSettings& gs, gpu::CudssFactor& factor, DeviceProblem& dp, cudaStream_t stream, GpuTimings& time) {
    StreamTimer timer(stream);
    const int nv = pb.nv(), nb = pb.nb(), nc = pb.nc(), n = nv + nb;

    auto part = std::chrono::steady_clock::now();
    const CSC K = kktMatrix(pb);
    const CSR Hrows(H);
    dp.hColStart.upload(H.outerIndexPtr(), static_cast<std::size_t>(H.cols()) + 1, stream);
    dp.hRowIndex.upload(H.innerIndexPtr(), static_cast<std::size_t>(H.nonZeros()), stream);
    dp.hColValue.upload(H.valuePtr(), static_cast<std::size_t>(H.nonZeros()), stream);
    dp.hRowStart.upload(Hrows.outerIndexPtr(), static_cast<std::size_t>(nv) + 1, stream);
    dp.hColIndex.upload(Hrows.innerIndexPtr(), static_cast<std::size_t>(Hrows.nonZeros()), stream);
    dp.hRowValue.upload(Hrows.valuePtr(), static_cast<std::size_t>(Hrows.nonZeros()), stream);
    dp.f.upload(pb.f.data(), static_cast<std::size_t>(nv), stream);
    dp.w.upload(pb.w.data(), static_cast<std::size_t>(3 * nc), stream);
    dp.b.upload(pb.b.data(), static_cast<std::size_t>(nb), stream);
    FFCLIB_CUDA_CHECK(cudaStreamSynchronize(stream));
    time.upload = secondsSince(part);

    timer.start();
    factor.analyze(K, factorOrder(K, ordering));
    time.analysis = timer.stop();
    timer.start();
    factor.factorize(nv, nb);
    time.factorization = timer.stop();

    // v_0 and q, D^-1 (the diagonal solve of ones, in the internal ordering), and the internal ordering itself: the
    // forward permutation of (0, 1, ..., n - 1) gives the original row of each internal row.
    Blocks blocks;
    blocks.n = n;
    timer.start();
    std::vector<double> rhs(static_cast<std::size_t>(n));
    std::copy(pb.f.data(), pb.f.data() + nv, rhs.begin());
    for (int k = 0; k < nb; ++k) rhs[nv + k] = -pb.b[k];
    DeviceBuffer<double> b, x(static_cast<std::size_t>(n), stream), q(static_cast<std::size_t>(3 * nc), stream);
    b.upload(rhs, stream);
    factor.execute(CUDSS_PHASE_SOLVE, b.data(), x.data(), 1);
    gpu::launchQ(dp.hColStart.data(), dp.hRowIndex.data(), dp.hColValue.data(), 3 * nc, x.data(), dp.w.data(), q.data(), stream);
    blocks.inverseD.allocate(static_cast<std::size_t>(n), stream);
    std::vector<double> ones(static_cast<std::size_t>(n), 1.0), index(static_cast<std::size_t>(n));
    std::iota(index.begin(), index.end(), 0.0);
    b.upload(ones, stream);
    factor.execute(CUDSS_PHASE_SOLVE_DIAG, b.data(), blocks.inverseD.data(), 1);
    b.upload(index, stream);
    factor.execute(CUDSS_PHASE_SOLVE_FWD_PERM, b.data(), x.data(), 1);
    const std::vector<double> original = x.download(stream);
    blocks.q = q.download(stream);
    time.solve = timer.stop();

    // Components of K and the packing colors of the contacts (host): contacts on different components share a column.
    part = std::chrono::steady_clock::now();
    const std::vector<int> component = components(K, time.components);
    std::vector<int> componentStart(static_cast<std::size_t>(time.components) + 1, 0), componentRows(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) ++componentStart[component[i] + 1];
    std::partial_sum(componentStart.begin(), componentStart.end(), componentStart.begin());
    {
        std::vector<int> fill(componentStart.begin(), componentStart.end() - 1);
        for (int i = 0; i < n; ++i) componentRows[fill[component[static_cast<int>(original[i])]]++] = i;  // internal rows, ascending
    }
    std::vector<int> contactComponentStart{0}, contactComponents;
    for (int c = 0; c < nc; ++c) {
        const std::size_t first = contactComponents.size();
        for (int col = 3 * c; col < 3 * c + 3; ++col)
            for (CSC::InnerIterator it(H, col); it; ++it) {
                const int k = component[it.row()];
                if (std::find(contactComponents.begin() + static_cast<std::ptrdiff_t>(first), contactComponents.end(), k) == contactComponents.end()) contactComponents.push_back(k);
            }
        std::sort(contactComponents.begin() + static_cast<std::ptrdiff_t>(first), contactComponents.end());
        contactComponentStart.push_back(static_cast<int>(contactComponents.size()));
    }
    const Coloring packing = colorContacts(contactComponentStart, contactComponents, time.components);
    time.packingColors = packing.colors();
    DeviceBuffer<int> dComponentStart, dComponentRows, dContactComponentStart, dContactComponents;
    dComponentStart.upload(componentStart, stream);
    dComponentRows.upload(componentRows, stream);
    dContactComponentStart.upload(contactComponentStart, stream);
    dContactComponents.upload(contactComponents, stream);
    FFCLIB_CUDA_CHECK(cudaStreamSynchronize(stream));
    time.packing = secondsSince(part);

    // Chunks of packing colors: dense right-hand sides of 3 columns per color, forward solves, Y_c extracted per chunk.
    double chunkBytes = gs.y_chunk_bytes;
    if (chunkBytes == 0) {
        std::size_t freeBytes = 0, totalBytes = 0;
        FFCLIB_CUDA_CHECK(cudaMemGetInfo(&freeBytes, &totalBytes));
        chunkBytes = std::min(0.25 * static_cast<double>(freeBytes), 2e9);
    }
    const double columnBytes = 2.0 * n * sizeof(double);  // B and X
    const int colorsPerChunk = std::max(1, static_cast<int>(chunkBytes / (3 * columnBytes)));
    struct Chunk {
        std::vector<int> contacts, base;
        DeviceBuffer<int> dContacts, dBase, rows;
        DeviceBuffer<double> values;
    };
    std::vector<Chunk> chunks;
    std::vector<int> rowCount(static_cast<std::size_t>(nc), 0);
    for (int first = 0; first < packing.colors(); first += colorsPerChunk) {
        const int last = std::min(packing.colors(), first + colorsPerChunk), columns = 3 * (last - first);
        Chunk chunk;
        std::vector<int> slot;
        for (int k = first; k < last; ++k)
            for (int i = packing.start[k]; i < packing.start[k + 1]; ++i) {
                chunk.contacts.push_back(packing.order[i]);
                slot.push_back(k - first);
            }
        const int count = static_cast<int>(chunk.contacts.size());
        DeviceBuffer<int> dSlot;
        timer.start();
        chunk.dContacts.upload(chunk.contacts, stream);
        dSlot.upload(slot, stream);
        DeviceBuffer<double> B(static_cast<std::size_t>(n) * columns, stream), X(static_cast<std::size_t>(n) * columns, stream);
        B.zero(stream);
        gpu::launchPackRhs(dp.hColStart.data(), dp.hRowIndex.data(), dp.hColValue.data(), chunk.dContacts.data(), dSlot.data(), count, B.data(), n, stream);
        factor.execute(CUDSS_PHASE_SOLVE_FWD_PERM | CUDSS_PHASE_SOLVE_FWD, B.data(), X.data(), columns);
        time.forward += timer.stop();

        timer.start();
        DeviceBuffer<int> counts(static_cast<std::size_t>(count), stream);
        gpu::launchExtractCount(X.data(), n, chunk.dContacts.data(), dSlot.data(), count, dContactComponentStart.data(), dContactComponents.data(), dComponentStart.data(), dComponentRows.data(),
                                gs.y_drop_tolerance, counts.data(), stream);
        const std::vector<int> hostCounts = counts.download(stream);
        chunk.base.assign(1, 0);
        for (int k = 0; k < count; ++k) {
            rowCount[chunk.contacts[k]] = hostCounts[k];
            chunk.base.push_back(chunk.base.back() + hostCounts[k]);
        }
        chunk.dBase.upload(chunk.base, stream);
        chunk.rows.allocate(static_cast<std::size_t>(chunk.base.back()), stream);
        chunk.values.allocate(3 * static_cast<std::size_t>(chunk.base.back()), stream);
        gpu::launchExtractFill(X.data(), n, chunk.dContacts.data(), dSlot.data(), count, dContactComponentStart.data(), dContactComponents.data(), dComponentStart.data(), dComponentRows.data(),
                               gs.y_drop_tolerance, chunk.dBase.data(), chunk.rows.data(), chunk.values.data(), stream);
        time.extraction += timer.stop();
        chunks.push_back(std::move(chunk));
    }

    // Y in the problem's contact order.
    timer.start();
    long long total = 0;
    for (const int count : rowCount) total += count;
    if (total > std::numeric_limits<int>::max()) throw std::runtime_error("ffclib Schur Gauss-Seidel GPU: Y has too many rows for 32-bit indices");
    blocks.offset.assign(1, 0);
    for (int c = 0; c < nc; ++c) blocks.offset.push_back(blocks.offset.back() + rowCount[c]);
    DeviceBuffer<int> dOffset, dRow(static_cast<std::size_t>(blocks.offset.back()), stream);
    dOffset.upload(blocks.offset, stream);
    blocks.y.allocate(3 * static_cast<std::size_t>(blocks.offset.back()), stream);
    for (Chunk& chunk : chunks)
        gpu::launchGatherY(chunk.dContacts.data(), static_cast<int>(chunk.contacts.size()), chunk.dBase.data(), chunk.rows.data(), chunk.values.data(), dOffset.data(), dRow.data(), blocks.y.data(),
                           stream);
    chunks.clear();
    time.extraction += timer.stop();

    timer.start();
    DeviceBuffer<double> rho(static_cast<std::size_t>(nc), stream);
    gpu::launchRho(dOffset.data(), dRow.data(), blocks.y.data(), blocks.inverseD.data(), nc, rho.data(), stream);
    blocks.rho = rho.download(stream);
    time.blocks = timer.stop();
    // The blocked-contact test of the CPU (schur.hpp), with lambda_max(W_cc) = 1 / rho_c.
    if (nb > 0) {
        part = std::chrono::steady_clock::now();
        const Vector freeRho = freeContactRho(pb);
        for (int c = 0; c < nc; ++c) checkNotBlocked(c, blocks.rho[c] > 0 ? 1 / blocks.rho[c] : 0, freeRho[c]);
        time.blocks += secondsSince(part);
    }

    part = std::chrono::steady_clock::now();
    blocks.row = dRow.download(stream);
    time.coloring += secondsSince(part);
    return blocks;
}

// GpuSetup::Host: the CPU's factorization and Y (as schur_gauss_seidel.cpp's ContactBlocks), copied to the device.
Blocks hostSetup(const Problem& pb, SchurComplement& schur, cudaStream_t stream, GpuTimings& time) {
    time.analysis = schur.factor().analysisSeconds();
    time.factorization = schur.factor().factorizationSeconds();
    auto part = std::chrono::steady_clock::now();
    Blocks blocks;
    blocks.n = schur.factor().size();
    blocks.offset.assign(1, 0);
    std::vector<double> values;
    LdltFactor::Columns Y;
    for (int c = 0; c < pb.nc(); ++c) {
        const double lambdaMax = largestEigenvalue(schur.delassusBlock(c, &Y));
        blocks.rho.push_back(lambdaMax > 0 ? 1 / lambdaMax : 0);
        blocks.row.insert(blocks.row.end(), Y.rows.data(), Y.rows.data() + Y.rows.size());
        values.insert(values.end(), Y.values.data(), Y.values.data() + Y.values.size());
        blocks.offset.push_back(static_cast<int>(blocks.row.size()));
    }
    const Vector q = pb.w + pb.H.transpose() * schur.balance(Vector::Zero(3 * pb.nc()), 0).v;
    blocks.q.assign(q.data(), q.data() + q.size());
    time.blocks = secondsSince(part);

    part = std::chrono::steady_clock::now();
    blocks.y.upload(values, stream);
    blocks.inverseD.upload(schur.inverseD().data(), static_cast<std::size_t>(blocks.n), stream);
    FFCLIB_CUDA_CHECK(cudaStreamSynchronize(stream));
    time.upload = secondsSince(part);
    return blocks;
}

// The arranged blocks on the device (GroupLayout, transposed Y) and their view.
struct Arranged {
    DeviceBuffer<int> offset, split, row, groupStart, sharedStart, sharedRow, sharedEntryStart, sharedPosition, sharedContact, rowStart, rowPosition, rowContact;
    DeviceBuffer<double> y, q, mu, rho, omega;
    gpu::BlocksView view;
};

void arrange(const GroupLayout& layout, Blocks& blocks, const Vector& mu, int nc, cudaStream_t stream, Arranged& a) {
    // the transposed Y: for each row its positions, in the order of the contacts
    std::vector<int> rowStart(static_cast<std::size_t>(blocks.n) + 1, 0), rowPosition(layout.row.size()), rowContact(layout.row.size());
    for (const int j : layout.row) ++rowStart[j + 1];
    std::partial_sum(rowStart.begin(), rowStart.end(), rowStart.begin());
    std::vector<int> fill(rowStart.begin(), rowStart.end() - 1);
    for (int k = 0; k < nc; ++k)
        for (int p = layout.offset[k]; p < layout.offset[k + 1]; ++p) {
            const int e = fill[layout.row[p]]++;
            rowPosition[e] = p;
            rowContact[e] = k;
        }
    a.offset.upload(layout.offset, stream);
    a.split.upload(layout.split, stream);
    a.row.upload(layout.row, stream);
    a.groupStart.upload(layout.start, stream);
    a.sharedStart.upload(layout.sharedStart, stream);
    a.sharedRow.upload(layout.sharedRow, stream);
    a.sharedEntryStart.upload(layout.sharedEntryStart, stream);
    a.sharedPosition.upload(layout.sharedPosition, stream);
    a.sharedContact.upload(layout.sharedContact, stream);
    a.rowStart.upload(rowStart, stream);
    a.rowPosition.upload(rowPosition, stream);
    a.rowContact.upload(rowContact, stream);
    DeviceBuffer<int> source;
    source.upload(layout.source, stream);
    a.y.allocate(blocks.y.size(), stream);
    gpu::launchGatherValues(blocks.y.data(), source.data(), static_cast<int>(layout.source.size()), 3, a.y.data(), stream);
    const std::vector<double> q = toOrder(blocks.q.data(), layout.order, 3), rho = toOrder(blocks.rho.data(), layout.order, 1), muOrdered = toOrder(mu.data(), layout.order, 1);
    a.q.upload(q, stream);
    a.rho.upload(rho, stream);
    a.mu.upload(muOrdered, stream);
    FFCLIB_CUDA_CHECK(cudaStreamSynchronize(stream));  // the host vectors above go out of scope
    blocks.y = DeviceBuffer<double>();

    gpu::BlocksView& v = a.view;
    v.nc = nc;
    v.n = blocks.n;
    v.offset = a.offset.data();
    v.split = a.split.data();
    v.row = a.row.data();
    v.y = a.y.data();
    v.inverseD = blocks.inverseD.data();
    v.q = a.q.data();
    v.mu = a.mu.data();
    v.rho = a.rho.data();
    v.groupStart = a.groupStart.data();
    v.sharedStart = a.sharedStart.data();
    v.sharedRow = a.sharedRow.data();
    v.sharedEntryStart = a.sharedEntryStart.data();
    v.sharedPosition = a.sharedPosition.data();
    v.sharedContact = a.sharedContact.data();
    v.rowStart = a.rowStart.data();
    v.rowPosition = a.rowPosition.data();
    v.rowContact = a.rowContact.data();
}

// L_chi of the groups with shared rows by the power iteration of schur_gauss_seidel.cpp (same start vector, same stop
// rule), on the device; 1 for the others.
std::vector<double> groupLipschitz(const GroupLayout& layout, const gpu::BlocksView& view, int iterations, cudaStream_t stream) {
    const int nc = view.nc;
    std::vector<double> L(static_cast<std::size_t>(layout.groups()), 1.0);
    Vector z = powerIterationStart(3 * static_cast<Eigen::Index>(nc));
    for (int g = 0; g < layout.groups(); ++g)
        if (layout.sharedStart[g] < layout.sharedStart[g + 1]) z.segment(3 * layout.start[g], 3 * (layout.start[g + 1] - layout.start[g])).normalize();
    DeviceBuffer<double> dz, s(3 * static_cast<std::size_t>(nc), stream), w(3 * static_cast<std::size_t>(nc), stream), x(static_cast<std::size_t>(view.n), stream),
        sums(2 * static_cast<std::size_t>(iterations), stream);
    dz.upload(z.data(), static_cast<std::size_t>(z.size()), stream);
    x.zero(stream);
    for (int g = 0; g < layout.groups(); ++g) {
        const int sharedBegin = layout.sharedStart[g], sharedEnd = layout.sharedStart[g + 1];
        if (sharedBegin == sharedEnd) continue;
        const int begin = layout.start[g], end = layout.start[g + 1];
        sums.zero(stream);
        double lambda = 0;
        bool done = false;
        for (int first = 0; first < iterations && !done; first += kPowerBatch) {
            const int last = std::min(iterations, first + kPowerBatch);
            for (int it = first; it < last; ++it) {
                gpu::launchPowerStep(view, begin, end, sharedBegin, sharedEnd, dz.data(), s.data(), x.data(), w.data(), sums.data() + 2 * it, stream);
                gpu::launchNormalize(dz.data(), w.data(), 3 * begin, 3 * (end - begin), sums.data() + 2 * it, stream);
            }
            const std::vector<double> host = sums.download(stream);
            for (int it = first; it < last && !done; ++it) {
                const double next = host[2 * it], norm = std::sqrt(host[2 * it + 1]);
                done = (it > 0 && next - lambda <= kPowerTolerance * next) || !(norm > 0);
                lambda = next;
            }
        }
        L[g] = lambda;
    }
    return L;
}

const char* sweepName(Sweep sweep) {
    switch (sweep) {
        case Sweep::Sequential:
            return "sequential";
        case Sweep::Colored:
            return "colored";
        case Sweep::Relaxed:
            return "relaxed";
        case Sweep::Jacobi:
            return "Jacobi";
    }
    return "?";
}

}  // namespace

bool gpuAvailable() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

std::string timingReport(const GpuTimings& t) {
    std::string out;
    char line[96];
    auto add = [&](const char* name, double value) {
        std::snprintf(line, sizeof line, "%s %.6g\n", name, value);
        out += line;
    };
    add("context", t.context);
    add("upload", t.upload);
    add("analysis", t.analysis);
    add("factorization", t.factorization);
    add("solve", t.solve);
    add("packing", t.packing);
    add("forward", t.forward);
    add("extraction", t.extraction);
    add("blocks", t.blocks);
    add("coloring", t.coloring);
    add("arrangement", t.arrangement);
    add("power", t.power);
    add("setup", t.setup());
    add("sweeps", t.sweeps);
    add("waiting", t.waiting);
    add("balance", t.balance);
    add("download", t.download);
    add("nnz_y", static_cast<double>(t.nnzY));
    add("components", t.components);
    add("packing_colors", t.packingColors);
    add("colors", t.colors);
    add("shared_rows", t.sharedRows);
    return out;
}

Result schurGaussSeidelGpu(const Problem& pb, const SchurGaussSeidelSettings& st, const GpuSettings& gs, const Solution* guess, GpuTimings* timings) {
    checkSettings(pb, st, gs, guess);
    GpuTimings time;
    const int nc = pb.nc(), nv = pb.nv(), nb = pb.nb();

    // Context: device, stream, cuDSS handle (not part of the solve's time).
    auto part = std::chrono::steady_clock::now();
    FFCLIB_CUDA_CHECK(cudaSetDevice(gs.device));
    FFCLIB_CUDA_CHECK(cudaFree(nullptr));
    cudaStream_t stream = nullptr;
    FFCLIB_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    struct StreamGuard {
        cudaStream_t stream;
        ~StreamGuard() {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
    };
    const StreamGuard guard{stream};  // destroyed last: after everything that frees memory on the stream
    std::unique_ptr<gpu::CudssFactor> factor;
    if (gs.setup == GpuSetup::Device) factor = std::make_unique<gpu::CudssFactor>(stream);
    time.context = secondsSince(part);
    const auto start = std::chrono::steady_clock::now();
    StreamTimer timer(stream);

    // Setup: Y, D^-1, q, rho in the problem's contact order.
    CSC H = pb.H;
    H.makeCompressed();
    DeviceProblem dp;
    std::unique_ptr<SchurComplement> schur;
    Blocks blocks;
    if (gs.setup == GpuSetup::Device) {
        blocks = deviceSetup(pb, H, st.ordering, gs, *factor, dp, stream, time);
    } else {
        schur = std::make_unique<SchurComplement>(pb, st.ordering);
        blocks = hostSetup(pb, *schur, stream, time);
    }
    time.nnzY = static_cast<long>(blocks.row.size());

    // Groups and layout (host), as on the CPU.
    part = std::chrono::steady_clock::now();
    Coloring coloring;
    if (st.sweep == Sweep::Colored) coloring = colorContacts(blocks.offset, blocks.row, blocks.n);
    if (st.sweep == Sweep::Relaxed) coloring = colorContacts(blocks.offset, blocks.row, blocks.n, st.interface_multiplicity);
    if (st.sweep == Sweep::Jacobi) {
        coloring.order.resize(static_cast<std::size_t>(nc));
        std::iota(coloring.order.begin(), coloring.order.end(), 0);
        coloring.start = {0, nc};
    }
    const GroupLayout layout = groupLayout(blocks.offset, blocks.row, blocks.n, coloring.order, coloring.start);
    time.colors = coloring.colors();
    time.sharedRows = static_cast<int>(layout.sharedRow.size());
    time.coloring += secondsSince(part);

    part = std::chrono::steady_clock::now();
    Arranged arranged;
    arrange(layout, blocks, pb.mu, nc, stream, arranged);
    time.arrangement = secondsSince(part);

    // Relaxation per group: omega for groups of disjoint rows, min(omega, step_bound / L_chi) for the others.
    part = std::chrono::steady_clock::now();
    std::vector<double> L, omega(static_cast<std::size_t>(layout.groups()), st.relaxation);
    if (st.sweep == Sweep::Relaxed || st.sweep == Sweep::Jacobi) {
        L = groupLipschitz(layout, arranged.view, st.power_iterations, stream);
        for (int g = 0; g < layout.groups(); ++g)
            if (layout.sharedStart[g] < layout.sharedStart[g + 1] && L[g] > 0) omega[g] = std::min(st.relaxation, st.step_bound / L[g]);
    }
    arranged.omega.upload(omega, stream);
    arranged.view.omega = arranged.omega.data();
    FFCLIB_CUDA_CHECK(cudaStreamSynchronize(stream));
    time.power = secondsSince(part);

    // The iteration.
    timer.start();
    const int n = blocks.n, n3 = 3 * nc;
    const gpu::BlocksView& view = arranged.view;
    Vector r0 = guess ? guess->r : Vector::Zero(3 * nc);
    const std::vector<double> rOrdered = toOrder(r0.data(), layout.order, 3);
    DeviceBuffer<double> r, t(static_cast<std::size_t>(n), stream), dr(static_cast<std::size_t>(n3), stream), rPrevious, tPrevious;
    r.upload(rOrdered, stream);
    gpu::StateView state{r.data(), t.data(), dr.data(), nullptr, nullptr};
    gpu::Control control;
    control.errorBefore = std::numeric_limits<double>::infinity();
    if (st.max_sweeps == 0) {
        control.done = 1;
        control.status = gpu::kSweepLimit;
    }
    DeviceBuffer<gpu::Control> dControl;
    DeviceBuffer<gpu::Accumulator> dAccumulator;
    const std::vector<gpu::Control> controlInit{control};
    const std::vector<gpu::Accumulator> accumulatorInit{gpu::Accumulator{}};
    dControl.upload(controlInit, stream);
    dAccumulator.upload(accumulatorInit, stream);
    gpu::launchRefresh(view, state, dControl.data(), true, stream);
    if (st.nesterov) {
        rPrevious.allocate(static_cast<std::size_t>(n3), stream);
        tPrevious.allocate(static_cast<std::size_t>(n), stream);
        FFCLIB_CUDA_CHECK(cudaMemcpyAsync(rPrevious.data(), r.data(), sizeof(double) * n3, cudaMemcpyDeviceToDevice, stream));
        FFCLIB_CUDA_CHECK(cudaMemcpyAsync(tPrevious.data(), t.data(), sizeof(double) * n, cudaMemcpyDeviceToDevice, stream));
        state.rPrevious = rPrevious.data();
        state.tPrevious = tPrevious.data();
    }
    gpu::Method method;
    method.coulomb = st.law == Law::Coulomb;
    method.nesterov = st.nesterov;
    method.relaxation = st.relaxation;
    method.atol = st.atol;
    method.rtol = st.rtol;
    method.errorGrowth = Nesterov::kErrorGrowth;
    method.divergenceGrowth = kDivergenceGrowth;
    method.maxSweeps = st.max_sweeps;

    // One sweep: the groups (runs of small groups in one tail kernel), control, refresh, momentum.
    auto enqueueSweep = [&]() {
        for (int g = 0; g < layout.groups();) {
            auto small = [&](int k) { return layout.start[k + 1] - layout.start[k] + layout.sharedStart[k + 1] - layout.sharedStart[k] <= kTailItems; };
            if (small(g)) {
                int last = g;
                while (last < layout.groups() && small(last)) ++last;
                gpu::launchTail(view, state, method, dControl.data(), dAccumulator.data(), g, last, stream);
                g = last;
            } else {
                gpu::launchGroup(view, state, method, dControl.data(), dAccumulator.data(), layout.start[g], layout.start[g + 1], layout.sharedStart[g], layout.sharedStart[g + 1], omega[g],
                                 gs.atomic_shared_rows, stream);
                ++g;
            }
        }
        gpu::launchControl(method, dControl.data(), dAccumulator.data(), stream);
        gpu::launchRefresh(view, state, dControl.data(), false, stream);
        if (st.nesterov) gpu::launchNesterov(state, n3, n, dControl.data(), stream);
    };
    cudaGraphExec_t graph = nullptr;
    if (gs.cuda_graphs && st.max_sweeps > 0) {
        cudaGraph_t captured = nullptr;
        FFCLIB_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int k = 0; k < gs.check_interval; ++k) enqueueSweep();
        FFCLIB_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        FFCLIB_CUDA_CHECK(cudaGraphInstantiate(&graph, captured, 0));
        FFCLIB_CUDA_CHECK(cudaGraphDestroy(captured));
    }
    // Batches of check_interval sweeps; the control state of batch k is read while batch k + 1 runs.
    gpu::Control* hostControl = nullptr;
    FFCLIB_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&hostControl), 2 * sizeof(gpu::Control)));
    cudaEvent_t copied[2];
    FFCLIB_CUDA_CHECK(cudaEventCreateWithFlags(&copied[0], cudaEventDisableTiming));
    FFCLIB_CUDA_CHECK(cudaEventCreateWithFlags(&copied[1], cudaEventDisableTiming));
    gpu::Control last = control;
    int batches = 0;
    for (int batch = 0; st.max_sweeps > 0; ++batch) {
        batches = batch + 1;
        if (graph)
            FFCLIB_CUDA_CHECK(cudaGraphLaunch(graph, stream));
        else
            for (int k = 0; k < gs.check_interval; ++k) enqueueSweep();
        FFCLIB_CUDA_CHECK(cudaMemcpyAsync(&hostControl[batch % 2], dControl.data(), sizeof(gpu::Control), cudaMemcpyDeviceToHost, stream));
        FFCLIB_CUDA_CHECK(cudaEventRecord(copied[batch % 2], stream));
        if (batch == 0) continue;
        const auto wait = std::chrono::steady_clock::now();
        FFCLIB_CUDA_CHECK(cudaEventSynchronize(copied[(batch - 1) % 2]));
        time.waiting += secondsSince(wait);
        if (hostControl[(batch - 1) % 2].done) break;
    }
    FFCLIB_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (batches > 0) last = hostControl[(batches - 1) % 2];  // the copy after the last batch
    // finish(): the state is the last sweep's output, also after an extrapolation no sweep used.
    if (last.extrapolated) FFCLIB_CUDA_CHECK(cudaMemcpyAsync(r.data(), rPrevious.data(), sizeof(double) * n3, cudaMemcpyDeviceToDevice, stream));
    if (graph) FFCLIB_CUDA_CHECK(cudaGraphExecDestroy(graph));
    FFCLIB_CUDA_CHECK(cudaEventDestroy(copied[0]));
    FFCLIB_CUDA_CHECK(cudaEventDestroy(copied[1]));
    FFCLIB_CUDA_CHECK(cudaFreeHost(hostControl));
    time.sweeps = timer.stop();

    Result res;
    res.iterations = last.iterations;
    res.converged = last.status == gpu::kConverged;
    res.status = last.status == gpu::kConverged ? "converged" : last.status == gpu::kDiverged ? "diverged" : "sweep limit";

    // r in the problem's order, and the final balance.
    part = std::chrono::steady_clock::now();
    const std::vector<double> rDevice = r.download(stream);
    Solution& s = res.solution;
    s.r.resize(3 * nc);
    for (std::size_t k = 0; k < layout.order.size(); ++k) s.r.segment<3>(3 * layout.order[k]) = Eigen::Map<const Eigen::Vector3d>(&rDevice[3 * k]);
    time.download = secondsSince(part);
    part = std::chrono::steady_clock::now();
    if (gs.setup == GpuSetup::Device) {
        DeviceBuffer<double> rProblem, rhs(static_cast<std::size_t>(n), stream), x(static_cast<std::size_t>(n), stream);
        rProblem.upload(s.r.data(), static_cast<std::size_t>(3 * nc), stream);
        gpu::launchBalanceRhs(dp.hRowStart.data(), dp.hColIndex.data(), dp.hRowValue.data(), nv, nb, dp.f.data(), dp.b.data(), rProblem.data(), rhs.data(), stream);
        factor->setRefinementSteps(st.refinement_steps);
        factor->execute(CUDSS_PHASE_SOLVE, rhs.data(), x.data(), 1);
        const std::vector<double> solved = x.download(stream);
        s.v = Eigen::Map<const Vector>(solved.data(), nv);
        s.lambda = -Eigen::Map<const Vector>(solved.data() + nv, nb);
    } else {
        s = schur->balance(s.r, st.refinement_steps);
    }
    time.balance = secondsSince(part);
    res.seconds = secondsSince(start);

    const Vector rho = Eigen::Map<const Vector>(blocks.rho.data(), nc);
    res.errors = errors(pb, s, rho);
    char text[640], coupling[64] = "exact colors";
    if (!L.empty()) std::snprintf(coupling, sizeof coupling, "L_chi up to %.4g", *std::max_element(L.begin(), L.end()));
    std::snprintf(text, sizeof text,
                  " (GPU, %s setup%s, %s sweep, Y_c rows %ld, %d colors, shared rows %d%s, %s; setup %.3f s: upload %.3f s, analysis %.3f s, factorization %.3f s, solves %.3f s, packing %.3f s "
                  "(%d components, %d packing colors), forward solves %.3f s, extraction %.3f s, blocks %.3f s, coloring %.3f s, arrangement %.3f s, power iteration %.3f s; sweeps %.3f s (waiting "
                  "%.3f s), balance %.3f s, download %.3f s; context %.3f s, not counted)",
                  gs.setup == GpuSetup::Device ? "device" : "host", factor && !factor->inertiaChecked() ? " (inertia not reported by cuDSS)" : "", sweepName(st.sweep), time.nnzY, time.colors,
                  time.sharedRows, time.sharedRows > 0 && gs.atomic_shared_rows ? " (atomic)" : "", coupling, time.setup(), time.upload, time.analysis, time.factorization, time.solve, time.packing,
                  time.components, time.packingColors, time.forward, time.extraction, time.blocks, time.coloring, time.arrangement, time.power, time.sweeps, time.waiting, time.balance, time.download,
                  time.context);
    res.status += text;
    if (timings) *timings = time;
    return res;
}

}  // namespace ffclib
