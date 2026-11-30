#include <ffclib/solver/schur_gauss_seidel.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

#include <ffclib/cone.hpp>
#include <ffclib/schur.hpp>
#include <ffclib/solver/local.hpp>

namespace ffclib {

namespace {

// Maximum that keeps NaN (std::max may drop it).
double nanMax(double a, double b) {
    return std::isnan(a) || std::isnan(b) ? std::numeric_limits<double>::quiet_NaN() : std::max(a, b);
}

// The column blocks Y_c of all contacts (schur.hpp), stacked: rows and 3 values per row, plus rho_c.
struct ContactBlocks {
    std::vector<int> offset;         // nc + 1, into row
    std::vector<int> row;            // permuted indices of K
    std::vector<double> value;       // 3 per row
    std::vector<double> rho;         // nc, 1 / lambda_max(W_cc), 0 if W_cc = 0
    std::vector<Eigen::Matrix3d> W;  // nc, W_cc
};

ContactBlocks contactBlocks(int nc, SchurComplement& schur) {
    ContactBlocks blocks;
    blocks.offset.assign(static_cast<std::size_t>(nc) + 1, 0);
    blocks.rho.assign(static_cast<std::size_t>(nc), 0);
    blocks.W.resize(static_cast<std::size_t>(nc));
    std::vector<int> rows;
    std::vector<double> values;
    for (int c = 0; c < nc; ++c) {
        schur.contactBlock(c, rows, values);
        blocks.W[c] = delassusBlock(rows, values, schur.inverseD());
        blocks.rho[c] = contactStep(blocks.W[c]);
        blocks.row.insert(blocks.row.end(), rows.begin(), rows.end());
        blocks.value.insert(blocks.value.end(), values.begin(), values.end());
        blocks.offset[c + 1] = static_cast<int>(blocks.row.size());
    }
    return blocks;
}

// t = D^-1 Y r.
Vector scatterAll(const ContactBlocks& blocks, const Vector& Dinv, const Vector& r) {
    Vector t = Vector::Zero(Dinv.size());
    for (std::size_t c = 0; c + 1 < blocks.offset.size(); ++c) {
        const Eigen::Vector3d rc = r.segment<3>(3 * static_cast<Eigen::Index>(c));
        if (rc.isZero(0)) continue;
        for (int p = blocks.offset[c]; p < blocks.offset[c + 1]; ++p) {
            const double* y = &blocks.value[3 * static_cast<std::size_t>(p)];
            t[blocks.row[p]] += Dinv[blocks.row[p]] * (y[0] * rc[0] + y[1] * rc[1] + y[2] * rc[2]);
        }
    }
    return t;
}

}  // namespace

Result schurGaussSeidel(const Problem& pb, const SchurGaussSeidelSettings& st, const Solution* guess) {
    const auto start = std::chrono::steady_clock::now();
    const int nc = pb.nc();
    if (!(st.relaxation > 0 && st.relaxation < 2) || !(st.atol > 0) || !(st.rtol >= 0) || st.max_sweeps < 0 || !(st.regularization >= 0) || st.refinement_steps < 0)
        throw std::invalid_argument("ffclib Schur Gauss-Seidel: invalid settings");
    if (guess && guess->r.size() != 3 * nc) throw std::invalid_argument("ffclib Schur Gauss-Seidel: the guess does not match the problem");

    SchurComplement schur(pb, st.regularization);
    const ContactBlocks blocks = contactBlocks(nc, schur);
    const Vector& Dinv = schur.inverseD();

    Result res;
    Solution& s = res.solution;
    s.r = guess ? guess->r : Vector::Zero(3 * nc);
    Vector q = pb.w;  // u = W r + q
    q.noalias() += pb.H.transpose() * schur.balance(Vector::Zero(3 * nc), 0).v;
    Vector t = scatterAll(blocks, Dinv, s.r);

    // Largest error of the sweep, relative to its tolerance (<= 1: converged).
    auto relative = [&](double error, double scale) { return error / (st.atol + st.rtol * scale); };
    int sweep = 0;
    bool fresh = true;  // t was computed from r, not accumulated by scatters
    res.status = "sweep limit";
    while (sweep < st.max_sweeps) {
        const bool freshAtStart = fresh;
        double worst = 0;
        for (int c = 0; c < nc; ++c) {
            if (blocks.rho[c] == 0) continue;
            const int first = blocks.offset[c], last = blocks.offset[c + 1];
            Eigen::Vector3d u = q.segment<3>(3 * c);
            for (int p = first; p < last; ++p) u.noalias() += t[blocks.row[p]] * Eigen::Map<const Eigen::Vector3d>(&blocks.value[3 * static_cast<std::size_t>(p)]);
            const double step = st.relaxation * blocks.rho[c];
            const Eigen::Vector3d r0 = s.r.segment<3>(3 * c);
            Eigen::Vector3d uHat = u;
            if (st.law == Law::Coulomb) uHat[0] += pb.mu[c] * std::hypot(u[1], u[2]);
            Eigen::Vector3d rc = projectOntoCone(r0 - step * uHat, pb.mu[c]);
            const Eigen::Vector3d d = (r0 - rc) / step;
            worst = nanMax(worst, relative(std::abs(d[0]), std::abs(u[0])));
            worst = nanMax(worst, relative(std::hypot(d[1], d[2]), std::hypot(u[1], u[2])));
            if (st.local_solver == LocalSolver::Exact) {
                Eigen::Vector3d exact;
                if (solveLocal(blocks.W[c], u - blocks.W[c] * r0, pb.mu[c], st.law, r0, exact)) rc = r0 + st.relaxation * (exact - r0);
            }
            const Eigen::Vector3d change = rc - r0;
            if (change.isZero(0)) continue;
            s.r.segment<3>(3 * c) = rc;
            fresh = false;
            for (int p = first; p < last; ++p) {
                const double* y = &blocks.value[3 * static_cast<std::size_t>(p)];
                t[blocks.row[p]] += Dinv[blocks.row[p]] * (y[0] * change[0] + y[1] * change[1] + y[2] * change[2]);
            }
        }
        ++sweep;
        if (std::isnan(worst)) {
            res.status = "diverged (NaN)";
            break;
        }
        if (worst <= 1) {
            if (freshAtStart) {
                res.converged = true;
                res.status = "converged";
                break;
            }
            t = scatterAll(blocks, Dinv, s.r);  // confirm from the exact t
            fresh = true;
        }
    }
    res.iterations = sweep;
    s = schur.balance(s.r, st.refinement_steps);
    res.errors = errors(pb, s);

    char stats[128];
    std::snprintf(stats, sizeof stats, " (nnz L %ld, nnz Y %zu = %.1f rows per contact)", schur.factorNonZeros(), blocks.row.size(), nc > 0 ? static_cast<double>(blocks.row.size()) / nc : 0.0);
    res.status += stats;
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return res;
}

}  // namespace ffclib
