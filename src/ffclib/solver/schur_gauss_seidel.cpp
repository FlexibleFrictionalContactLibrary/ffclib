#include <ffclib/solver/schur_gauss_seidel.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <ffclib/coloring.hpp>
#include <ffclib/cone.hpp>
#include <ffclib/error.hpp>
#include <ffclib/parallel.hpp>
#include <ffclib/schur.hpp>
#include <ffclib/solver/local.hpp>
#include <ffclib/solver/nesterov.hpp>

namespace ffclib {

namespace {

const char* orderingName(Ordering ordering) {
    switch (ordering) {
        case Ordering::AMD:
            return "AMD";
        case Ordering::NestedDissection:
            return "nested dissection";
        case Ordering::METIS:
            return "METIS";
    }
    return "?";
}

double secondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void checkSettings(const Problem& pb, const SchurGaussSeidelSettings& st, const Solution* guess) {
    if (!(st.relaxation > 0 && st.relaxation < 2) || !(st.atol > 0) || !(st.rtol >= 0) || st.max_sweeps < 0 || st.refinement_steps < 0 || st.threads < 0 || st.interface_multiplicity < 1 ||
        !(st.step_bound > 0 && st.step_bound < 2) || st.power_iterations < 1)
        throw std::invalid_argument("ffclib Schur Gauss-Seidel: invalid settings");
    if (st.local_solver == LocalSolver::Exact && (st.sweep == Sweep::Relaxed || st.sweep == Sweep::Jacobi))
        throw std::invalid_argument("ffclib Schur Gauss-Seidel: the exact local solver needs a sequential or colored sweep");
    if (st.local_solver == LocalSolver::ProjectAlartCurnier && st.law != Law::Coulomb)
        throw std::invalid_argument("ffclib Schur Gauss-Seidel: Alart and Curnier's projections solve Coulomb's law only");
    if (guess && guess->r.size() != 3 * pb.nc()) throw std::invalid_argument("ffclib Schur Gauss-Seidel: the guess does not match the problem");
}

// The column blocks Y_c of all contacts (schur.hpp), stored on their rows, with W_cc and rho_c, and the operations of
// the sweeps on t = D^-1 Y r.
//
// Groups (arrange, coloring.hpp's GroupLayout): the contacts of a group are updated together. Their rows exclusive within
// the group are stored first; the shared rows of each group are listed with their entries (position, contact) in the
// order of the contacts, so that a row's sum over the group is formed by one thread in a fixed order. Without groups,
// or with groups of disjoint rows (an exact coloring), no row is shared and the positions keep their order.
class ContactBlocks {
   public:
    ContactBlocks(SchurComplement& schur, int nc) : m_inverseD(schur.inverseD()), m_offset(static_cast<std::size_t>(nc) + 1, 0), m_rho(nc), m_W(static_cast<std::size_t>(nc)) {
        LdltFactor::Columns Y;
        for (int c = 0; c < nc; ++c) {
            m_W[c] = schur.delassusBlock(c, &Y);
            const double lambdaMax = largestEigenvalue(m_W[c]);
            m_rho[c] = lambdaMax > 0 ? 1 / lambdaMax : 0;  // as contactRho() (error.hpp)
            m_row.insert(m_row.end(), Y.rows.data(), Y.rows.data() + Y.rows.size());
            m_value.insert(m_value.end(), Y.values.data(), Y.values.data() + Y.values.size());  // row major: 3 per row
            m_offset[c + 1] = static_cast<int>(m_row.size());
        }
        m_split.assign(m_offset.begin() + 1, m_offset.end());
    }

    // u_c = q_c + Y_c^T t (gather, over all rows of the contact).
    Eigen::Vector3d velocity(int c, const Vector& q, const Vector& t) const {
        Eigen::Vector3d u = q.segment<3>(3 * c);
        for (int p = m_offset[c]; p < m_offset[c + 1]; ++p) u.noalias() += t[m_row[p]] * yRow(p);
        return u;
    }

    // t += D^-1 Y_c dr on the exclusive rows of the contact (all its rows without groups or with an exact coloring).
    void scatter(int c, const Eigen::Vector3d& dr, Vector& t) const {
        for (int p = m_offset[c]; p < m_split[c]; ++p) t[m_row[p]] += m_inverseD[m_row[p]] * rowTimes(p, dr);
    }

    // y += Y_c x_c on the exclusive rows of the contact (without D^-1).
    void addExclusive(int c, const Vector& x, Vector& y) const {
        const Eigen::Vector3d xc = x.segment<3>(3 * c);
        if (xc.isZero(0)) return;
        for (int p = m_offset[c]; p < m_split[c]; ++p) y[m_row[p]] += rowTimes(p, xc);
    }

    // Shared row i (of all groups): y_j += s sum_(entries) y_p^T x_c, j its row, s = D^-1_jj (withInverseD) or 1.
    void addShared(int i, const Vector& x, Vector& y, bool withInverseD) const {
        double sum = 0;
        for (int e = m_sharedEntryStart[i]; e < m_sharedEntryStart[i + 1]; ++e) {
            const int c = m_sharedContact[e];
            sum += rowTimes(m_sharedPosition[e], x.segment<3>(3 * c));
        }
        const int j = m_sharedRow[i];
        y[j] += withInverseD ? m_inverseD[j] * sum : sum;
    }

    // Y_c^T x over all rows of the contact.
    Eigen::Vector3d gather(int c, const Vector& x) const {
        Eigen::Vector3d u = Eigen::Vector3d::Zero();
        for (int p = m_offset[c]; p < m_offset[c + 1]; ++p) u.noalias() += x[m_row[p]] * yRow(p);
        return u;
    }

    // Sets the rows of the contacts of group k to zero in y: the exclusive rows of each contact (in parallel inside an
    // OpenMP region) and the shared rows of the group.
    void clearGroupRows(int k, Vector& y) const {
        FFCLIB_OMP(omp for schedule(static))
        for (int c = m_groupStart[k]; c < m_groupStart[k + 1]; ++c)
            for (int p = m_offset[c]; p < m_split[c]; ++p) y[m_row[p]] = 0;
        FFCLIB_OMP(omp for schedule(static))
        for (int i = m_sharedStart[k]; i < m_sharedStart[k + 1]; ++i) y[m_sharedRow[i]] = 0;
    }

    // t = D^-1 Y r, computed from r (without the round-off of the scatters). Without groups the contacts are added in
    // their order. With groups, group by group: the exclusive rows contact by contact in parallel, then the shared rows
    // row by row in parallel. Every row receives its terms in a fixed order that does not depend on the threads: with
    // an exact coloring that of the contacts, as the sequential sum.
    Vector t(const Vector& r, [[maybe_unused]] int threads = 1) const {
        Vector y = Vector::Zero(m_inverseD.size());
        if (m_groupStart.empty()) {
            for (int c = 0; c + 1 < static_cast<int>(m_offset.size()); ++c) addExclusive(c, r, y);
            return m_inverseD.cwiseProduct(y);
        }
        FFCLIB_OMP(omp parallel num_threads(threads))
        for (int k = 0; k < groups(); ++k) {
            FFCLIB_OMP(omp for schedule(static))
            for (int c = m_groupStart[k]; c < m_groupStart[k + 1]; ++c) addExclusive(c, r, y);
            FFCLIB_OMP(omp for schedule(dynamic, kRowChunk))
            for (int i = m_sharedStart[k]; i < m_sharedStart[k + 1]; ++i) addShared(i, r, y, false);
        }
        return m_inverseD.cwiseProduct(y);
    }

    // Stores the blocks in the given layout (coloring.hpp): the contacts renumbered, the rows of each exclusive first.
    void arrange(const GroupLayout& layout) {
        std::vector<double> value(m_value.size());
        for (std::size_t p = 0; p < layout.source.size(); ++p)
            for (int i = 0; i < 3; ++i) value[3 * p + i] = m_value[3 * static_cast<std::size_t>(layout.source[p]) + i];
        Vector rho(m_rho.size());
        std::vector<Eigen::Matrix3d> W(m_W.size());
        for (std::size_t k = 0; k < layout.order.size(); ++k) {
            rho[static_cast<Eigen::Index>(k)] = m_rho[layout.order[k]];
            W[k] = m_W[layout.order[k]];
        }
        m_value.swap(value);
        m_rho.swap(rho);
        m_W.swap(W);
        m_offset = layout.offset;
        m_split = layout.split;
        m_row = layout.row;
        m_groupStart = layout.start;
        m_sharedStart = layout.sharedStart;
        m_sharedRow = layout.sharedRow;
        m_sharedEntryStart = layout.sharedEntryStart;
        m_sharedPosition = layout.sharedPosition;
        m_sharedContact = layout.sharedContact;
    }

    const Eigen::Matrix3d& W(int c) const { return m_W[c]; }
    const Vector& rho() const { return m_rho; }  // contactRho(W_cc) per contact, as contactRho(pb)
    std::size_t rows() const { return m_row.size(); }
    // The rows of the blocks: those of contact c are row()[offset()[c]], ..., row()[offset()[c + 1] - 1].
    const std::vector<int>& offset() const { return m_offset; }
    const std::vector<int>& row() const { return m_row; }
    int groups() const { return std::max(static_cast<int>(m_groupStart.size()) - 1, 0); }
    int groupBegin(int k) const { return m_groupStart[k]; }
    int groupEnd(int k) const { return m_groupStart[k + 1]; }
    // The shared rows of group k are sharedBegin(k), ..., sharedEnd(k) - 1 (indices for addShared).
    int sharedBegin(int k) const { return m_sharedStart[k]; }
    int sharedEnd(int k) const { return m_sharedStart[k + 1]; }
    int sharedRows() const { return m_sharedStart.back(); }
    std::size_t sharedEntries() const { return m_sharedContact.size(); }

    // Shared rows per chunk of a dynamically scheduled loop: their lengths differ widely (rows near the root of a rod's
    // elimination tree are shared by all its contacts).
    static constexpr int kRowChunk = 16;

   private:
    // Row p of the stacked blocks (row m_row[p] of some Y_c), and its product with x.
    Eigen::Map<const Eigen::Vector3d> yRow(int p) const { return Eigen::Map<const Eigen::Vector3d>(&m_value[3 * static_cast<std::size_t>(p)]); }
    double rowTimes(int p, const Eigen::Vector3d& x) const {
        const double* y = &m_value[3 * static_cast<std::size_t>(p)];
        return y[0] * x[0] + y[1] * x[1] + y[2] * x[2];
    }

    const Vector& m_inverseD;   // D^-1 of the factorization
    std::vector<int> m_offset;  // nc + 1, into m_row
    std::vector<int> m_split;   // nc: end of the exclusive rows of each contact
    std::vector<int> m_row;     // rows of the factorized matrix (permuted)
    std::vector<double> m_value;
    Vector m_rho;
    std::vector<Eigen::Matrix3d> m_W;
    // the groups as GroupLayout (coloring.hpp); m_groupStart empty: no groups
    std::vector<int> m_groupStart, m_sharedStart{0}, m_sharedRow, m_sharedEntryStart{0}, m_sharedPosition, m_sharedContact;
};

// One contact visit: the new r_c, and the natural map d of the stopping test at the state before it, for every local
// solver that of the projection step at the test step relaxation * rho_c (Coulomb's law with De Saxce's shift, or the
// convexified law). The update uses the step omega * rho_c (omega: the relaxation of the contact's group).
struct ContactUpdate {
    Eigen::Vector3d r, naturalMap;
};

ContactUpdate updateContact(const SchurGaussSeidelSettings& st, double omega, double mu, const Eigen::Matrix3d& W, double rho, const Eigen::Vector3d& r0, const Eigen::Vector3d& u) {
    const double step = st.relaxation * rho;
    Eigen::Vector3d uHat = u;
    if (st.law == Law::Coulomb) uHat[0] += mu * tangentialNorm(u[1], u[2]);
    ContactUpdate update;
    update.r = projectOntoFrictionCone(r0 - step * uHat, mu);
    update.naturalMap = (1 / step) * (r0 - update.r);  // as the GPU's projectionStep (contact_math.hpp)
    switch (st.local_solver) {
        case LocalSolver::ProjectSoc:
            if (omega != st.relaxation) update.r = projectOntoFrictionCone(r0 - omega * rho * uHat, mu);
            break;
        case LocalSolver::ProjectAlartCurnier:
            update.r = projectAlartCurnier(r0 - omega * rho * u, mu);
            break;
        case LocalSolver::Exact: {
            Eigen::Vector3d exact;
            if (solveLocal(W, u - W * r0, mu, st.law, r0, exact)) update.r = r0 + omega * (exact - r0);
            break;
        }
    }
    return update;
}

// The errors of a sweep: the largest excess of an error over its tolerance (velocity units; 0: every error within its
// tolerance, the sweep converged), and the largest absolute error for Nesterov's restart and the divergence test.
struct SweepError {
    double excess{0}, absolute{0};

    // A contact's natural map d at velocity u: normal and tangential part against atol + rtol |u_N| and
    // atol + rtol ||u_T||.
    void addContact(const Eigen::Vector3d& d, const Eigen::Vector3d& u, double atol, double rtol) {
        add(std::abs(d[0]), std::abs(u[0]), atol, rtol);
        add(tangentialNorm(d[1], d[2]), tangentialNorm(u[1], u[2]), atol, rtol);
    }

    void add(double error, double scale, double atol, double rtol) {
        excess = nanMax(excess, error - (atol + rtol * scale));
        absolute = nanMax(absolute, error);
    }

    // The errors of both (the maximum does not depend on the order: merged across threads).
    void merge(const SweepError& other) {
        excess = nanMax(excess, other.excess);
        absolute = nanMax(absolute, other.absolute);
    }
};

// One contact visit: gather, local update with relaxation omega, scatter on the contact's exclusive rows. Adds the
// error of the contact, sets `changed` if r_c changed, and with `dr` stores the change of r_c there (zero if none) for
// the shared rows. Contacts with W_cc = 0 keep their value.
void visitContact(int c, const Vector& mu, const SchurGaussSeidelSettings& st, double omega, const ContactBlocks& blocks, const Vector& q, Vector& r, Vector& t, Vector* dr, SweepError& error,
                  bool& changed) {
    if (dr) dr->segment<3>(3 * c).setZero();
    if (blocks.rho()[c] == 0) return;
    const Eigen::Vector3d u = blocks.velocity(c, q, t);
    const Eigen::Vector3d r0 = r.segment<3>(3 * c);
    const ContactUpdate update = updateContact(st, omega, mu[c], blocks.W(c), blocks.rho()[c], r0, u);
    error.addContact(update.naturalMap, u, st.atol, st.rtol);
    const Eigen::Vector3d change = update.r - r0;
    if (change.isZero(0)) return;
    r.segment<3>(3 * c) = update.r;
    blocks.scatter(c, change, t);
    if (dr) dr->segment<3>(3 * c) = change;
    changed = true;
}

// One Gauss-Seidel sweep over the contacts in their order, updating r and t; returns its errors and sets `changed` if an
// r_c changed.
SweepError sweep(const Vector& mu, const SchurGaussSeidelSettings& st, const ContactBlocks& blocks, const Vector& q, Vector& r, Vector& t, bool& changed) {
    SweepError error;
    for (int c = 0; c < mu.size(); ++c) visitContact(c, mu, st, st.relaxation, blocks, q, r, t, nullptr, error, changed);
    return error;
}

// One sweep group by group (Sweep::Colored, Relaxed, Jacobi), group k with relaxation omega[k]. The contacts of a group
// are updated in parallel from the same t on the rows they share: each gathers, updates r_c and scatters on its
// exclusive rows (no other contact of the group reads or writes them), storing its change in dr; then the shared rows
// of the group are updated row by row in parallel, t_j += D^-1_jj sum_c y_cj^T dr_c in the order of the contacts. The
// iterates do not depend on the threads. Each thread collects its own errors; the barriers order the phases.
SweepError groupSweep(const Vector& mu, const SchurGaussSeidelSettings& st, const ContactBlocks& blocks, const std::vector<double>& omega, [[maybe_unused]] int threads, const Vector& q, Vector& r,
                      Vector& t, Vector& dr, bool& changed) {
    SweepError error;
    bool anyChanged = false;
    FFCLIB_OMP(omp parallel num_threads(threads)) {
        SweepError threadError;
        bool threadChanged = false;
        for (int k = 0; k < blocks.groups(); ++k) {
            const bool shared = blocks.sharedBegin(k) < blocks.sharedEnd(k);
            FFCLIB_OMP(omp for schedule(static))
            for (int c = blocks.groupBegin(k); c < blocks.groupEnd(k); ++c) visitContact(c, mu, st, omega[k], blocks, q, r, t, shared ? &dr : nullptr, threadError, threadChanged);
            if (shared) {
                FFCLIB_OMP(omp for schedule(dynamic, ContactBlocks::kRowChunk))
                for (int i = blocks.sharedBegin(k); i < blocks.sharedEnd(k); ++i) blocks.addShared(i, dr, t, true);
            }
        }
        FFCLIB_OMP(omp critical) {
            error.merge(threadError);
            anyChanged = anyChanged || threadChanged;
        }
    }
    changed = changed || anyChanged;
    return error;
}

// L_chi = lambda_max(P^1/2 W_chi,chi P^1/2), P = diag(rho_c I_3), of every group whose contacts share rows, by at most
// `iterations` steps of the power iteration from a fixed start vector; 1 for the other groups (W_chi,chi block diagonal,
// rho_c = 1 / lambda_max(W_cc)). W_chi,chi z = Y_chi^T D^-1 Y_chi z with the operations of the group sweep (exclusive
// rows per contact, shared rows per row) and per-thread partial sums added in thread order: the result depends on the
// number of threads only through rounding.
std::vector<double> groupLipschitz(const ContactBlocks& blocks, int rows, int iterations, int threads) {
    const Eigen::Index n3 = blocks.rho().size() * 3;
    std::vector<double> L(static_cast<std::size_t>(blocks.groups()), 1.0);
    const Vector sqrtRho = blocks.rho().cwiseSqrt();
    Vector z = powerIterationStart(n3), s = Vector::Zero(n3), w = Vector::Zero(n3), x = Vector::Zero(rows);
    std::vector<double> partial(2 * static_cast<std::size_t>(threads));
    // sum over the threads of a partial, in thread order
    auto total = [&](int which) {
        double sum = 0;
        for (int k = 0; k < threads; ++k) sum += partial[2 * static_cast<std::size_t>(k) + which];
        return sum;
    };
    for (int k = 0; k < blocks.groups(); ++k) {
        if (blocks.sharedBegin(k) == blocks.sharedEnd(k)) continue;
        const Eigen::Index begin = 3 * static_cast<Eigen::Index>(blocks.groupBegin(k)), size = 3 * static_cast<Eigen::Index>(blocks.groupEnd(k)) - begin;
        z.segment(begin, size).normalize();
        double lambda = 0;
        for (int it = 0; it < iterations; ++it) {
            std::fill(partial.begin(), partial.end(), 0.0);
            FFCLIB_OMP(omp parallel num_threads(threads)) {
                const int me = threadIndex();
                FFCLIB_OMP(omp for schedule(static))
                for (int c = blocks.groupBegin(k); c < blocks.groupEnd(k); ++c) {
                    s.segment<3>(3 * c) = sqrtRho[c] * z.segment<3>(3 * c);
                    blocks.scatter(c, s.segment<3>(3 * c), x);
                }
                FFCLIB_OMP(omp for schedule(dynamic, ContactBlocks::kRowChunk))
                for (int i = blocks.sharedBegin(k); i < blocks.sharedEnd(k); ++i) blocks.addShared(i, s, x, true);
                FFCLIB_OMP(omp for schedule(static))
                for (int c = blocks.groupBegin(k); c < blocks.groupEnd(k); ++c) {
                    w.segment<3>(3 * c) = sqrtRho[c] * blocks.gather(c, x);
                    partial[2 * static_cast<std::size_t>(me)] += z.segment<3>(3 * c).dot(w.segment<3>(3 * c));
                    partial[2 * static_cast<std::size_t>(me) + 1] += w.segment<3>(3 * c).squaredNorm();
                }
                blocks.clearGroupRows(k, x);
            }
            const double next = total(0), norm = std::sqrt(total(1));
            const bool done = it > 0 && next - lambda <= kPowerTolerance * next;
            lambda = next;
            if (done || !(norm > 0)) break;
            z.segment(begin, size) = w.segment(begin, size) / norm;
        }
        L[k] = lambda;
    }
    return L;
}

// Wall times of the parts of a solve (seconds).
struct Timings {
    double analysis{0}, factorization{0}, blocks{0}, coloring{0}, power{0}, sweeps{0}, balance{0};
    double setup() const { return analysis + factorization + blocks + coloring + power; }
};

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

// " (ordering, nnz L, height, rows of the Y_c, setup time: its parts; groups; sweeps and balance time)" for the status.
// nnz L counts the entries of L below its unit diagonal. Y_c = L^-1 P Hh_c (n x 3) is stored on its nonzero rows, 3
// values each; "Y_c rows" is their number summed over the contacts, followed by the mean per contact.
std::string statistics(const SchurGaussSeidelSettings& st, const LdltFactor& factor, const ContactBlocks& blocks, int nc, const Coloring& coloring, const std::vector<double>& L, int threads,
                       const Timings& time) {
    char text[768];
    int length = std::snprintf(text, sizeof text, " (%s, nnz L %ld, height %d, Y_c rows %zu (%.1f per contact), setup %.3f s: analysis %.3f s, factorization %.3f s, contact blocks %.3f s",
                               orderingName(st.ordering), factor.nonZeros(), factor.height(), blocks.rows(), nc > 0 ? static_cast<double>(blocks.rows()) / nc : 0.0, time.setup(), time.analysis,
                               time.factorization, time.blocks);
    if (st.sweep != Sweep::Sequential) {
        int largest = 0, smallest = nc;
        for (int k = 0; k < coloring.colors(); ++k) {
            largest = std::max(largest, coloring.start[k + 1] - coloring.start[k]);
            smallest = std::min(smallest, coloring.start[k + 1] - coloring.start[k]);
        }
        if (st.sweep != Sweep::Jacobi) length += std::snprintf(text + length, sizeof text - length, ", coloring %.3f s", time.coloring);
        if (st.sweep != Sweep::Colored) length += std::snprintf(text + length, sizeof text - length, ", power iteration %.3f s", time.power);
        length += std::snprintf(text + length, sizeof text - length, "; %s sweep, %d threads, ", sweepName(st.sweep), threads);
        if (st.sweep == Sweep::Colored)
            length += std::snprintf(text + length, sizeof text - length, "%d colors (at least %d)", coloring.colors(), coloring.maxMultiplicity);
        else if (st.sweep == Sweep::Relaxed)
            length += std::snprintf(text + length, sizeof text - length, "%d colors (%d interface rows shared by more than %d contacts)", coloring.colors(), coloring.interfaceRows,
                                    st.interface_multiplicity);
        else
            length += std::snprintf(text + length, sizeof text - length, "one group");
        length += std::snprintf(text + length, sizeof text - length, ", contacts per color %d to %d", coloring.colors() > 0 ? smallest : 0, largest);
        if (st.sweep != Sweep::Colored) {
            const double largestL = L.empty() ? 0 : *std::max_element(L.begin(), L.end());
            length += std::snprintf(text + length, sizeof text - length, ", shared rows %d (%zu entries), L_chi up to %.4g", blocks.sharedRows(), blocks.sharedEntries(), largestL);
        }
    }
    std::snprintf(text + length, sizeof text - length, "; sweeps %.3f s, balance %.3f s)", time.sweeps, time.balance);
    return text;
}

// The per-contact entries (`size` per contact) of x in the given order of the contacts: entry k is that of contact
// order[k] (toOrder), or the inverse (fromOrder).
Vector toOrder(const Vector& x, const std::vector<int>& order, int size) {
    Vector out(x.size());
    for (std::size_t k = 0; k < order.size(); ++k) out.segment(size * static_cast<Eigen::Index>(k), size) = x.segment(size * order[k], size);
    return out;
}
Vector fromOrder(const Vector& x, const std::vector<int>& order, int size) {
    Vector out(x.size());
    for (std::size_t k = 0; k < order.size(); ++k) out.segment(size * order[k], size) = x.segment(size * static_cast<Eigen::Index>(k), size);
    return out;
}

}  // namespace

Vector powerIterationStart(Eigen::Index size) {
    Vector z(size);
    std::uint32_t state = 1;  // the linear congruential generator of Numerical Recipes
    for (Eigen::Index i = 0; i < size; ++i) {
        state = 1664525u * state + 1013904223u;
        z[i] = static_cast<double>(state) / 4294967296.0 - 0.5;
    }
    return z;
}

Result schurGaussSeidel(const Problem& pb, const SchurGaussSeidelSettings& st, const Solution* guess) {
    const auto start = std::chrono::steady_clock::now();
    checkSettings(pb, st, guess);
    Timings time;

    // K factorized, the contact blocks, and q = H^T v_0 + w with v_0 the velocity of r = 0, so that u = q + Y^T t.
    SchurComplement schur(pb, st.ordering);
    time.analysis = schur.factor().analysisSeconds();
    time.factorization = schur.factor().factorizationSeconds();
    auto partStart = std::chrono::steady_clock::now();
    ContactBlocks blocks(schur, pb.nc());
    const Vector rho = blocks.rho();  // in the order of the problem, for the errors
    Vector q = pb.w + pb.H.transpose() * schur.balance(Vector::Zero(3 * pb.nc()), 0).v;
    time.blocks = secondsSince(partStart);

    // The group sweeps renumber the contacts group by group (blocks, q, mu, r), so that each group is a contiguous range
    // of them in memory; r is returned in the problem's order.
    partStart = std::chrono::steady_clock::now();
    const bool grouped = st.sweep != Sweep::Sequential;
    const int n = schur.factor().size();
    Coloring coloring;
    if (st.sweep == Sweep::Colored) coloring = colorContacts(blocks.offset(), blocks.row(), n);
    if (st.sweep == Sweep::Relaxed) coloring = colorContacts(blocks.offset(), blocks.row(), n, st.interface_multiplicity);
    if (st.sweep == Sweep::Jacobi) {
        coloring.order.resize(static_cast<std::size_t>(pb.nc()));
        std::iota(coloring.order.begin(), coloring.order.end(), 0);
        coloring.start = {0, pb.nc()};
    }
    const int threads = grouped ? threadCount(st.threads) : 1;
    Vector mu = pb.mu;
    if (grouped) {
        blocks.arrange(groupLayout(blocks.offset(), blocks.row(), n, coloring.order, coloring.start));
        q = toOrder(q, coloring.order, 3);
        mu = toOrder(mu, coloring.order, 1);
    }
    time.coloring = secondsSince(partStart);

    // The relaxation of each group: omega for groups of disjoint rows, min(omega, step_bound / L_chi) for the others.
    partStart = std::chrono::steady_clock::now();
    std::vector<double> L, omega(static_cast<std::size_t>(blocks.groups()), st.relaxation);
    if (st.sweep == Sweep::Relaxed || st.sweep == Sweep::Jacobi) {
        L = groupLipschitz(blocks, n, st.power_iterations, threads);
        for (int k = 0; k < blocks.groups(); ++k)
            if (blocks.sharedBegin(k) < blocks.sharedEnd(k) && L[k] > 0) omega[k] = std::min(st.relaxation, st.step_bound / L[k]);
    }
    time.power = secondsSince(partStart);

    partStart = std::chrono::steady_clock::now();
    Result res;
    Solution& s = res.solution;
    s.r = guess ? guess->r : Vector::Zero(3 * pb.nc());
    if (grouped) s.r = toOrder(s.r, coloring.order, 3);
    Vector t = blocks.t(s.r, threads);
    Vector dr = blocks.sharedRows() > 0 ? Vector::Zero(3 * pb.nc()) : Vector();
    Nesterov nesterov(st.nesterov, {&s.r}, {&t}, threads);
    bool fresh = true;  // t was computed from r, not accumulated by scatters or extrapolated
    double firstError = 0;
    res.status = "sweep limit";
    while (res.iterations < st.max_sweeps) {
        const bool freshAtStart = fresh;
        nesterov.beforeSweep();
        bool changed = false;
        const SweepError error = grouped ? groupSweep(mu, st, blocks, omega, threads, q, s.r, t, dr, changed) : sweep(mu, st, blocks, q, s.r, t, changed);
        ++res.iterations;
        if (res.iterations == 1) firstError = error.absolute;
        if (changed) fresh = false;
        if (std::isnan(error.excess) || diverged(error.absolute, firstError)) {
            res.status = "diverged";
            break;
        }
        if (error.excess == 0) {
            if (freshAtStart) {
                res.converged = true;
                res.status = "converged";
                break;
            }
            t = blocks.t(s.r, threads);  // confirm from the exact t, without momentum
            nesterov.reset();
            fresh = true;
            continue;
        }
        nesterov.afterSweep(error.absolute);
        if (nesterov.extrapolated()) fresh = false;
    }
    nesterov.finish();
    if (grouped) s.r = fromOrder(s.r, coloring.order, 3);
    time.sweeps = secondsSince(partStart);

    partStart = std::chrono::steady_clock::now();
    s = schur.balance(s.r, st.refinement_steps);
    time.balance = secondsSince(partStart);
    res.seconds = secondsSince(start);
    res.errors = errors(pb, s, rho);
    res.status += statistics(st, schur.factor(), blocks, pb.nc(), coloring, L, threads, time);
    return res;
}

}  // namespace ffclib
