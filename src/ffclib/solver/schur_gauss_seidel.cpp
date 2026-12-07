#include <ffclib/solver/schur_gauss_seidel.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include <ffclib/cone.hpp>
#include <ffclib/error.hpp>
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

void checkSettings(const SchurGaussSeidelSettings& st) {
    if (!(st.relaxation > 0 && st.relaxation < 2) || !(st.atol > 0) || !(st.rtol >= 0) || st.max_sweeps < 0 || st.refinement_steps < 0)
        throw std::invalid_argument("ffclib Schur Gauss-Seidel: invalid settings");
    if (st.local_solver == LocalSolver::ProjectAlartCurnier && st.law != Law::Coulomb)
        throw std::invalid_argument("ffclib Schur Gauss-Seidel: Alart and Curnier's projections solve Coulomb's law only");
}

void checkGuess(const Problem& pb, const Solution* guess) {
    if (guess && guess->r.size() != 3 * pb.nc()) throw std::invalid_argument("ffclib Schur Gauss-Seidel: the guess does not match the problem");
}

// The column blocks Y_c of all contacts (schur.hpp), stored on their rows, with W_cc and rho_c, and the two operations
// of a contact visit on t = D^-1 Y r.
class ContactBlocks {
   public:
    ContactBlocks(SchurComplement& schur, int nc) : m_inverseD(schur.inverseD()), m_offset(Eigen::VectorXi::Zero(nc + 1)), m_rho(nc), m_W(static_cast<std::size_t>(nc)) {
        LdltFactor::Columns Y;
        for (int c = 0; c < nc; ++c) {
            m_W[c] = schur.delassusBlock(c, &Y);
            const double lambdaMax = largestEigenvalue(m_W[c]);
            m_rho[c] = lambdaMax > 0 ? 1 / lambdaMax : 0;  // as contactRho() (error.hpp)
            m_row.insert(m_row.end(), Y.rows.data(), Y.rows.data() + Y.rows.size());
            m_value.insert(m_value.end(), Y.values.data(), Y.values.data() + Y.values.size());  // row major: 3 per row
            m_offset[c + 1] = static_cast<int>(m_row.size());
        }
    }

    // u_c = q_c + Y_c^T t (gather).
    Eigen::Vector3d velocity(int c, const Vector& q, const Vector& t) const {
        Eigen::Vector3d u = q.segment<3>(3 * c);
        for (int p = m_offset[c]; p < m_offset[c + 1]; ++p) u.noalias() += t[m_row[p]] * yRow(p);
        return u;
    }

    // t += D^-1 Y_c dr (scatter).
    void scatter(int c, const Eigen::Vector3d& dr, Vector& t) const {
        for (int p = m_offset[c]; p < m_offset[c + 1]; ++p) t[m_row[p]] += m_inverseD[m_row[p]] * rowTimes(p, dr);
    }

    // t = D^-1 Y r = D^-1 sum_c Y_c r_c, computed from r (without the round-off of the scatters).
    Vector t(const Vector& r) const {
        Vector y = Vector::Zero(m_inverseD.size());
        for (int c = 0; c + 1 < m_offset.size(); ++c) {
            const Eigen::Vector3d rc = r.segment<3>(3 * c);
            if (rc.isZero(0)) continue;
            for (int p = m_offset[c]; p < m_offset[c + 1]; ++p) y[m_row[p]] += rowTimes(p, rc);
        }
        return m_inverseD.cwiseProduct(y);
    }

    const Eigen::Matrix3d& W(int c) const { return m_W[c]; }
    const Vector& rho() const { return m_rho; }  // contactRho(W_cc) per contact, as contactRho(pb)
    std::size_t rows() const { return m_row.size(); }

   private:
    // Row p of the stacked blocks (row m_row[p] of some Y_c), and its product with x.
    Eigen::Map<const Eigen::Vector3d> yRow(int p) const { return Eigen::Map<const Eigen::Vector3d>(&m_value[3 * static_cast<std::size_t>(p)]); }
    double rowTimes(int p, const Eigen::Vector3d& x) const {
        const double* y = &m_value[3 * static_cast<std::size_t>(p)];
        return y[0] * x[0] + y[1] * x[1] + y[2] * x[2];
    }

    const Vector& m_inverseD;  // D^-1 of the factorization
    Eigen::VectorXi m_offset;  // nc + 1, into m_row
    std::vector<int> m_row;    // rows of the factorized matrix (permuted)
    std::vector<double> m_value;
    Vector m_rho;
    std::vector<Eigen::Matrix3d> m_W;
};

// One contact visit: the new r_c, and the natural map d of the stopping test at the state before it, for every local
// solver that of the projection step (Coulomb's law with De Saxce's shift, or the convexified law).
struct ContactUpdate {
    Eigen::Vector3d r, naturalMap;
};

ContactUpdate updateContact(const SchurGaussSeidelSettings& st, double mu, const Eigen::Matrix3d& W, double rho, const Eigen::Vector3d& r0, const Eigen::Vector3d& u) {
    const double step = st.relaxation * rho;
    Eigen::Vector3d uHat = u;
    if (st.law == Law::Coulomb) uHat[0] += mu * std::hypot(u[1], u[2]);
    ContactUpdate update;
    update.r = projectOntoFrictionCone(r0 - step * uHat, mu);
    update.naturalMap = (r0 - update.r) / step;
    switch (st.local_solver) {
        case LocalSolver::ProjectSoc:
            break;
        case LocalSolver::ProjectAlartCurnier:
            update.r = projectAlartCurnier(r0 - step * u, mu);
            break;
        case LocalSolver::Exact: {
            Eigen::Vector3d exact;
            if (solveLocal(W, u - W * r0, mu, st.law, r0, exact)) update.r = r0 + st.relaxation * (exact - r0);
            break;
        }
    }
    return update;
}

// The errors of a sweep: the largest relative to its tolerance (<= 1: converged), and the largest absolute one
// (velocity units) for Nesterov's restart, since the relative one saturates at 1 / rtol where an error is as large as
// its scale.
struct SweepError {
    double relative{0}, absolute{0};

    // A contact's natural map d at velocity u: normal and tangential part against atol + rtol |u_N| and
    // atol + rtol ||u_T||.
    void addContact(const Eigen::Vector3d& d, const Eigen::Vector3d& u, double atol, double rtol) {
        add(std::abs(d[0]), std::abs(u[0]), atol, rtol);
        add(std::hypot(d[1], d[2]), std::hypot(u[1], u[2]), atol, rtol);
    }

    void add(double error, double scale, double atol, double rtol) {
        relative = nanMax(relative, error / (atol + rtol * scale));
        absolute = nanMax(absolute, error);
    }
};

// One Gauss-Seidel sweep over the contacts, updating r and t; returns its errors and sets `changed` if an r_c changed.
// Contacts with W_cc = 0 keep their value.
SweepError sweep(const Problem& pb, const SchurGaussSeidelSettings& st, const ContactBlocks& blocks, const Vector& q, Vector& r, Vector& t, bool& changed) {
    SweepError error;
    for (int c = 0; c < pb.nc(); ++c) {
        if (blocks.rho()[c] == 0) continue;
        const Eigen::Vector3d u = blocks.velocity(c, q, t);
        const Eigen::Vector3d r0 = r.segment<3>(3 * c);
        const ContactUpdate update = updateContact(st, pb.mu[c], blocks.W(c), blocks.rho()[c], r0, u);
        error.addContact(update.naturalMap, u, st.atol, st.rtol);
        const Eigen::Vector3d change = update.r - r0;
        if (change.isZero(0)) continue;
        r.segment<3>(3 * c) = update.r;
        blocks.scatter(c, change, t);
        changed = true;
    }
    return error;
}

// " (ordering, nnz L, height, nnz Y, rows per contact, setup time, whether the analysis was reused)" for the status.
std::string statistics(Ordering ordering, const LdltFactor& factor, const ContactBlocks& blocks, int nc, double setupSeconds, bool reused) {
    char text[256];
    std::snprintf(text, sizeof text, " (%s, nnz L %ld, height %d, nnz Y %zu = %.1f rows per contact, setup %.3f s, %s)", orderingName(ordering), factor.nonZeros(), factor.height(), blocks.rows(),
                  nc > 0 ? static_cast<double>(blocks.rows()) / nc : 0.0, setupSeconds, reused ? "analysis reused" : "new analysis");
    return text;
}

}  // namespace

SchurGaussSeidel::SchurGaussSeidel(const SchurGaussSeidelSettings& settings) : m_settings(settings) {
    checkSettings(m_settings);
}

Result SchurGaussSeidel::solve(const Problem& pb, const Solution* guess) {
    const auto start = std::chrono::steady_clock::now();
    auto secondsSinceStart = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
    const SchurGaussSeidelSettings& st = m_settings;
    checkGuess(pb, guess);

    // K factorized (with the last analysis if K kept its pattern), the contact blocks, and q = H^T v_0 + w with v_0 the
    // velocity of r = 0, so that u = q + Y^T t.
    bool reused = false;
    if (m_schur)
        reused = m_schur->refactorize(pb);
    else
        m_schur.emplace(pb, st.ordering);
    SchurComplement& schur = *m_schur;
    const ContactBlocks blocks(schur, pb.nc());
    const Vector q = pb.w + pb.H.transpose() * schur.balance(Vector::Zero(3 * pb.nc()), 0).v;
    const double setupSeconds = secondsSinceStart();

    Result res;
    Solution& s = res.solution;
    s.r = guess ? guess->r : Vector::Zero(3 * pb.nc());
    Vector t = blocks.t(s.r);
    Nesterov nesterov(st.nesterov, {&s.r}, {&t});
    bool fresh = true;  // t was computed from r, not accumulated by scatters or extrapolated
    res.status = "sweep limit";
    while (res.iterations < st.max_sweeps) {
        const bool freshAtStart = fresh;
        nesterov.beforeSweep();
        bool changed = false;
        const SweepError error = sweep(pb, st, blocks, q, s.r, t, changed);
        ++res.iterations;
        if (changed) fresh = false;
        if (std::isnan(error.relative)) {
            res.status = "diverged (NaN)";
            break;
        }
        if (error.relative <= 1) {
            if (freshAtStart) {
                res.converged = true;
                res.status = "converged";
                break;
            }
            t = blocks.t(s.r);  // confirm from the exact t, without momentum
            nesterov.reset();
            fresh = true;
            continue;
        }
        nesterov.afterSweep(error.absolute);
        if (nesterov.extrapolated()) fresh = false;
    }
    nesterov.finish();

    s = schur.balance(s.r, st.refinement_steps);
    res.seconds = secondsSinceStart();
    res.errors = errors(pb, s, blocks.rho());
    res.status += statistics(st.ordering, schur.factor(), blocks, pb.nc(), setupSeconds, reused);
    return res;
}

Result schurGaussSeidel(const Problem& pb, const SchurGaussSeidelSettings& settings, const Solution* guess) {
    return SchurGaussSeidel(settings).solve(pb, guess);
}

}  // namespace ffclib
