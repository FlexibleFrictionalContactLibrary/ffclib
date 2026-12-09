// The conic solvers:
//   1. the cone program: at a candidate (v, r, lambda) its stationarity and slack rows are the problem's
//      equations (the contact rows scaled by sigma_c = sqrt(rho_c)), and solutionFromConeProgram() recovers the
//      candidate; its dual program (dualProgram()) has the stationarity and z_K as rows, the same objective, and
//      gives the candidate from its variables; the same for the reduced dual (reducedDualProgram());
//   2. every built solver (Clarabel, SCS, QOCO, ConicXX, cuOpt) on the closed-form point mass (convexified law) and on a random
//      feasible problem, with the primal, the dual and the reduced dual program (cuOpt: both dual programs; the primal
//      throws std::invalid_argument). A solver without a solution because of its platform (cuOpt without GPU) is skipped.

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <ffclib/solver/conic/cone_program.hpp>
#include <ffclib/solver/solver.hpp>
#ifdef FFCLIB_WITH_CLARABEL
#include <ffclib/solver/conic/clarabel.hpp>
#endif
#ifdef FFCLIB_WITH_SCS
#include <ffclib/solver/conic/scs.hpp>
#endif
#ifdef FFCLIB_WITH_QOCO
#include <ffclib/solver/conic/qoco.hpp>
#endif
#ifdef FFCLIB_WITH_CONICXX
#include <ffclib/solver/conic/conicxx.hpp>
#endif
#ifdef FFCLIB_WITH_CUOPT
#include <ffclib/solver/conic/cuopt.hpp>
#endif

#include "common.hpp"

namespace {

using test::expect;

double maxDiff(const ffclib::Vector& a, const ffclib::Vector& b) {
    return a.size() == b.size() ? (a - b).lpNorm<Eigen::Infinity>() : 1;
}

void testConeProgram() {
    const ffclib::Record rec = test::randomRecord(3, 7, 6, true, true, 3);
    const ffclib::Problem& pb = rec.problem;
    const int nv = pb.nv(), nb = pb.nb(), npi = nb / 2;  // the first half of the rows is compliant
    ffclib::Vector v = rec.solution->v, r = rec.solution->r, lambda = rec.solution->lambda;
    std::vector<int> frictionless, frictional;
    for (int c = 0; c < pb.nc(); ++c) {
        (pb.mu[c] > 0 ? frictional : frictionless).push_back(c);
        if (pb.mu[c] == 0) r.segment<2>(3 * c + 1).setZero();
    }

    const ffclib::Vector rho = ffclib::contactRho(pb);
    const ffclib::ConeProgram cp = ffclib::coneProgram(pb, rho);
    const int rows = nb + static_cast<int>(frictionless.size() + 3 * frictional.size());
    expect(cp.P.cols() == nv + npi && cp.A.rows() == rows && cp.dims.zero == nb && cp.dims.nonneg == static_cast<int>(frictionless.size()) && cp.dims.soc == std::vector<int>(frictional.size(), 3),
           "cone program: sizes");

    const ffclib::Vector sigma = rho.cwiseSqrt();
    expect(cp.sigma.size() == pb.nc() && maxDiff(cp.sigma, sigma) == 0 && (sigma.array() > 0).all(), "cone program: contact scales sqrt(rho_c)");

    // x = (v, pi = lambda of the compliant rows), z = (-lambda, S_c^-1 r_c / sigma_c).
    ffclib::Vector x(nv + npi), z(rows);
    x << v, lambda.head(npi);
    z.head(nb) = -lambda;
    int row = nb;
    for (int c : frictionless) z[row++] = r[3 * c] / sigma[c];
    for (int c : frictional) {
        z.segment<3>(row) << r[3 * c], r[3 * c + 1] / pb.mu[c], r[3 * c + 2] / pb.mu[c];
        z.segment<3>(row) /= sigma[c];
        row += 3;
    }
    const ffclib::CSC P = cp.P.selfadjointView<Eigen::Upper>();
    const ffclib::Vector stationarity = P * x + cp.q + cp.A.transpose() * z;
    const ffclib::Vector balance = pb.M * v - pb.f - pb.H * r - pb.G * lambda;
    const double tol = 1e-12;
    expect(maxDiff(stationarity.head(nv), balance) < tol && stationarity.tail(npi).lpNorm<Eigen::Infinity>() < tol, "cone program: stationarity is the balance");

    const ffclib::Vector slack = cp.b - cp.A * x;
    const ffclib::Vector u = pb.H.transpose() * v + pb.w;
    ffclib::Vector expected(rows);
    expected.head(nb) = -(pb.G.transpose() * v + pb.b + pb.C * lambda);
    row = nb;
    for (int c : frictionless) expected[row++] = sigma[c] * u[3 * c];
    for (int c : frictional) {
        expected.segment<3>(row) << u[3 * c], pb.mu[c] * u[3 * c + 1], pb.mu[c] * u[3 * c + 2];
        expected.segment<3>(row) *= sigma[c];
        row += 3;
    }
    expect(maxDiff(slack, expected) < tol, "cone program: slacks are the bilateral rows and sigma_c S_c u_c");

    const ffclib::Solution s = ffclib::solutionFromConeProgram(pb, cp, x, z);
    expect(maxDiff(s.v, v) < tol && maxDiff(s.r, r) < tol && maxDiff(s.lambda, lambda) < tol, "cone program: the solution from x and z");

    // The dual program in y = (x, z): its zero rows are the stationarity, its cone rows z_K, its objective
    // 1/2 x'Px + b'z; the solution is read from its variables.
    const ffclib::ConeProgram dual = ffclib::dualProgram(cp);
    const int n = nv + npi, cones = rows - nb;
    expect(dual.P.cols() == n + rows && dual.A.rows() == n + cones && dual.dims.zero == n && dual.dims.nonneg == cp.dims.nonneg && dual.dims.soc == cp.dims.soc, "dual program: sizes");
    ffclib::Vector y(n + rows);
    y << x, z;
    const ffclib::Vector dualSlack = dual.b - dual.A * y;
    expect(maxDiff(dualSlack.head(n), -stationarity) < tol && maxDiff(dualSlack.tail(cones), z.tail(cones)) < tol, "dual program: rows are the stationarity and z_K");
    const ffclib::CSC dualP = dual.P.selfadjointView<Eigen::Upper>();
    const double objective = 0.5 * x.dot(P * x) + cp.b.dot(z), dualObjective = 0.5 * y.dot(dualP * y) + dual.q.dot(y);
    expect(std::abs(objective - dualObjective) < tol * (1 + std::abs(objective)), "dual program: objective 1/2 x'Px + b'z");
    const ffclib::Solution sd = ffclib::solutionFromConeProgram(pb, cp, ffclib::ConicForm::Dual, y, ffclib::Vector());
    expect(maxDiff(sd.v, v) < tol && maxDiff(sd.r, r) < tol && maxDiff(sd.lambda, lambda) < tol, "dual program: the solution from its variables");

    // The reduced dual in y = (v, lambda, t): its zero rows are the balance, its cone rows t = z_K.
    const ffclib::ConeProgram reduced = ffclib::reducedDualProgram(pb, cp);
    expect(reduced.P.cols() == nv + nb + cones && reduced.A.rows() == nv + cones && reduced.dims.zero == nv, "reduced dual program: sizes");
    ffclib::Vector yr(nv + nb + cones);
    yr << v, lambda, z.tail(cones);
    const ffclib::Vector reducedSlack = reduced.b - reduced.A * yr;
    expect(maxDiff(reducedSlack.head(nv), -balance) < tol && maxDiff(reducedSlack.tail(cones), z.tail(cones)) < tol, "reduced dual program: rows are the balance and t");
    const ffclib::Solution sr = ffclib::solutionFromConeProgram(pb, cp, ffclib::ConicForm::ReducedDual, yr, ffclib::Vector());
    expect(maxDiff(sr.v, v) < tol && maxDiff(sr.r, r) < tol && maxDiff(sr.lambda, lambda) < tol, "reduced dual program: the solution from its variables");
}

// "balance B, bilateral L, convexified X" for the message of a failed test.
std::string errorText(const ffclib::Errors& e) {
    char text[128];
    std::snprintf(text, sizeof text, "balance %.2e, bilateral %.2e, convexified %.2e", e.balance, e.bilateral, e.convexified);
    return text;
}

using SolverFunction = ffclib::Result (*)(const ffclib::Problem&, const ffclib::ConicSettings&);

void testSolver(const std::string& name, SolverFunction solve, ffclib::ConicForm form) {
    ffclib::ConicSettings settings;
    settings.form = form;
    settings.atol = settings.rtol = 1e-9;
    // The balance and the bilateral rows (the stationarity and the zero rows of the cone program) meet the native
    // tolerance up to the size of the data: the solvers test their residuals relative to their (internally scaled)
    // data, the errors are unscaled infinity norms. On the random problem at native 1e-9: balance up to 1.4e-9 (SCS,
    // reduced dual), 4e-10 (SCS dual), 2e-10 (QOCO, both duals), 1e-12 and below otherwise; bilateral rows 1e-12 and
    // below. The contact error falls only with the square root of the gap: the interior point methods reach 6e-7 to
    // 2e-5 (ConicXX 6e-7 to 3e-6, Clarabel 4e-6, QOCO 2e-5; SCS 3e-11), on the point mass the percussions agree to 1e-6.
    const double feasibility = 10 * settings.atol, pointMassAccuracy = 1e-6, randomAccuracy = 3e-5;

    // Convexified law of the sliding point mass: r = (1.6, -0.8, 0), lambda = 0.2, v = (0.6, 0, 0.3, 0.1).
    ffclib::Result res = solve(test::pointMass(test::kSliding), settings);
    if (res.status.rfind("no solution", 0) == 0) {
        std::cout << name << ": skipped (" << res.status << ")\n";
        return;
    }
    expect(res.converged && maxDiff(res.solution.r, Eigen::Vector3d(1.6, -0.8, 0)) < pointMassAccuracy && maxDiff(res.solution.lambda, ffclib::Vector::Constant(1, 0.2)) < pointMassAccuracy &&
               maxDiff(res.solution.v, Eigen::Vector4d(0.6, 0, 0.3, 0.1)) < pointMassAccuracy,
           name + ": point mass, " + res.status);

    res = solve(test::feasibleProblem(), settings);
    expect(res.converged && res.errors.balance < feasibility && res.errors.bilateral < feasibility && res.errors.convexified < randomAccuracy,
           name + ": random problem, " + res.status + ", errors " + errorText(res.errors));
}

#ifdef FFCLIB_WITH_CUOPT
// cuOpt returns no duals with quadratic constraints, so it rejects the velocity form, where the percussions are duals
// (no GPU needed: the check comes first).
void testCuoptRejectsPrimal() {
    ffclib::ConicSettings settings;
    settings.form = ffclib::ConicForm::Primal;
    bool rejected = false;
    try {
        ffclib::cuopt(test::pointMass(test::kSliding), settings);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    expect(rejected, "cuopt: the primal (velocity form) is rejected");
}
#endif

}  // namespace

int main() {
    testConeProgram();
#ifdef FFCLIB_WITH_CUOPT
    testCuoptRejectsPrimal();
#endif
    const std::vector<std::pair<std::string, SolverFunction>> solvers = {
#ifdef FFCLIB_WITH_CLARABEL
        {"clarabel", &ffclib::clarabel},
#endif
#ifdef FFCLIB_WITH_SCS
        {"scs", &ffclib::scs},
#endif
#ifdef FFCLIB_WITH_QOCO
        {"qoco", &ffclib::qoco},
#endif
#ifdef FFCLIB_WITH_CONICXX
        {"conicxx", &ffclib::conicxx},
#endif
#ifdef FFCLIB_WITH_CUOPT
        {"cuopt", &ffclib::cuopt},
#endif
    };
    for (const auto& [name, solve] : solvers) {
        if (name != "cuopt") testSolver(name, solve, ffclib::ConicForm::Primal);
        testSolver(name + " (dual program)", solve, ffclib::ConicForm::Dual);
        testSolver(name + " (reduced dual program)", solve, ffclib::ConicForm::ReducedDual);
    }
    return test::finish("test_conic");
}
