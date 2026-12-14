// The Schur-complement Gauss-Seidel solver:
//   1. the closed-form point mass and slider (test::pointMass) for both laws;
//   2. a random feasible problem (coupled M, compliant and perfect rows): the convexified law converges for
//      omega = 1 and 1.5 with both local solvers, to the velocity of the naive Gauss-Seidel solver;
//   3. a stiff chain (compliance 1e-10 between point masses on the ground): few sweeps where the naive solver
//      needs many, exact bilateral rows;
//   4. a converged guess needs one sweep, the sweep limit stops, an infinite error stops as diverged, invalid settings
//      throw;
//   5. with and without Nesterov's extrapolation: the random problem converges to the naive solver's velocity, with
//      exact bilateral rows; the stiff chain converges; a converged guess needs one sweep;
//   6. Alart and Curnier's projections (Coulomb's law): the projection itself, the closed-form point mass, the stiff
//      and the mixed chain with and without Nesterov; the convexified law is rejected;
//   7. the colored sweep: bit for bit the iterates of the sequential sweep on the problem with its contacts permuted
//      into color order (after 1, 5 and 50 sweeps and at convergence or the sweep limit, with and without Nesterov, 1 and
//      4 threads, all local solvers), on many bodies (several contacts per color) and on a chain (one color per contact); the
//      closed-form point mass; negative threads are rejected;
//   8. the relaxed and the Jacobi sweep: a relaxed coloring without interface rows is the colored sweep, bit for bit; L of
//      the power iteration against a dense lambda_max(P^1/2 W P^1/2); without Nesterov the convexified objective does
//      not increase from sweep to sweep (block descent); with Nesterov both converge to the naive solver's velocity;
//      the closed-form point mass; 1 and 4 threads agree; invalid settings are rejected;
//   9. the GPU solver's local step on the host (solver/gpu/contact_math.hpp): the projection as cone.hpp's, bit for bit,
//      on random and special points, and the closed-form largest eigenvalue against Eigen's.
// Nesterov's extrapolation is on unless a test switches it off.

#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <ffclib/coloring.hpp>
#include <ffclib/cone.hpp>
#include <ffclib/error.hpp>
#include <ffclib/schur.hpp>
#include <ffclib/solver/gauss_seidel.hpp>
#include <ffclib/solver/gpu/contact_math.hpp>
#include <ffclib/solver/schur_gauss_seidel.hpp>

#include "common.hpp"

namespace {

using test::expect;

bool near(const ffclib::Vector& a, const ffclib::Vector& b, double tol) {
    return a.size() == b.size() && (a - b).lpNorm<Eigen::Infinity>() <= tol;
}

void testClosedForm() {
    ffclib::SchurGaussSeidelSettings st;
    st.atol = 1e-12;
    const double tol = 1e-10;

    ffclib::Result res = ffclib::schurGaussSeidel(test::pointMass(test::kSticking), st);
    expect(res.converged && near(res.solution.r, Eigen::Vector3d(1, -0.3, 0), tol) && near(res.solution.lambda, ffclib::Vector::Constant(1, 0.2), tol) &&
               near(res.solution.v, Eigen::Vector4d(0, 0, 0, 0.1), tol),
           "sticking contact, Coulomb's law");

    res = ffclib::schurGaussSeidel(test::pointMass(test::kSliding), st);
    expect(res.converged && near(res.solution.r, Eigen::Vector3d(1, -0.5, 0), tol) && near(res.solution.v, Eigen::Vector4d(0.75, 0, 0, 0.1), tol), "sliding contact, Coulomb's law");

    st.law = ffclib::Law::Convexified;
    res = ffclib::schurGaussSeidel(test::pointMass(test::kSliding), st);
    expect(res.converged && near(res.solution.r, Eigen::Vector3d(1.6, -0.8, 0), tol) && near(res.solution.v, Eigen::Vector4d(0.6, 0, 0.3, 0.1), tol), "sliding contact, convexified law");
}

void testRandom() {
    const ffclib::Problem pb = test::feasibleProblem();
    ffclib::GaussSeidelSettings naive;
    naive.law = ffclib::Law::Convexified;
    naive.atol = 1e-12;
    naive.max_sweeps = 1000000;
    const ffclib::Result reference = ffclib::gaussSeidel(pb, naive);

    for (const double omega : {1.0, 1.5}) {
        for (const ffclib::LocalSolver local : {ffclib::LocalSolver::ProjectSoc, ffclib::LocalSolver::Exact}) {
            ffclib::SchurGaussSeidelSettings st;
            st.law = ffclib::Law::Convexified;
            st.atol = 1e-10;
            st.relaxation = omega;
            st.local_solver = local;
            st.max_sweeps = 100000;
            const std::string what = ", omega = " + std::to_string(omega) + (local == ffclib::LocalSolver::Exact ? ", exact local solver" : ", projection");
            const ffclib::Result res = ffclib::schurGaussSeidel(pb, st);
            expect(res.converged && res.errors.convexified <= 10 * st.atol && res.errors.bilateral <= 1e-12 && res.errors.balance <= 1e-12, "random problem" + what);
            // v is unique for the convexified law (strictly convex in v).
            expect(near(res.solution.v, reference.solution.v, 1e-7), "random problem, same v as naive Gauss-Seidel" + what);

            std::cout << "random problem" << what << ": " << res.iterations << " sweeps\n";
            const ffclib::Result again = ffclib::schurGaussSeidel(pb, st, &res.solution);
            expect(again.converged && again.iterations == 1, "a converged guess needs one sweep" + what);
        }
    }
}

void testStiffChain() {
    const ffclib::Problem pb = test::stiffChain(30, 1e-10);
    for (const ffclib::Law law : {ffclib::Law::Convexified, ffclib::Law::Coulomb}) {
        const std::string what = law == ffclib::Law::Coulomb ? "Coulomb's law" : "convexified law";
        ffclib::SchurGaussSeidelSettings st;
        st.law = law;
        st.atol = 1e-8;
        st.max_sweeps = 2000;
        const ffclib::Result schur = ffclib::schurGaussSeidel(pb, st);
        ffclib::GaussSeidelSettings naive;
        naive.law = law;
        naive.atol = st.atol;
        naive.max_sweeps = st.max_sweeps;
        const ffclib::Result global = ffclib::gaussSeidel(pb, naive);
        std::cout << "stiff chain, " << what << ": Schur " << schur.iterations << " sweeps (" << schur.status << "), naive " << global.iterations << " sweeps (" << global.status << "), errors: Schur "
                  << (law == ffclib::Law::Coulomb ? schur.errors.coulomb : schur.errors.convexified) << ", naive " << (law == ffclib::Law::Coulomb ? global.errors.coulomb : global.errors.convexified)
                  << '\n';
        expect(schur.converged && schur.errors.bilateral <= 1e-12, "stiff chain converges with exact bilateral rows, " + what);
        expect(schur.iterations * 10 < global.iterations, "stiff chain: an order of magnitude fewer sweeps than naive Gauss-Seidel, " + what);
    }
}

void testLimits() {
    ffclib::SchurGaussSeidelSettings st;
    st.atol = 1e-14;
    st.max_sweeps = 3;
    const ffclib::Result res = ffclib::schurGaussSeidel(test::feasibleProblem(), st);
    expect(!res.converged && res.iterations == st.max_sweeps, "the sweep limit stops");

    // An infinite approach velocity makes the error infinite: the iteration stops as diverged at once. The rule itself:
    // a non-finite error, or growth beyond kDivergenceGrowth over the first sweep's error.
    ffclib::Problem infinite = test::feasibleProblem();
    infinite.w[0] = -std::numeric_limits<double>::infinity();
    const ffclib::Result stopped = ffclib::schurGaussSeidel(infinite, st);
    expect(stopped.status.rfind("diverged", 0) == 0 && stopped.iterations == 1, "an infinite error diverges at once (" + stopped.status.substr(0, 20) + ")");
    expect(ffclib::diverged(std::numeric_limits<double>::infinity(), 1) && ffclib::diverged(std::nan(""), 1) && ffclib::diverged(2 * ffclib::kDivergenceGrowth, 1) &&
               !ffclib::diverged(ffclib::kDivergenceGrowth, 1) && !ffclib::diverged(0, 0),
           "divergence: non-finite or grown beyond kDivergenceGrowth");

    auto rejects = [](const ffclib::SchurGaussSeidelSettings& bad) {
        try {
            ffclib::schurGaussSeidel(test::feasibleProblem(), bad);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    ffclib::SchurGaussSeidelSettings bad;
    bad.relaxation = 2;
    expect(rejects(bad), "relaxation 2 is rejected");
    bad = {};
    bad.atol = 0;
    expect(rejects(bad), "atol 0 is rejected");
}

void testNesterov() {
    const ffclib::Problem pb = test::feasibleProblem();
    ffclib::GaussSeidelSettings naive;
    naive.law = ffclib::Law::Convexified;
    naive.atol = 1e-12;
    naive.max_sweeps = 1000000;
    const ffclib::Result reference = ffclib::gaussSeidel(pb, naive);
    const ffclib::Problem chain = test::stiffChain(30, 1e-10);

    for (const bool nesterov : {false, true}) {
        const std::string what = nesterov ? "with Nesterov" : "without Nesterov";
        ffclib::SchurGaussSeidelSettings st;
        st.law = ffclib::Law::Convexified;
        st.atol = 1e-10;
        st.max_sweeps = 200000;
        st.nesterov = nesterov;
        const ffclib::Result res = ffclib::schurGaussSeidel(pb, st);
        std::cout << "random problem, " << what << ": " << res.iterations << " sweeps\n";
        expect(res.converged && res.errors.convexified <= 10 * st.atol && res.errors.bilateral <= 1e-12 && res.errors.balance <= 1e-12, "random problem, " + what);
        expect(near(res.solution.v, reference.solution.v, 1e-7), "random problem, same v as naive Gauss-Seidel, " + what);
        const ffclib::Result again = ffclib::schurGaussSeidel(pb, st, &res.solution);
        expect(again.converged && again.iterations == 1, "a converged guess needs one sweep, " + what);

        st.law = ffclib::Law::Coulomb;
        st.atol = 1e-8;
        const ffclib::Result stiff = ffclib::schurGaussSeidel(chain, st);
        std::cout << "stiff chain, Coulomb's law, " << what << ": " << stiff.iterations << " sweeps, error " << stiff.errors.coulomb << '\n';
        expect(stiff.converged && stiff.errors.bilateral <= 1e-12, "stiff chain converges with exact bilateral rows, " + what);
    }
}

void testAlartCurnier() {
    // The projection: normal part onto [0, inf), tangential part onto the disc of radius mu r_N.
    expect(near(ffclib::projectAlartCurnier(Eigen::Vector3d(2, 0.3, -0.4), 0.5), Eigen::Vector3d(2, 0.3, -0.4), 0), "Alart-Curnier: inside stays");
    expect(near(ffclib::projectAlartCurnier(Eigen::Vector3d(2, 3, 4), 0.5), Eigen::Vector3d(2, 0.6, 0.8), 1e-15), "Alart-Curnier: tangential part onto the disc");
    expect(near(ffclib::projectAlartCurnier(Eigen::Vector3d(-1, 3, 4), 0.5), Eigen::Vector3d(0, 0, 0), 0), "Alart-Curnier: separation");

    ffclib::SchurGaussSeidelSettings st;
    st.local_solver = ffclib::LocalSolver::ProjectAlartCurnier;
    st.atol = 1e-12;
    const double tol = 1e-10;
    ffclib::Result res = ffclib::schurGaussSeidel(test::pointMass(test::kSticking), st);
    expect(res.converged && near(res.solution.r, Eigen::Vector3d(1, -0.3, 0), tol) && near(res.solution.v, Eigen::Vector4d(0, 0, 0, 0.1), tol), "Alart-Curnier: sticking contact");
    res = ffclib::schurGaussSeidel(test::pointMass(test::kSliding), st);
    expect(res.converged && near(res.solution.r, Eigen::Vector3d(1, -0.5, 0), tol) && near(res.solution.v, Eigen::Vector4d(0.75, 0, 0, 0.1), tol), "Alart-Curnier: sliding contact");

    for (const bool nesterov : {false, true}) {
        const std::string what = nesterov ? " with Nesterov" : "";
        st.atol = 1e-8;
        st.max_sweeps = 200000;
        st.nesterov = nesterov;
        const ffclib::Result stiff = ffclib::schurGaussSeidel(test::stiffChain(30, 1e-10), st);
        expect(stiff.converged && stiff.errors.coulomb <= 10 * st.atol && stiff.errors.bilateral <= 1e-12, "Alart-Curnier: stiff chain" + what);
        const ffclib::Result mixed = ffclib::schurGaussSeidel(test::mixedChain(30, 1e-6, 3), st);
        ffclib::SchurGaussSeidelSettings soc = st;
        soc.local_solver = ffclib::LocalSolver::ProjectSoc;
        const ffclib::Result reference = ffclib::schurGaussSeidel(test::mixedChain(30, 1e-6, 3), soc);
        std::cout << "mixed chain" << what << ": Alart-Curnier " << mixed.iterations << " sweeps, project-soc " << reference.iterations << '\n';
        expect(mixed.converged && mixed.errors.coulomb <= 10 * st.atol, "Alart-Curnier: mixed chain (sticking, sliding, take-off)" + what);
    }

    st.law = ffclib::Law::Convexified;
    bool rejected = false;
    try {
        ffclib::schurGaussSeidel(test::pointMass(test::kSliding), st);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    expect(rejected, "Alart-Curnier: the convexified law is rejected");
}

// The coloring the colored sweep uses: from the rows of the contact blocks Y_c.
ffclib::Coloring coloringOf(const ffclib::Problem& pb) {
    ffclib::SchurComplement schur(pb);
    std::vector<int> offset{0}, row;
    ffclib::SchurComplement::Columns Y;
    for (int c = 0; c < pb.nc(); ++c) {
        schur.delassusBlock(c, &Y);
        row.insert(row.end(), Y.rows.data(), Y.rows.data() + Y.rows.size());
        offset.push_back(static_cast<int>(row.size()));
    }
    return ffclib::colorContacts(offset, row, pb.nv() + pb.nb());
}

// The problem with contact k of the result being contact order[k] of pb (columns of H, w, mu).
ffclib::Problem permuted(const ffclib::Problem& pb, const std::vector<int>& order) {
    ffclib::Problem out = pb;
    std::vector<Eigen::Triplet<double>> t;
    for (int k = 0; k < pb.nc(); ++k)
        for (int i = 0; i < 3; ++i)
            for (ffclib::CSC::InnerIterator it(pb.H, 3 * order[k] + i); it; ++it) t.emplace_back(static_cast<int>(it.row()), 3 * k + i, it.value());
    out.H.setFromTriplets(t.begin(), t.end());
    for (int k = 0; k < pb.nc(); ++k) {
        out.w.segment<3>(3 * k) = pb.w.segment<3>(3 * order[k]);
        out.mu[k] = pb.mu[order[k]];
    }
    return out;
}

// r of the original problem from r of the permuted one.
ffclib::Vector unpermuted(const ffclib::Vector& r, const std::vector<int>& order) {
    ffclib::Vector out(r.size());
    for (std::size_t k = 0; k < order.size(); ++k) out.segment<3>(3 * order[k]) = r.segment<3>(3 * static_cast<Eigen::Index>(k));
    return out;
}

void testColored() {
    struct Case {
        std::string name;
        ffclib::Problem pb;
        ffclib::Law law;
        bool converges;  // within the sweep limit of the converged case
    };
    const std::vector<Case> cases = {
        {"many bodies", test::feasibleProblem(30, 120, 20, 7), ffclib::Law::Convexified, true},
        {"many bodies, Coulomb's law", test::feasibleProblem(30, 120, 20, 7), ffclib::Law::Coulomb, true},
        {"mixed chain", test::mixedChain(30, 1e-6, 3), ffclib::Law::Coulomb, false},
    };
    for (const Case& c : cases) {
        const ffclib::Coloring coloring = coloringOf(c.pb);
        const ffclib::Problem inColorOrder = permuted(c.pb, coloring.order);
        std::cout << "colored sweep, " << c.name << ": " << c.pb.nc() << " contacts, " << coloring.colors() << " colors\n";
        for (const ffclib::LocalSolver local : {ffclib::LocalSolver::ProjectSoc, ffclib::LocalSolver::ProjectAlartCurnier, ffclib::LocalSolver::Exact}) {
            if (local == ffclib::LocalSolver::ProjectAlartCurnier && c.law != ffclib::Law::Coulomb) continue;
            for (const bool nesterov : {false, true}) {
                ffclib::SchurGaussSeidelSettings sequential;
                sequential.law = c.law;
                sequential.local_solver = local;
                sequential.nesterov = nesterov;
                const std::string what = ", " + c.name +
                                         (local == ffclib::LocalSolver::ProjectSoc ? ", projection"
                                          : local == ffclib::LocalSolver::Exact    ? ", exact local solver"
                                                                                   : ", Alart-Curnier") +
                                         (nesterov ? ", Nesterov" : "");
                for (const int sweeps : {1, 5, 50, 0}) {  // 0: until converged or 5000 sweeps
                    sequential.atol = sweeps > 0 ? 1e-300 : 1e-10;
                    sequential.max_sweeps = sweeps > 0 ? sweeps : 5000;
                    const ffclib::Result reference = ffclib::schurGaussSeidel(inColorOrder, sequential);
                    for (const int threads : {1, 4}) {
                        ffclib::SchurGaussSeidelSettings st = sequential;
                        st.sweep = ffclib::Sweep::Colored;
                        st.threads = threads;
                        const ffclib::Result res = ffclib::schurGaussSeidel(c.pb, st);
                        const std::string when = (sweeps > 0 ? ", " + std::to_string(sweeps) + " sweeps" : ", converged") + ", " + std::to_string(threads) + " threads" + what;
                        expect(res.iterations == reference.iterations && res.converged == reference.converged && res.solution.r == unpermuted(reference.solution.r, coloring.order),
                               "colored sweep = sequential sweep in color order, bit for bit" + when);
                        if (sweeps == 0) expect(res.converged == c.converges && res.status.find(" colors (at least ") != std::string::npos, "colored sweep: convergence and its colors" + when);
                    }
                }
            }
        }
    }

    const ffclib::Coloring chain = coloringOf(test::stiffChain(30, 1e-10));
    expect(chain.colors() == 30, "chain: every contact gets a color of its own");

    ffclib::SchurGaussSeidelSettings st;
    st.atol = 1e-12;
    st.sweep = ffclib::Sweep::Colored;
    st.threads = 2;
    const ffclib::Result res = ffclib::schurGaussSeidel(test::pointMass(test::kSliding), st);
    expect(res.converged && near(res.solution.r, Eigen::Vector3d(1, -0.5, 0), 1e-10), "colored sweep: sliding contact, Coulomb's law");

    st.threads = -1;
    bool rejected = false;
    try {
        ffclib::schurGaussSeidel(test::pointMass(test::kSliding), st);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    expect(rejected, "colored sweep: negative threads are rejected");
}

// The dense reduced problem: W = Hh^T K^-1 Hh, q = w + H^T v_0, and lambda_max(P^1/2 W P^1/2) with P = diag(rho_c I_3).
struct Dense {
    Eigen::MatrixXd W;
    ffclib::Vector q;
    double L{0};
    double objective(const ffclib::Vector& r) const { return 0.5 * r.dot(W * r) + q.dot(r); }
};

Dense denseReduced(const ffclib::Problem& pb) {
    const int nv = pb.nv(), nb = pb.nb(), n3 = 3 * pb.nc();
    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(nv + nb, nv + nb);
    K.topLeftCorner(nv, nv) = pb.M.toDense();
    K.topRightCorner(nv, nb) = pb.G.toDense();
    K.bottomLeftCorner(nb, nv) = pb.G.toDense().transpose();
    K.bottomRightCorner(nb, nb) = -pb.C.toDense();
    const Eigen::MatrixXd Kinv = K.inverse();
    const Eigen::MatrixXd H = pb.H.toDense();
    Dense d;
    d.W = H.transpose() * Kinv.topLeftCorner(nv, nv) * H;
    ffclib::Vector rhs(nv + nb);
    rhs << pb.f, -pb.b;
    d.q = pb.w + H.transpose() * (Kinv * rhs).head(nv);
    ffclib::Vector sqrtRho(n3);
    for (int c = 0; c < pb.nc(); ++c) {
        const double lambdaMax = Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(d.W.block<3, 3>(3 * c, 3 * c)).eigenvalues().maxCoeff();
        sqrtRho.segment<3>(3 * c).setConstant(lambdaMax > 0 ? std::sqrt(1 / lambdaMax) : 0);
    }
    d.L = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(sqrtRho.asDiagonal() * d.W * sqrtRho.asDiagonal()).eigenvalues().maxCoeff();
    return d;
}

// The number after `key` in the status.
double statusValue(const std::string& status, const std::string& key) {
    const std::size_t at = status.find(key);
    return at == std::string::npos ? -1 : std::stod(status.substr(at + key.size()));
}

void testGroups() {
    const ffclib::Problem many = test::feasibleProblem(30, 120, 20, 7);

    // No interface rows: the relaxed coloring is the exact one, and so are the iterates.
    for (const ffclib::Problem& pb : {many, test::mixedChain(30, 1e-6, 3)}) {
        ffclib::SchurGaussSeidelSettings st;
        st.atol = 1e-300;
        st.max_sweeps = 50;
        st.sweep = ffclib::Sweep::Colored;
        st.threads = 3;
        const ffclib::Result colored = ffclib::schurGaussSeidel(pb, st);
        st.sweep = ffclib::Sweep::Relaxed;
        st.interface_multiplicity = pb.nc();
        const ffclib::Result relaxed = ffclib::schurGaussSeidel(pb, st);
        expect(relaxed.solution.r == colored.solution.r && relaxed.status.find("shared rows 0 ") != std::string::npos, "relaxed sweep without interface rows = colored sweep, bit for bit");
    }

    const Dense dense = denseReduced(many);
    {
        ffclib::SchurGaussSeidelSettings st;
        st.sweep = ffclib::Sweep::Jacobi;
        st.max_sweeps = 0;
        st.power_iterations = 10000;
        const double L = statusValue(ffclib::schurGaussSeidel(many, st).status, "L_chi up to ");
        std::cout << "Jacobi: L " << L << " (power iteration), " << dense.L << " (dense)\n";
        expect(L <= dense.L * (1 + 1e-10) && L >= dense.L * (1 - 1e-2), "Jacobi: L from the power iteration, a lower bound close to the dense value");
    }

    // Block descent without momentum (Proposition 2): the objective does not increase from sweep to sweep.
    for (const ffclib::Sweep sweep : {ffclib::Sweep::Jacobi, ffclib::Sweep::Relaxed}) {
        const std::string name = sweep == ffclib::Sweep::Jacobi ? "Jacobi" : "relaxed";
        ffclib::SchurGaussSeidelSettings st;
        st.law = ffclib::Law::Convexified;
        st.atol = 1e-300;
        st.nesterov = false;
        st.sweep = sweep;
        st.interface_multiplicity = 2;
        st.step_bound = 1.9;
        bool monotone = true;
        double before = 0;  // f(0)
        for (int sweeps = 1; sweeps <= 40; ++sweeps) {
            st.max_sweeps = sweeps;
            const double f = dense.objective(ffclib::schurGaussSeidel(many, st).solution.r);
            monotone = monotone && f <= before + 1e-12 * std::abs(before);
            before = f;
        }
        expect(monotone, name + " sweep without Nesterov: the convexified objective does not increase");
    }

    // With Nesterov: the naive solver's velocity, the closed-form point mass, 1 and 4 threads.
    const ffclib::Problem pb = test::feasibleProblem();
    ffclib::GaussSeidelSettings naive;
    naive.law = ffclib::Law::Convexified;
    naive.atol = 1e-12;
    naive.max_sweeps = 1000000;
    const ffclib::Result reference = ffclib::gaussSeidel(pb, naive);
    for (const ffclib::Sweep sweep : {ffclib::Sweep::Jacobi, ffclib::Sweep::Relaxed}) {
        const std::string name = sweep == ffclib::Sweep::Jacobi ? "Jacobi" : "relaxed";
        for (const ffclib::LocalSolver local : {ffclib::LocalSolver::ProjectSoc, ffclib::LocalSolver::ProjectAlartCurnier}) {
            ffclib::SchurGaussSeidelSettings st;
            st.sweep = sweep;
            st.interface_multiplicity = 2;
            st.local_solver = local;
            st.max_sweeps = 100000;
            st.threads = 1;
            if (local == ffclib::LocalSolver::ProjectSoc) {
                st.law = ffclib::Law::Convexified;
                st.atol = 1e-10;
                const ffclib::Result res = ffclib::schurGaussSeidel(pb, st);
                std::cout << name << " sweep, random problem: " << res.iterations << " sweeps\n";
                expect(res.converged && res.errors.convexified <= 10 * st.atol && res.errors.bilateral <= 1e-12 && near(res.solution.v, reference.solution.v, 1e-7),
                       name + " sweep: the naive solver's velocity");
                st.threads = 4;
                const ffclib::Result threaded = ffclib::schurGaussSeidel(pb, st);
                expect(threaded.converged && near(threaded.solution.r, res.solution.r, 1e-8), name + " sweep: 1 and 4 threads agree");
                st.law = ffclib::Law::Coulomb;
            }
            st.atol = 1e-12;
            const ffclib::Result res = ffclib::schurGaussSeidel(test::pointMass(test::kSliding), st);
            expect(res.converged && near(res.solution.r, Eigen::Vector3d(1, -0.5, 0), 1e-10), name + " sweep: sliding contact, Coulomb's law");
        }
    }

    auto rejects = [](const ffclib::SchurGaussSeidelSettings& bad) {
        try {
            ffclib::schurGaussSeidel(test::feasibleProblem(), bad);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    ffclib::SchurGaussSeidelSettings bad;
    bad.sweep = ffclib::Sweep::Jacobi;
    bad.local_solver = ffclib::LocalSolver::Exact;
    expect(rejects(bad), "Jacobi sweep: the exact local solver is rejected");
    bad.sweep = ffclib::Sweep::Relaxed;
    expect(rejects(bad), "relaxed sweep: the exact local solver is rejected");
    bad = {};
    bad.step_bound = 2;
    expect(rejects(bad), "step bound 2 is rejected");
    bad = {};
    bad.interface_multiplicity = 0;
    expect(rejects(bad), "interface multiplicity 0 is rejected");
}

void testContactMath() {
    std::mt19937 gen(3);
    std::normal_distribution<double> normal;
    std::vector<Eigen::Vector3d> points = {{0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0.3, 1, 0}, {-0.3, 1, 0}, {1, 0.5, -0.2}};
    for (int k = 0; k < 2000; ++k) points.emplace_back(normal(gen), normal(gen), normal(gen));
    bool same = true;
    for (const double mu : {0.0, 0.3, 1.0})
        for (const Eigen::Vector3d& x : points) {
            const Eigen::Vector3d expected = ffclib::projectOntoFrictionCone(x, mu);
            const ffclib::gpu::Vec3 p = ffclib::gpu::projectOntoFrictionCone({x[0], x[1], x[2]}, mu);
            same = same && p.x == expected[0] && p.y == expected[1] && p.z == expected[2];
        }
    expect(same, "GPU projection = cone.hpp's, bit for bit");

    double worst = 0;
    for (int k = 0; k < 2000; ++k) {
        Eigen::Matrix3d A = Eigen::Matrix3d::NullaryExpr([&] { return normal(gen); });
        A = (A * A.transpose()).eval();
        if (k % 4 == 0) A(0, 1) = A(1, 0) = A(0, 2) = A(2, 0) = A(1, 2) = A(2, 1) = 0;  // diagonal
        const double expected = ffclib::largestEigenvalue(A);
        const double value = ffclib::gpu::largestEigenvalue(A(0, 0), A(0, 1), A(0, 2), A(1, 1), A(1, 2), A(2, 2));
        worst = std::max(worst, std::abs(value - expected) / expected);
    }
    expect(worst <= 1e-12, "GPU largest eigenvalue = Eigen's (relative " + std::to_string(worst) + ")");
}

}  // namespace

int main() {
    testClosedForm();
    testRandom();
    testStiffChain();
    testLimits();
    testNesterov();
    testAlartCurnier();
    testColored();
    testGroups();
    testContactMath();
    return test::finish("test_schur_gauss_seidel");
}
