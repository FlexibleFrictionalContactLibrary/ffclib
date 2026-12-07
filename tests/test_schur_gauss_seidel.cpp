// The Schur-complement Gauss-Seidel solver:
//   1. the closed-form point mass and slider (test::pointMass) for both laws;
//   2. a random feasible problem (coupled M, compliant and perfect rows): the convexified law converges for
//      omega = 1 and 1.5 with both local solvers, to the velocity of the naive Gauss-Seidel solver;
//   3. a stiff chain (compliance 1e-10 between point masses on the ground): few sweeps where the naive solver
//      needs many, exact bilateral rows;
//   4. a converged guess needs one sweep, the sweep limit stops, invalid settings throw;
//   5. with and without Nesterov's extrapolation: the random problem converges to the naive solver's velocity, with
//      exact bilateral rows; the stiff chain converges; a converged guess needs one sweep;
//   6. Alart and Curnier's projections (Coulomb's law): the projection itself, the closed-form point mass, the stiff
//      and the mixed chain with and without Nesterov; the convexified law is rejected.
//   7. SchurGaussSeidel on a sequence of problems: the analysis of K is reused exactly while K keeps its pattern,
//      redone when it changes, and every result equals that of schurGaussSeidel() on the problem alone.
// Nesterov's extrapolation is on unless a test switches it off.

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <ffclib/cone.hpp>
#include <ffclib/solver/gauss_seidel.hpp>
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

void testSequence() {
    ffclib::SchurGaussSeidelSettings st;
    st.law = ffclib::Law::Convexified;
    st.atol = 1e-10;
    st.max_sweeps = 20000;  // the stiff chain does not converge to this tolerance in the convexified law: equal sweeps
    const ffclib::Problem first = test::feasibleProblem();
    ffclib::Problem next = first;  // the next time step: other values, the same pattern of K
    next.f *= 1.3;
    next.M *= 1.1;
    next.C *= 2;
    const ffclib::Problem other = test::stiffChain(30, 1e-10);  // another pattern
    const std::vector<std::pair<const ffclib::Problem*, bool>> sequence = {{&first, false}, {&next, true}, {&other, false}, {&other, true}, {&first, false}};
    ffclib::SchurGaussSeidel solver(st);
    for (std::size_t k = 0; k < sequence.size(); ++k) {
        const auto& [pb, reused] = sequence[k];
        const std::string what = "sequence, problem " + std::to_string(k);
        const ffclib::Result res = solver.solve(*pb);
        const ffclib::Result alone = ffclib::schurGaussSeidel(*pb, st);
        expect(res.status.find(reused ? "analysis reused" : "new analysis") != std::string::npos, what + (reused ? ": analysis reused" : ": new analysis"));
        expect(res.iterations == alone.iterations && res.solution.v == alone.solution.v && res.solution.r == alone.solution.r && res.solution.lambda == alone.solution.lambda,
               what + ": the same result as alone");
    }
}

}  // namespace

int main() {
    testClosedForm();
    testRandom();
    testStiffChain();
    testLimits();
    testNesterov();
    testAlartCurnier();
    testSequence();
    return test::finish("test_schur_gauss_seidel");
}
