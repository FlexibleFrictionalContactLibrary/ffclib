// The error measures:
//   1. closed-form solutions: a sticking and a sliding point mass, a slider on a compliant spring row, each
//      condition perturbed alone;
//   2. NaN in a candidate gives NaN in the errors that use it;
//   3. a random problem (compliant and perfect rows) against a dense evaluation of the definition, for diagonal
//      and non-diagonal M;
//   4. a contact between two point masses welded by rows without compliance is blocked and reported; with compliant
//      rows, or against the ground, it is not.

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include <Eigen/Eigenvalues>
#include <Eigen/LU>

#include <ffclib/cone.hpp>
#include <ffclib/error.hpp>

#include "common.hpp"

namespace {

using test::expect;

// The point mass and slider of test::pointMass().
void testClosedForm() {
    ffclib::Problem pb = test::pointMass(test::kSticking);
    const ffclib::Vector lambda = ffclib::Vector::Constant(1, 0.2);
    const double tol = 1e-15;

    ffclib::Errors e = ffclib::errors(pb, {Eigen::Vector4d(0, 0, 0, 0.1), Eigen::Vector3d(1, -0.3, 0), lambda});
    expect(e.balance < tol && e.bilateral < tol && e.coulomb < tol && e.convexified < tol, "sticking contact: every condition holds");

    // Sliding: u = (0, 0.75, 0). Coulomb's law holds; the convexified law needs u_N = mu ||u_T|| = 0.375. With
    // rho = 2 (H_c^T M^-1 H_c = I / 2), r - rho u = (1, -2, 0) projects onto (1.6, -0.8, 0), so its error is
    // ||(-0.6, 0.3, 0)|| / 2.
    pb.f = test::kSliding;
    const ffclib::Solution slide{Eigen::Vector4d(0.75, 0, 0, 0.1), Eigen::Vector3d(1, -0.5, 0), lambda};
    e = ffclib::errors(pb, slide);
    expect(e.balance < tol && e.bilateral < tol && e.coulomb < tol && std::abs(e.convexified - 0.5 * std::sqrt(0.45)) < tol, "sliding contact: Coulomb's law holds, the convexified law not");

    // lambda + 1e-3 at the same velocity: the slider's balance is off by G 1e-3, its spring row by C 1e-3.
    ffclib::Solution perturbed = slide;
    perturbed.lambda[0] += 1e-3;
    e = ffclib::errors(pb, perturbed);
    expect(std::abs(e.balance - 1e-3) < tol && std::abs(e.bilateral - 0.5e-3) < tol && e.coulomb < tol, "perturbed bilateral percussion");

    // v_3 + 1e-3 at the same percussions: the balance is off by M 1e-3, the spring row by G^T 1e-3.
    perturbed = slide;
    perturbed.v[3] += 1e-3;
    e = ffclib::errors(pb, perturbed);
    expect(std::abs(e.balance - 2e-3) < tol && std::abs(e.bilateral - 1e-3) < tol && e.coulomb < tol, "perturbed velocity of the slider");

    perturbed = slide;
    perturbed.r[1] = std::numeric_limits<double>::quiet_NaN();
    e = ffclib::errors(pb, perturbed);
    expect(std::isnan(e.balance) && std::isnan(e.coulomb) && std::isnan(e.convexified) && e.bilateral < tol, "NaN in r gives NaN in the errors that use r");
}

// The definition in error.hpp, evaluated with dense matrices.
ffclib::Errors denseErrors(const ffclib::Problem& pb, const ffclib::Solution& s) {
    const Eigen::MatrixXd M = pb.M.toDense(), H = pb.H.toDense(), G = pb.G.toDense(), C = pb.C.toDense();
    // The effective Delassus matrix W = H^T (K^-1)_vv H with K = [M, G; G^T, -C] (schur.hpp).
    const int nv = pb.nv(), nb = pb.nb();
    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(nv + nb, nv + nb);
    K.topLeftCorner(nv, nv) = M;
    K.topRightCorner(nv, nb) = G;
    K.bottomLeftCorner(nb, nv) = G.transpose();
    K.bottomRightCorner(nb, nb) = -C;
    const Eigen::MatrixXd Kinv = K.inverse();
    const ffclib::Vector u = H.transpose() * s.v + pb.w;
    ffclib::Errors e;
    e.balance = (M * s.v - pb.f - H * s.r - G * s.lambda).cwiseAbs().maxCoeff();
    e.bilateral = pb.nb() > 0 ? (G.transpose() * s.v + pb.b + C * s.lambda).cwiseAbs().maxCoeff() : 0;
    for (int c = 0; c < pb.nc(); ++c) {
        const Eigen::MatrixXd Hc = H.middleCols(3 * c, 3);
        const Eigen::Matrix3d D = Hc.transpose() * Kinv.topLeftCorner(nv, nv) * Hc;
        const double lambdaMax = Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(D).eigenvalues()[2];
        const Eigen::Vector3d rc = s.r.segment<3>(3 * c), uc = u.segment<3>(3 * c);
        const double mu = pb.mu[c];
        const Eigen::Vector3d coulomb(uc[0] + mu * uc.tail<2>().norm(), uc[1], uc[2]);
        e.coulomb = std::max(e.coulomb, (rc - ffclib::projectOntoFrictionCone(rc - coulomb / lambdaMax, mu)).norm() * lambdaMax);
        e.convexified = std::max(e.convexified, (rc - ffclib::projectOntoFrictionCone(rc - uc / lambdaMax, mu)).norm() * lambdaMax);
    }
    return e;
}

void testAgainstDense() {
    for (const bool coupledMass : {false, true}) {
        const ffclib::Record rec = test::randomRecord(3, 7, 6, true, coupledMass, 3);
        const ffclib::Errors e = ffclib::errors(rec.problem, *rec.solution);
        const ffclib::Errors d = denseErrors(rec.problem, *rec.solution);
        auto near = [](double a, double b) { return std::abs(a - b) < 1e-12 * std::max(1.0, std::abs(b)); };
        expect(near(e.balance, d.balance) && near(e.bilateral, d.bilateral) && near(e.coulomb, d.coulomb) && near(e.convexified, d.convexified),
               std::string("random problem against the dense definition") + (coupledMass ? ", non-diagonal M" : ", diagonal M"));
    }
}

// Two point masses of mass 1 (velocities 0-2 and 3-5) welded by three rows v_2 - v_1 = 0 with compliance
// `compliance` (0: none), and one frictionless contact: between the two masses (normal along x) or between mass 1 and
// the ground.
ffclib::Problem weldedPair(double compliance, bool betweenMasses) {
    ffclib::Problem pb;
    pb.M.resize(6, 6);
    pb.G.resize(6, 3);
    for (int i = 0; i < 6; ++i) pb.M.insert(i, i) = 1;
    for (int k = 0; k < 3; ++k) {
        pb.G.insert(k, k) = -1;
        pb.G.insert(3 + k, k) = 1;
    }
    pb.C.resize(3, 3);
    if (compliance > 0)
        for (int k = 0; k < 3; ++k) pb.C.insert(k, k) = compliance;
    pb.H.resize(6, 3);
    for (int k = 0; k < 3; ++k) {
        pb.H.insert(k, k) = -1;
        if (betweenMasses) pb.H.insert(3 + k, k) = 1;
    }
    pb.f = ffclib::Vector::Zero(6);
    pb.w = ffclib::Vector::Zero(3);
    pb.b = ffclib::Vector::Zero(3);
    pb.mu = ffclib::Vector::Zero(1);
    return pb;
}

void testBlockedContact() {
    auto blocked = [](const ffclib::Problem& pb) {
        try {
            ffclib::contactRho(pb);
        } catch (const std::invalid_argument& e) {
            return std::string(e.what()).find("ill-posed") != std::string::npos;
        }
        return false;
    };
    expect(blocked(weldedPair(0, true)), "contact between welded masses: blocked, reported as possibly ill-posed");
    // With compliance c the relative mobility is 2c / (2 + c) against 2 without the rows.
    const ffclib::Vector rho = ffclib::contactRho(weldedPair(1e-6, true));
    expect(std::abs(rho[0] * 2e-6 / (2 + 1e-6) - 1) < 1e-8, "contact between masses joined by compliant rows: not blocked");
    // Against the ground the welded pair moves as one body of mass 2.
    expect(std::abs(ffclib::contactRho(weldedPair(0, false))[0] - 2) < 1e-12, "contact of the welded pair with the ground: not blocked");
    // Without the rows: mobility 1 + 1 between the masses (rho 1/2), 1 against the ground (rho 1).
    expect(std::abs(ffclib::freeContactRho(weldedPair(0, true))[0] - 0.5) < 1e-15, "free rho between the masses");
    expect(std::abs(ffclib::freeContactRho(weldedPair(0, false))[0] - 1) < 1e-15, "free rho against the ground");
}

}  // namespace

int main() {
    testClosedForm();
    testAgainstDense();
    testBlockedContact();
    return test::finish("test_error");
}
