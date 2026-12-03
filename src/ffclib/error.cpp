#include <ffclib/error.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <Eigen/Eigenvalues>

#include <ffclib/cone.hpp>
#include <ffclib/schur.hpp>

namespace ffclib {

namespace {

double maxAbs(const Vector& x) {
    double m = 0;
    for (const double xi : x) m = nanMax(m, std::abs(xi));
    return m;
}

}  // namespace

double nanMax(double a, double b) {
    return std::isnan(a) || std::isnan(b) ? std::numeric_limits<double>::quiet_NaN() : std::max(a, b);
}

double largestEigenvalue(const Eigen::Matrix3d& A) {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig;
    eig.computeDirect(A, Eigen::EigenvaluesOnly);
    return eig.eigenvalues()[2];  // eigenvalues are sorted in increasing order
}

Vector contactRho(const Problem& pb) {
    Vector rho = Vector::Zero(pb.nc());
    SchurComplement schur(pb);
    for (int c = 0; c < pb.nc(); ++c) {
        const double lambdaMax = largestEigenvalue(schur.delassusBlock(c));
        if (lambdaMax > 0) rho[c] = 1 / lambdaMax;
    }
    return rho;
}

Errors errors(const Problem& pb, const Solution& candidate) {
    return errors(pb, candidate, contactRho(pb));
}

Errors errors(const Problem& pb, const Solution& candidate, const Vector& rhos) {
    const Vector &v = candidate.v, &r = candidate.r, &lambda = candidate.lambda;
    if (v.size() != pb.nv() || r.size() != 3 * pb.nc() || lambda.size() != pb.nb()) throw std::invalid_argument("ffclib errors: v, r or lambda does not match the problem");
    if (rhos.size() != pb.nc()) throw std::invalid_argument("ffclib errors: rho does not match the problem");
    Errors e;

    Vector momentum = pb.M * v - pb.f;
    momentum.noalias() -= pb.H * r;
    momentum.noalias() -= pb.G * lambda;
    e.balance = maxAbs(momentum);

    Vector rows = pb.b;
    rows.noalias() += pb.G.transpose() * v;
    rows.noalias() += pb.C * lambda;
    e.bilateral = maxAbs(rows);

    Vector u = pb.w;
    u.noalias() += pb.H.transpose() * v;
    for (int c = 0; c < pb.nc(); ++c) {
        const double rho = rhos[c];
        if (!(rho > 0)) continue;

        const double mu = pb.mu[c];
        const Eigen::Vector3d rc = r.segment<3>(3 * c), uc = u.segment<3>(3 * c);
        const Eigen::Vector3d shifted(uc[0] + mu * std::hypot(uc[1], uc[2]), uc[1], uc[2]);
        e.coulomb = nanMax(e.coulomb, (rc - projectOntoFrictionCone(rc - rho * shifted, mu)).norm() / rho);
        e.convexified = nanMax(e.convexified, (rc - projectOntoFrictionCone(rc - rho * uc, mu)).norm() / rho);
    }
    return e;
}

}  // namespace ffclib
