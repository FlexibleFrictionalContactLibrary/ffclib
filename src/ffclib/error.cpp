#include <ffclib/error.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include <Eigen/Eigenvalues>

#include <ffclib/cone.hpp>
#include <ffclib/schur.hpp>

namespace ffclib {

namespace {

// Maximum that keeps NaN (std::max may drop it).
double nanMax(double a, double b) {
    return std::isnan(a) || std::isnan(b) ? std::numeric_limits<double>::quiet_NaN() : std::max(a, b);
}

double maxAbs(const Vector& x) {
    double m = 0;
    for (const double xi : x) m = nanMax(m, std::abs(xi));
    return m;
}

}  // namespace

Errors errors(const Problem& pb, const Solution& candidate) {
    const Vector &v = candidate.v, &r = candidate.r, &lambda = candidate.lambda;
    if (v.size() != pb.nv() || r.size() != 3 * pb.nc() || lambda.size() != pb.nb()) throw std::invalid_argument("ffclib errors: v, r or lambda does not match the problem");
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
    SchurComplement schur(pb);
    std::vector<int> blockRows;
    std::vector<double> blockValues;
    std::unique_ptr<MassInverse> Minv;  // only for contacts that the bilateral rows block completely
    for (int c = 0; c < pb.nc(); ++c) {
        schur.contactBlock(c, blockRows, blockValues);
        double lambdaMax = 0;
        if (!blockRows.empty()) {
            const double rho = contactStep(delassusBlock(blockRows, blockValues, schur.inverseD()));
            if (rho > 0) {
                lambdaMax = 1 / rho;
            } else {
                // W_cc = 0: the contact's velocity does not depend on its percussion; the unconstrained mobility.
                if (!Minv) Minv = std::make_unique<MassInverse>(pb.M);
                const Eigen::MatrixXd Hc = pb.H.middleCols(3 * c, 3);
                Eigen::MatrixXd MinvHc(Hc.rows(), 3);
                for (int j = 0; j < 3; ++j) MinvHc.col(j) = (*Minv)(Vector(Hc.col(j)));
                const Eigen::Matrix3d D = Hc.transpose() * MinvHc;
                const double rhoMass = contactStep(D);
                lambdaMax = rhoMass > 0 ? 1 / rhoMass : 0;
            }
        }
        if (!(lambdaMax > 0)) continue;
        const double rho = 1 / lambdaMax;

        const double mu = pb.mu[c];
        const Eigen::Vector3d rc = r.segment<3>(3 * c), uc = u.segment<3>(3 * c);
        const Eigen::Vector3d shifted(uc[0] + mu * std::hypot(uc[1], uc[2]), uc[1], uc[2]);
        e.coulomb = nanMax(e.coulomb, (rc - projectOntoCone(rc - rho * shifted, mu)).norm() * lambdaMax);
        e.convexified = nanMax(e.convexified, (rc - projectOntoCone(rc - rho * uc, mu)).norm() * lambdaMax);
    }
    return e;
}

}  // namespace ffclib
