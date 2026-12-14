#include <ffclib/solver/gauss_seidel.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include <Eigen/Eigenvalues>

#include <ffclib/cone.hpp>
#include <ffclib/error.hpp>
#include <ffclib/solver/nesterov.hpp>

namespace ffclib {

Result gaussSeidel(const Problem& pb, const GaussSeidelSettings& st, const Solution* guess) {
    const auto start = std::chrono::steady_clock::now();
    const int nc = pb.nc(), nb = pb.nb();
    if (!(st.relaxation > 0 && st.relaxation < 2) || !(st.atol > 0) || !(st.rtol >= 0) || st.max_sweeps < 0) throw std::invalid_argument("ffclib Gauss-Seidel: invalid settings");
    if (guess && (guess->r.size() != 3 * nc || guess->lambda.size() != nb)) throw std::invalid_argument("ffclib Gauss-Seidel: the guess does not match the problem");

    const MassInverse Minv(pb.M);
    const CSC MinvH = Minv(pb.H), MinvG = Minv(pb.G);
    // Diagonal entries of the Delassus matrix of the bilateral rows, G_k^T M^-1 G_k + C_kk.
    Vector rowDiagonal(nb);
    for (int k = 0; k < nb; ++k) rowDiagonal[k] = pb.G.col(k).dot(MinvG.col(k)) + pb.C.coeff(k, k);
    // Step of each contact, rho_c = 1 / lambda_max(H_c^T M^-1 H_c); 0 if the contact acts on no velocity.
    Vector rho = Vector::Zero(nc);
    for (int c = 0; c < nc; ++c) {
        Eigen::Matrix3d W;
        for (int i = 0; i < 3; ++i)
            for (int j = i; j < 3; ++j) W(i, j) = W(j, i) = pb.H.col(3 * c + i).dot(MinvH.col(3 * c + j));
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig;
        eig.computeDirect(W, Eigen::EigenvaluesOnly);
        if (eig.eigenvalues()[2] > 0) rho[c] = 1 / eig.eigenvalues()[2];
    }

    // v = M^-1 (f + H r + G lambda), with the factorization above (velocity() would factorize M again).
    auto velocityOf = [&](const Vector& r, const Vector& lambda) {
        Vector force = pb.f;
        force.noalias() += pb.H * r;
        force.noalias() += pb.G * lambda;
        return Minv(force);
    };

    Result res;
    Solution& s = res.solution;
    s.r = guess ? guess->r : Vector::Zero(3 * nc);
    s.lambda = guess ? guess->lambda : Vector::Zero(nb);
    Vector v = velocityOf(s.r, s.lambda);

    auto relative = [&](double error, double scale) { return error / (st.atol + st.rtol * scale); };
    Nesterov nesterov(st.nesterov, {&s.r, &s.lambda}, {&v});
    int sweep = 0;
    double firstError = 0;
    res.status = "sweep limit";
    while (sweep < st.max_sweeps) {
        nesterov.beforeSweep();
        // Largest error of the sweep relative to its tolerance (<= 1: converged), and absolute (velocity units) for
        // Nesterov's restart: the relative one saturates at 1 / rtol where an error is as large as its scale.
        double worst = 0, largest = 0;
        auto note = [&](double error, double scale) {
            worst = nanMax(worst, relative(error, scale));
            largest = nanMax(largest, error);
        };
        for (int k = 0; k < nb; ++k) {
            if (!(rowDiagonal[k] > 0)) continue;
            const double velocityTerms = pb.G.col(k).dot(v) + pb.b[k];
            const double residual = velocityTerms + pb.C.col(k).dot(s.lambda);
            note(std::abs(residual), std::abs(velocityTerms));
            const double delta = -st.relaxation * residual / rowDiagonal[k];
            s.lambda[k] += delta;
            v += delta * MinvG.col(k);
        }
        for (int c = 0; c < nc; ++c) {
            if (rho[c] == 0) continue;
            Eigen::Vector3d u;
            for (int j = 0; j < 3; ++j) u[j] = pb.H.col(3 * c + j).dot(v) + pb.w[3 * c + j];
            Eigen::Vector3d uHat = u;
            if (st.law == Law::Coulomb) uHat[0] += pb.mu[c] * tangentialNorm(u[1], u[2]);
            const double step = st.relaxation * rho[c];
            const Eigen::Vector3d rc = s.r.segment<3>(3 * c);
            const Eigen::Vector3d delta = projectOntoFrictionCone(rc - step * uHat, pb.mu[c]) - rc;
            note(std::abs(delta[0]) / step, std::abs(u[0]));
            note(tangentialNorm(delta[1], delta[2]) / step, tangentialNorm(u[1], u[2]));
            s.r.segment<3>(3 * c) += delta;
            for (int j = 0; j < 3; ++j) v += delta[j] * MinvH.col(3 * c + j);
        }
        ++sweep;
        if (sweep == 1) firstError = largest;
        if (std::isnan(worst) || diverged(largest, firstError)) {
            res.status = "diverged";
            break;
        }
        if (worst <= 1) {
            res.converged = true;
            res.status = "converged";
            break;
        }
        nesterov.afterSweep(largest);
    }
    nesterov.finish();
    res.iterations = sweep;
    s.v = velocityOf(s.r, s.lambda);  // without the round-off accumulated by the updates
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    res.errors = errors(pb, s);
    return res;
}

}  // namespace ffclib
