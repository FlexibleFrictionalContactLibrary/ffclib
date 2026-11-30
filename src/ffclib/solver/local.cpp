#include <ffclib/solver/local.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include <Eigen/Eigenvalues>
#include <Eigen/LU>

#include <ffclib/cone.hpp>

namespace ffclib {

namespace {

constexpr int kMaxDegree = 4;
constexpr double kTrimTolerance = 1e-14;      // leading coefficients below this, relative to the largest, are zero
constexpr double kImaginaryTolerance = 1e-6;  // roots with a smaller relative imaginary part count as real
constexpr int kPolishSteps = 8;
constexpr double kAcceptTolerance = 1e-9;  // local natural map relative to the problem's scale
constexpr int kNewtonSteps = 6;            // semismooth Newton steps on the natural map that refine each candidate  // local natural map relative to the problem's scale

// Polynomials in a, coefficients from degree 0 up.
using Poly = std::array<double, kMaxDegree + 1>;

Poly multiply(const Poly& x, const Poly& y) {
    Poly z{};
    for (int i = 0; i <= kMaxDegree; ++i)
        for (int j = 0; i + j <= kMaxDegree; ++j) z[i + j] += x[i] * y[j];
    return z;
}

Poly subtract(const Poly& x, const Poly& y) {
    Poly z;
    for (int i = 0; i <= kMaxDegree; ++i) z[i] = x[i] - y[i];
    return z;
}

// The real roots of p.
std::vector<double> realRoots(const Poly& p) {
    double scale = 0;
    for (const double c : p) scale = std::max(scale, std::abs(c));
    if (scale == 0) return {};
    int degree = kMaxDegree;
    while (degree > 0 && std::abs(p[degree]) <= kTrimTolerance * scale) --degree;
    if (degree == 0) return {};
    Eigen::MatrixXd companion = Eigen::MatrixXd::Zero(degree, degree);
    for (int i = 1; i < degree; ++i) companion(i, i - 1) = 1;
    for (int i = 0; i < degree; ++i) companion(i, degree - 1) = -p[i] / p[degree];
    const Eigen::EigenSolver<Eigen::MatrixXd> eig(companion, false);
    std::vector<double> roots;
    for (int i = 0; i < degree; ++i) {
        const std::complex<double> z = eig.eigenvalues()[i];
        if (std::abs(z.imag()) <= kImaginaryTolerance * std::max(1.0, std::abs(z.real()))) roots.push_back(z.real());
    }
    return roots;
}

// The local natural map ||r - proj_K(r - rho u_hat)|| / rho, velocity units.
double localResidual(const Eigen::Matrix3d& W, const Eigen::Vector3d& q, double mu, Law law, const Eigen::Vector3d& r, double rho) {
    Eigen::Vector3d u = W * r + q;
    if (law == Law::Coulomb) u[0] += mu * std::hypot(u[1], u[2]);
    return (r - projectOntoCone(r - rho * u, mu)).norm() / rho;
}

// The natural map F(r) = r - proj_K(r - rho u_hat(r)) and its generalized Jacobian I - J_P (I - rho T W), with
// J_P the Jacobian of the projection and T = d u_hat / d u (Coulomb: I + mu e_N (0, u_T / ||u_T||)^T).
Eigen::Vector3d naturalMap(const Eigen::Matrix3d& W, const Eigen::Vector3d& q, double mu, Law law, const Eigen::Vector3d& r, double rho, Eigen::Matrix3d* jacobian) {
    const Eigen::Vector3d u = W * r + q;
    Eigen::Vector3d uHat = u;
    Eigen::Matrix3d T = Eigen::Matrix3d::Identity();
    const double uT = std::hypot(u[1], u[2]);
    if (law == Law::Coulomb) {
        uHat[0] += mu * uT;
        if (uT > 0) {
            T(0, 1) = mu * u[1] / uT;
            T(0, 2) = mu * u[2] / uT;
        }
    }
    const Eigen::Vector3d z = r - rho * uHat;
    if (jacobian) {
        Eigen::Matrix3d J = Eigen::Matrix3d::Zero();  // Jacobian of proj_K at z
        const double zT = std::hypot(z[1], z[2]);
        if (zT <= mu * z[0]) {
            J.setIdentity();
        } else if (mu * zT > -z[0] && zT > 0) {
            const Eigen::Vector3d t(0, z[1] / zT, z[2] / zT);
            const Eigen::Vector3d w = (Eigen::Vector3d(1, 0, 0) + mu * t) / std::sqrt(1 + mu * mu);
            const double a = (z[0] + mu * zT) / (1 + mu * mu);
            Eigen::Matrix3d tangentialProjector = Eigen::Matrix3d::Zero();
            tangentialProjector.bottomRightCorner<2, 2>() = Eigen::Matrix2d::Identity() - t.tail<2>() * t.tail<2>().transpose();
            J = w * w.transpose() + (mu * a / zT) * tangentialProjector;
        }
        *jacobian = Eigen::Matrix3d::Identity() - J * (Eigen::Matrix3d::Identity() - rho * T * W);
    }
    return r - projectOntoCone(z, mu);
}

// Semismooth Newton steps on the natural map from r, kept while they decrease it.
void refine(const Eigen::Matrix3d& W, const Eigen::Vector3d& q, double mu, Law law, double rho, Eigen::Vector3d& r) {
    Eigen::Matrix3d jacobian;
    Eigen::Vector3d F = naturalMap(W, q, mu, law, r, rho, &jacobian);
    for (int step = 0; step < kNewtonSteps && !F.isZero(0); ++step) {
        const Eigen::Vector3d next = r - jacobian.fullPivLu().solve(F);
        Eigen::Matrix3d nextJacobian;
        const Eigen::Vector3d nextF = naturalMap(W, q, mu, law, next, rho, &nextJacobian);
        if (!next.allFinite() || !(nextF.norm() < F.norm())) break;
        r = next;
        F = nextF;
        jacobian = nextJacobian;
    }
}

}  // namespace

bool solveLocal(const Eigen::Matrix3d& W, const Eigen::Vector3d& q, double mu, Law law, const Eigen::Vector3d& previous, Eigen::Vector3d& r) {
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spectrum(W, Eigen::EigenvaluesOnly);
    if (!(spectrum.eigenvalues()[0] > 0)) return false;
    const double rho = 1 / spectrum.eigenvalues()[2];
    // Scale of the problem for the acceptance test: the velocities that r and q produce.
    const double scale = std::max(q.norm(), std::numeric_limits<double>::min());

    std::vector<Eigen::Vector3d> candidates;
    if (mu == 0) {
        // Frictionless: r = (max(0, -q_N / W_NN), 0, 0) solves r_N >= 0 ⊥ u_N >= 0 with r_T = 0.
        candidates.emplace_back(std::max(0.0, -q[0] / W(0, 0)), 0, 0);
    } else {
        candidates.emplace_back(Eigen::Vector3d::Zero());  // take-off
        candidates.push_back(-W.ldlt().solve(q));          // sticking
        // The convexified solution is unique: take-off or sticking, when they hold exactly, need no quartic.
        if (law == Law::Convexified) {
            const Eigen::Vector3d& stick = candidates.back();
            if (mu * std::hypot(q[1], q[2]) <= q[0]) {
                r.setZero();
                return true;
            }
            if (std::hypot(stick[1], stick[2]) <= mu * stick[0]) {
                r = stick;
                return true;
            }
        }

        Eigen::Vector3d B;  // diagonal of B
        if (law == Law::Coulomb)
            B << 0, 1, 1;
        else
            B << -mu, 1 / mu, 1 / mu;
        const Eigen::Vector3d Q(-mu * mu, 1, 1);
        // Normalize W and q by their scale (r is unchanged, a scales with it) for well-scaled coefficients.
        const double s = W.trace() / 3;
        const Eigen::Matrix3d Ws = W / s;
        const Eigen::Vector3d qs = q / s;

        std::array<std::array<Poly, 3>, 3> A{};  // A = Ws + a B
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                A[i][j][0] = Ws(i, j);
                if (i == j) A[i][j][1] = B[i];
            }
        auto cof = [&](int i0, int j0, int i1, int j1, int i2, int j2, int i3, int j3) { return subtract(multiply(A[i0][j0], A[i1][j1]), multiply(A[i2][j2], A[i3][j3])); };
        std::array<std::array<Poly, 3>, 3> adj;
        adj[0][0] = cof(1, 1, 2, 2, 1, 2, 2, 1);
        adj[0][1] = cof(0, 2, 2, 1, 0, 1, 2, 2);
        adj[0][2] = cof(0, 1, 1, 2, 0, 2, 1, 1);
        adj[1][0] = cof(1, 2, 2, 0, 1, 0, 2, 2);
        adj[1][1] = cof(0, 0, 2, 2, 0, 2, 2, 0);
        adj[1][2] = cof(0, 2, 1, 0, 0, 0, 1, 2);
        adj[2][0] = cof(1, 0, 2, 1, 1, 1, 2, 0);
        adj[2][1] = cof(0, 1, 2, 0, 0, 0, 2, 1);
        adj[2][2] = cof(0, 0, 1, 1, 0, 1, 1, 0);
        Poly p{};
        for (int i = 0; i < 3; ++i) {
            Poly n{};
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k <= kMaxDegree; ++k) n[k] += adj[i][j][k] * qs[j];
            const Poly n2 = multiply(n, n);
            for (int k = 0; k <= kMaxDegree; ++k) p[k] += Q[i] * n2[k];
        }

        for (double a : realRoots(p)) {
            if (!(a > 0)) continue;
            // Newton's method on h(a) = r^T Q r, r = -(Ws + a B)^-1 qs, dr/da = -(Ws + a B)^-1 B r.
            Eigen::Vector3d ra;
            for (int step = 0; step <= kPolishSteps; ++step) {
                const Eigen::PartialPivLU<Eigen::Matrix3d> lu(Ws + a * Eigen::Matrix3d(B.asDiagonal()));
                ra = -lu.solve(qs);
                if (step == kPolishSteps) break;
                const Eigen::Vector3d dr = -lu.solve(B.cwiseProduct(ra));
                const double h = ra.dot(Q.cwiseProduct(ra)), dh = 2 * ra.dot(Q.cwiseProduct(dr));
                if (dh == 0) break;
                const double next = a - h / dh;
                if (!(next > 0) || next == a) break;
                a = next;
            }
            if (ra.allFinite() && ra[0] > 0) candidates.push_back(ra);
        }
    }

    for (Eigen::Vector3d& c : candidates) refine(W, q, mu, law, rho, c);

    bool found = false;
    double bestResidual = 0, bestDistance = 0;
    for (const Eigen::Vector3d& c : candidates) {
        const double residual = localResidual(W, q, mu, law, c, rho);
        if (!(residual <= kAcceptTolerance * scale)) continue;
        const double distance = (c - previous).norm();
        // Convexified: unique, take the most accurate candidate; Coulomb: the valid one closest to `previous`.
        const bool better = law == Law::Convexified ? residual < bestResidual : distance < bestDistance;
        if (!found || better) {
            found = true;
            bestResidual = residual;
            bestDistance = distance;
            r = c;
        }
    }
    return found;
}

}  // namespace ffclib
