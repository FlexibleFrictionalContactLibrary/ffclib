// The closed-form local solver (solver/local.hpp): random 3 x 3 problems with condition numbers up to 1e6,
// friction coefficients between 0.1 and 10 and frictionless ones, for both laws: a solution is always found and
// its local natural map vanishes to round-off; the convexified solution agrees with a long accelerated projected
// gradient run; Coulomb's sliding solution of a closed-form case.

#include <cmath>
#include <random>
#include <string>

#include <Eigen/Eigenvalues>
#include <Eigen/QR>

#include <ffclib/cone.hpp>
#include <ffclib/solver/local.hpp>

#include "common.hpp"

namespace {

using test::expect;

struct Case {
    Eigen::Matrix3d W;
    Eigen::Vector3d q;
    double mu;
    double lambdaMax;
};

Case randomCase(std::mt19937& gen, int index) {
    std::uniform_real_distribution<double> u(-1, 1);
    const Eigen::Matrix3d R = Eigen::Matrix3d::NullaryExpr([&] { return u(gen); });
    const Eigen::Matrix3d O = Eigen::HouseholderQR<Eigen::Matrix3d>(R).householderQ();
    const Eigen::Vector3d spectrum(std::pow(10, 3 * u(gen)), std::pow(10, 3 * u(gen)), std::pow(10, 3 * u(gen)));
    Case c;
    c.W = O * spectrum.asDiagonal() * O.transpose();
    c.W = (c.W + c.W.transpose()) / 2;
    c.q = Eigen::Vector3d::NullaryExpr([&] { return u(gen); }) * std::pow(10, 2 * u(gen));
    c.mu = index % 10 == 0 ? 0 : std::pow(10, u(gen));
    c.lambdaMax = spectrum.maxCoeff();
    return c;
}

double residual(const Case& c, ffclib::Law law, const Eigen::Vector3d& r) {
    Eigen::Vector3d uHat = c.W * r + c.q;
    if (law == ffclib::Law::Coulomb) uHat[0] += c.mu * std::hypot(uHat[1], uHat[2]);
    return (r - ffclib::projectOntoFrictionCone(r - uHat / c.lambdaMax, c.mu)).norm() * c.lambdaMax;
}

void testRandom() {
    constexpr int kCases = 5000;
    for (const ffclib::Law law : {ffclib::Law::Convexified, ffclib::Law::Coulomb}) {
        std::mt19937 gen(7);
        int failed = 0;
        double worst = 0;
        for (int i = 0; i < kCases; ++i) {
            const Case c = randomCase(gen, i);
            Eigen::Vector3d r;
            if (!ffclib::solveLocal(c.W, c.q, c.mu, law, Eigen::Vector3d::Zero(), r)) {
                ++failed;
                continue;
            }
            worst = std::max(worst, residual(c, law, r) / c.q.norm());
        }
        const std::string what = law == ffclib::Law::Coulomb ? "Coulomb's law" : "convexified law";
        expect(failed == 0, "random local problems are all solved, " + what);
        expect(worst <= 1e-9, "random local problems: natural map at round-off, " + what);
    }
}

// The convexified local problem is min 1/2 r^T W r + q^T r over K_mu; FISTA with step 1 / lambda_max converges to
// its unique solution.
void testAgainstProjectedGradient() {
    std::mt19937 gen(11);
    std::uniform_real_distribution<double> u(-1, 1);
    for (int i = 0; i < 50; ++i) {
        const Eigen::Matrix3d A = Eigen::Matrix3d::NullaryExpr([&] { return u(gen); });
        const Eigen::Matrix3d W = A * A.transpose() + 0.5 * Eigen::Matrix3d::Identity();
        const Eigen::Vector3d q = Eigen::Vector3d::NullaryExpr([&] { return u(gen); });
        const double mu = 0.2 + 0.8 * (u(gen) + 1) / 2, step = 1 / Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(W).eigenvalues()[2];
        Eigen::Vector3d x = Eigen::Vector3d::Zero(), y = x;
        double t = 1;
        for (int k = 0; k < 20000; ++k) {
            const Eigen::Vector3d next = ffclib::projectOntoFrictionCone(y - step * (W * y + q), mu);
            const double tNext = (1 + std::sqrt(1 + 4 * t * t)) / 2;
            y = next + (t - 1) / tNext * (next - x);
            x = next;
            t = tNext;
        }
        Eigen::Vector3d r;
        expect(ffclib::solveLocal(W, q, mu, ffclib::Law::Convexified, Eigen::Vector3d::Zero(), r) && (r - x).norm() <= 1e-8 * std::max(1.0, x.norm()),
               "convexified local solution equals the projected gradient limit, case " + std::to_string(i));
    }
}

// W = I, q = (-1, 2, 0), mu = 0.5: Coulomb's law slides with r = (1, -0.5, 0), u = (0, 1.5, 0).
void testClosedForm() {
    Eigen::Vector3d r;
    const bool ok = ffclib::solveLocal(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-1, 2, 0), 0.5, ffclib::Law::Coulomb, Eigen::Vector3d::Zero(), r);
    expect(ok && (r - Eigen::Vector3d(1, -0.5, 0)).norm() <= 1e-14, "Coulomb sliding in closed form");
    // Convexified, same data: r and u on their cones' boundaries and orthogonal.
    const bool okConvex = ffclib::solveLocal(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-1, 2, 0), 0.5, ffclib::Law::Convexified, Eigen::Vector3d::Zero(), r);
    const Eigen::Vector3d u = r + Eigen::Vector3d(-1, 2, 0);
    expect(okConvex && std::abs(u[0] - 0.5 * std::hypot(u[1], u[2])) <= 1e-14 && std::abs(std::hypot(r[1], r[2]) - 0.5 * r[0]) <= 1e-14 && std::abs(r.dot(u)) <= 1e-14,
           "convexified sliding: both on their cone's boundary and orthogonal");
}

}  // namespace

int main() {
    testRandom();
    testAgainstProjectedGradient();
    testClosedForm();
    return test::finish("test_local");
}
