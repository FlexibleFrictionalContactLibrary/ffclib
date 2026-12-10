#pragma once

// Helpers shared by the tests: a failure counter and a random problem.

#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <ffclib/io.hpp>

namespace test {

inline int failures = 0;

inline void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAILED: " << what << '\n';
    }
}

// One point mass (dofs 0-2, m = 2) on the ground with the contact frame (N, T1, T2) = (e_z, e_x, e_y),
// mu = 0.5, and a slider (dof 3, m = 2) on a compliant spring row: G = e_3, C = 0.5, b = -0.2, so that
// lambda = 0.2 and v_3 = 0.1. f is the momentum without forces:
//   kSticking: r = (1, -0.3, 0), v = (0, 0, 0, 0.1)
//   kSliding:  r = (1, -0.5, 0), v = (0.75, 0, 0, 0.1) (Coulomb's law)
inline const Eigen::Vector4d kSticking(0.3, 0, -1, 0);
inline const Eigen::Vector4d kSliding(2, 0, -1, 0);

inline ffclib::Problem pointMass(const Eigen::Vector4d& f) {
    ffclib::Problem pb;
    pb.M.resize(4, 4);
    for (int i = 0; i < 4; ++i) pb.M.insert(i, i) = 2;
    pb.H.resize(4, 3);
    pb.H.insert(2, 0) = 1;
    pb.H.insert(0, 1) = 1;
    pb.H.insert(1, 2) = 1;
    pb.G.resize(4, 1);
    pb.G.insert(3, 0) = 1;
    pb.C.resize(1, 1);
    pb.C.insert(0, 0) = 0.5;
    pb.f = f;
    pb.w = ffclib::Vector::Zero(3);
    pb.mu = ffclib::Vector::Constant(1, 0.5);
    pb.b = ffclib::Vector::Constant(1, -0.2);
    return pb;
}

inline int finish(const char* name) {
    std::cout << name << (failures ? ": FAILED " + std::to_string(failures) : std::string(": all passed")) << '\n';
    return failures ? 1 : 0;
}

// `bodies` rigid bodies (6 dofs each), nc contacts (every third frictionless), nb bilateral rows. With `coupledMass`,
// M couples two rotational dofs per body (not diagonal, still positive definite). With `compliant`, the first
// half of the rows is compliant: a 2 x 2 block of rows 0 and 1, the others diagonal. Also a random solution,
// two guesses and info strings.
inline ffclib::Record randomRecord(int bodies, int nc, int nb, bool compliant, bool coupledMass, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> u(-1, 1), pos(0.5, 2);
    auto random = [&](Eigen::Index size) { return ffclib::Vector(ffclib::Vector::NullaryExpr(size, [&] { return u(gen); })); };
    const int nv = 6 * bodies;
    ffclib::Record rec;
    ffclib::Problem& pb = rec.problem;
    std::vector<Eigen::Triplet<double>> t;
    for (int i = 0; i < nv; ++i) t.emplace_back(i, i, pos(gen));
    if (coupledMass)
        for (int b = 0; b < bodies; ++b) {
            const double c = 0.1 * u(gen);
            t.emplace_back(6 * b + 3, 6 * b + 4, c);
            t.emplace_back(6 * b + 4, 6 * b + 3, c);
        }
    pb.M.resize(nv, nv);
    pb.M.setFromTriplets(t.begin(), t.end());
    t.clear();
    for (int c = 0; c < nc; ++c)
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 6; ++i) t.emplace_back(6 * (c % bodies) + i, 3 * c + j, u(gen));
    pb.H.resize(nv, 3 * nc);
    pb.H.setFromTriplets(t.begin(), t.end());
    t.clear();
    for (int k = 0; k < nb; ++k)
        for (int i = 0; i < 6; ++i) t.emplace_back(6 * (k % bodies) + i, k, u(gen));
    pb.G.resize(nv, nb);
    pb.G.setFromTriplets(t.begin(), t.end());
    t.clear();
    if (compliant) {
        for (int k = 0; k < nb / 2; ++k) t.emplace_back(k, k, 1 + pos(gen));
        if (nb >= 2) {
            t.emplace_back(0, 1, 0.2);
            t.emplace_back(1, 0, 0.2);
        }
    }
    pb.C.resize(nb, nb);
    pb.C.setFromTriplets(t.begin(), t.end());
    pb.f = random(nv);
    pb.w = random(3 * nc);
    pb.b = random(nb);
    pb.mu = ffclib::Vector::NullaryExpr(nc, [&] { return 0.3 + 0.2 * u(gen); });
    for (int c = 2; c < nc; c += 3) pb.mu[c] = 0;

    rec.info = {"random problem", "test::randomRecord", compliant ? "compliant" : ""};
    rec.solution = ffclib::Solution{random(nv), random(3 * nc), random(nb)};
    rec.guesses = {ffclib::Solution{random(nv), random(3 * nc), random(nb)}, ffclib::Solution{random(nv), random(3 * nc), random(nb)}};
    return rec;
}

// randomRecord(bodies, nc, nb, ...) made feasible for v = 0: w_c inside K_mu* and b = 0 on the rows without
// compliance. The convexified law then has a solution.
inline ffclib::Problem feasibleProblem(int bodies = 4, int nc = 10, int nb = 6, unsigned seed = 13) {
    ffclib::Problem pb = randomRecord(bodies, nc, nb, true, true, seed).problem;
    for (int c = 0; c < pb.nc(); ++c) pb.w[3 * c] = std::abs(pb.w[3 * c]) + pb.mu[c] * std::hypot(pb.w[3 * c + 1], pb.w[3 * c + 2]);
    for (int k = 0; k < pb.nb(); ++k)
        if (pb.C.coeff(k, k) == 0) pb.b[k] = 0;
    return pb;
}

// n point masses (m = 1, dofs 3i..3i+2) on the ground (N = e_z, T = e_x, e_y, mu = 0.3), joined by stiff springs:
// three compliant rows per neighbour pair on the relative velocity, C = compliance I, b = 0. f: gravity on every
// mass and a lateral push on the first.
inline ffclib::Problem stiffChain(int n, double compliance) {
    ffclib::Problem pb;
    const int nv = 3 * n, nb = 3 * (n - 1);
    std::vector<Eigen::Triplet<double>> t;
    pb.M.resize(nv, nv);
    for (int i = 0; i < nv; ++i) t.emplace_back(i, i, 1.0);
    pb.M.setFromTriplets(t.begin(), t.end());
    t.clear();
    pb.H.resize(nv, 3 * n);
    for (int i = 0; i < n; ++i) {
        t.emplace_back(3 * i + 2, 3 * i, 1.0);
        t.emplace_back(3 * i, 3 * i + 1, 1.0);
        t.emplace_back(3 * i + 1, 3 * i + 2, 1.0);
    }
    pb.H.setFromTriplets(t.begin(), t.end());
    t.clear();
    pb.G.resize(nv, nb);
    for (int i = 0; i + 1 < n; ++i)
        for (int j = 0; j < 3; ++j) {
            t.emplace_back(3 * i + j, 3 * i + j, -1.0);
            t.emplace_back(3 * (i + 1) + j, 3 * i + j, 1.0);
        }
    pb.G.setFromTriplets(t.begin(), t.end());
    t.clear();
    pb.C.resize(nb, nb);
    for (int k = 0; k < nb; ++k) t.emplace_back(k, k, compliance);
    pb.C.setFromTriplets(t.begin(), t.end());
    pb.f = ffclib::Vector::Zero(nv);
    for (int i = 0; i < n; ++i) pb.f[3 * i + 2] = -0.1;
    pb.f[0] = 0.5;
    pb.w = ffclib::Vector::Zero(3 * n);
    pb.b = ffclib::Vector::Zero(nb);
    pb.mu = ffclib::Vector::Constant(n, 0.3);
    return pb;
}

// stiffChain(n, compliance) with a mixed contact state: random lateral pushes on every mass, a few masses
// lifted (take-off), random friction coefficients in [0.1, 1], so that sticking, sliding and separating contacts
// occur together.
inline ffclib::Problem mixedChain(int n, double compliance, unsigned seed) {
    ffclib::Problem pb = stiffChain(n, compliance);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> u(-1, 1);
    for (int i = 0; i < n; ++i) {
        pb.f[3 * i] = 0.2 * u(gen);
        pb.f[3 * i + 1] = 0.2 * u(gen);
        pb.f[3 * i + 2] = i % 7 == 3 ? 0.4 : -0.1 + 0.05 * u(gen);
        pb.mu[i] = 0.55 + 0.45 * u(gen);
    }
    return pb;
}

// Two point masses of mass 1 (velocities 0-2 and 3-5) welded by three rows v_2 - v_1 = 0 with compliance
// `compliance` (0: none), and one frictionless contact: between the two masses (normal along x) or between mass 1 and
// the ground.
inline ffclib::Problem weldedPair(double compliance, bool betweenMasses) {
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

}  // namespace test
