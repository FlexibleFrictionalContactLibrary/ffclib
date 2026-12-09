// Orderings and the LDL^T factor (ordering.hpp, schur.hpp):
//   1. every ordering is a permutation (random graph, disconnected graph, a single vertex, empty);
//   2. a chain (stiffChain's KKT matrix): nested dissection keeps the elimination tree low, AMD makes it a path;
//   3. LdltFactor in every ordering: solve and the forward substitution Y^T D^-1 Y = B^T A^-1 B against dense
//      references, and the signs of D, for a positive definite matrix, a quasi-definite (KKT) matrix and a KKT matrix
//      with rows without compliance (zero diagonal, moved behind their velocities);
//   4. a chain of masses, each held by a row without compliance (degree one, so minimum degree eliminates it before
//      its velocity): factorized in every ordering;
// METIS is tested where it was built (FFCLIB_WITH_METIS), skipped otherwise.

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <ffclib/ordering.hpp>
#include <ffclib/schur.hpp>

#include "common.hpp"

namespace {

using test::expect;

std::vector<std::pair<ffclib::Ordering, std::string>> orderings() {
    std::vector<std::pair<ffclib::Ordering, std::string>> all = {{ffclib::Ordering::AMD, "AMD"}, {ffclib::Ordering::NestedDissection, "nested dissection"}};
    try {
        ffclib::eliminationOrder(ffclib::CSC(1, 1), ffclib::Ordering::METIS);
        all.emplace_back(ffclib::Ordering::METIS, "METIS");
    } catch (const std::invalid_argument&) {
        std::cout << "METIS: not built, skipped\n";
    }
    return all;
}

bool isPermutation(std::vector<int> order, int n) {
    if (static_cast<int>(order.size()) != n) return false;
    std::sort(order.begin(), order.end());
    for (int i = 0; i < n; ++i)
        if (order[i] != i) return false;
    return true;
}

// Symmetric random pattern (lower triangle with diagonal) of n vertices, each joined to `degree` random others; with
// `components` > 1 the vertices i and j are joined only if i % components == j % components.
ffclib::CSC randomPattern(int n, int degree, int components, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> pick(0, n - 1);
    std::vector<Eigen::Triplet<double>> t;
    for (int i = 0; i < n; ++i) {
        t.emplace_back(i, i, 1.0);
        for (int k = 0; k < degree; ++k) {
            const int j = pick(gen);
            if (j != i && i % components == j % components) t.emplace_back(std::max(i, j), std::min(i, j), 1.0);
        }
    }
    ffclib::CSC A(n, n);
    A.setFromTriplets(t.begin(), t.end());
    return A;
}

// K = [M, G; G^T, -C] of a problem, lower triangle (as SchurComplement factorizes it).
ffclib::CSC kkt(const ffclib::Problem& pb) {
    const int nv = pb.nv(), nb = pb.nb();
    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(nv + nb, nv + nb);
    K.topLeftCorner(nv, nv) = Eigen::MatrixXd(pb.M);
    K.bottomLeftCorner(nb, nv) = Eigen::MatrixXd(pb.G).transpose();
    K.bottomRightCorner(nb, nb) = -Eigen::MatrixXd(pb.C);
    const ffclib::CSC full = K.sparseView();
    return ffclib::CSC(full.triangularView<Eigen::Lower>());
}

void testPermutations() {
    for (const auto& [ordering, name] : orderings()) {
        expect(isPermutation(ffclib::eliminationOrder(randomPattern(500, 3, 1, 1), ordering), 500), name + ": permutation of a random graph");
        expect(isPermutation(ffclib::eliminationOrder(randomPattern(300, 4, 5, 2), ordering), 300), name + ": permutation of a disconnected graph");
        expect(isPermutation(ffclib::eliminationOrder(randomPattern(1, 0, 1, 3), ordering), 1), name + ": a single vertex");
        expect(ffclib::eliminationOrder(ffclib::CSC(0, 0), ordering).empty(), name + ": empty");
    }
}

void testChainHeight() {
    const ffclib::Problem pb = test::stiffChain(400, 1e-8);  // K: 1200 velocities, 1197 rows
    const ffclib::CSC K = kkt(pb);
    const int n = static_cast<int>(K.rows());
    const ffclib::LdltFactor amd(K, ffclib::Ordering::AMD), nd(K, ffclib::Ordering::NestedDissection);
    std::cout << "chain of 400 masses (n = " << n << "): height AMD " << amd.height() << ", nested dissection " << nd.height() << "; nnz L " << amd.nonZeros() << ", " << nd.nonZeros() << '\n';
    // A chain bisected log2(400) ~ 9 times by separators of one mass and its rows (<= 9 vertices), leaves of <= 32.
    expect(nd.height() < n / 10, "chain: nested dissection keeps the elimination tree low");
    // The x, y and z rows of stiffChain are decoupled: K is three separate chains of n / 3 rows each.
    expect(amd.height() > n / 4, "chain: AMD orders each chain sequentially (the reason for nested dissection)");
    expect(nd.nonZeros() < 3 * amd.nonZeros(), "chain: nested dissection adds little fill");
}

void testFactor() {
    // Positive definite: M of a random problem with coupled mass; quasi-definite: its KKT matrix (compliant rows).
    const ffclib::Problem pb = test::randomRecord(6, 8, 10, true, true, 5).problem;
    ffclib::Problem compliant = pb;  // every row compliant: K quasi-definite, every ordering has 1 x 1 pivots
    for (int k = 0; k < compliant.nb(); ++k) compliant.C.coeffRef(k, k) += 1;
    const std::vector<std::pair<ffclib::CSC, std::string>> matrices = {{ffclib::CSC(pb.M.triangularView<Eigen::Lower>()), "M"}, {kkt(compliant), "KKT"}, {kkt(pb), "KKT with rows without compliance"}};
    std::mt19937 gen(7);
    std::uniform_real_distribution<double> u(-1, 1);
    for (const auto& [ordering, name] : orderings())
        for (const auto& [A, what] : matrices) {
            const int n = static_cast<int>(A.rows());
            const Eigen::MatrixXd dense = Eigen::MatrixXd(ffclib::CSC(A.selfadjointView<Eigen::Lower>()));
            ffclib::LdltFactor factor(A, ordering);
            const ffclib::Vector x = ffclib::Vector::NullaryExpr(n, [&] { return u(gen); });
            const ffclib::Vector reference = dense.lu().solve(x);
            expect((factor.solve(x) - reference).lpNorm<Eigen::Infinity>() < 1e-10, name + ", " + what + ": solve");
            bool signs = true;  // D_kk > 0 on rows with a positive diagonal entry, < 0 on the others
            for (int i = 0; i < n; ++i) signs = signs && (dense(i, i) > 0) == (factor.inverseD()[factor.permutation()[i]] > 0);
            expect(signs, name + ", " + what + ": the signs of D are those of the blocks");

            // B: the contact columns of H, padded with zero rows to n (rows beyond B are zero).
            const Eigen::MatrixXd Hdense = Eigen::MatrixXd(pb.H);
            Eigen::MatrixXd Bpad = Eigen::MatrixXd::Zero(n, Hdense.cols());
            Bpad.topRows(Hdense.rows()) = Hdense;
            const Eigen::MatrixXd W = Bpad.transpose() * dense.lu().solve(Bpad);
            double worst = 0;
            for (int c = 0; c < pb.nc(); ++c) {
                ffclib::LdltFactor::Columns Y;
                const Eigen::Matrix3d Wc = factor.forward(pb.H, 3 * c, 3, &Y);
                worst = std::max(worst, (Wc - W.block<3, 3>(3 * c, 3 * c)).lpNorm<Eigen::Infinity>());
                // Y on its rows: Y^T D^-1 Y again
                Eigen::Matrix3d again = Eigen::Matrix3d::Zero();
                for (int p = 0; p < Y.rows.size(); ++p) again += factor.inverseD()[Y.rows[p]] * Y.values.row(p).transpose() * Y.values.row(p);
                worst = std::max(worst, (again - Wc).lpNorm<Eigen::Infinity>());
            }
            expect(worst < 1e-10, name + ", " + what + ": Y^T D^-1 Y = B^T A^-1 B");
            const Eigen::Matrix3d single = factor.forward(pb.H, 0, 1);  // one column: only the top left entry
            expect(std::abs(single(0, 0) - W(0, 0)) < 1e-10 && single.bottomRows<2>().isZero(0) && single.rightCols<2>().isZero(0), name + ", " + what + ": a single column");
        }
}

// Masses 1 .. n in a line, mass i held by the row without compliance v_i (G = e_i) and joined to mass i + 1 by a
// compliant spring row v_{i+1} - v_i (C = 0.5). The holding rows have one neighbour each: minimum degree (AMD, and the
// leaves of nested dissection) eliminates them first, which without moving them gives zero pivots.
void testHeldChain() {
    const int n = 8, rows = 2 * n - 1;
    std::vector<Eigen::Triplet<double>> t;
    for (int i = 0; i < n; ++i) {
        t.emplace_back(i, i, 1.0 + i);
        t.emplace_back(n + i, i, 1.0);  // holding row of mass i
    }
    for (int i = 0; i + 1 < n; ++i) {
        t.emplace_back(2 * n + i, i, -1.0);  // spring between mass i and i + 1
        t.emplace_back(2 * n + i, i + 1, 1.0);
        t.emplace_back(2 * n + i, 2 * n + i, -0.5);
    }
    ffclib::CSC K(n + rows, n + rows);
    K.setFromTriplets(t.begin(), t.end());
    const Eigen::MatrixXd dense = Eigen::MatrixXd(ffclib::CSC(K.selfadjointView<Eigen::Lower>()));
    const ffclib::Vector x = ffclib::Vector::LinSpaced(n + rows, -1, 1);
    for (const auto& [ordering, name] : orderings()) {
        const ffclib::LdltFactor factor(K, ordering);
        expect((factor.solve(x) - dense.lu().solve(x)).lpNorm<Eigen::Infinity>() < 1e-12, name + ": a chain held by rows without compliance");
    }
}

}  // namespace

int main() {
    testPermutations();
    testChainHeight();
    testFactor();
    testHeldChain();
    return test::finish("test_ordering");
}
