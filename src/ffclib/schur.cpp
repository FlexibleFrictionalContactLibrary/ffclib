#include <ffclib/schur.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

#include <ffclib/error.hpp>

namespace ffclib {

CSC kktMatrix(const Problem& pb) {
    const int nv = pb.nv(), nb = pb.nb();
    std::vector<Eigen::Triplet<double>> t;
    t.reserve(static_cast<std::size_t>(pb.M.nonZeros() + pb.G.nonZeros() + pb.C.nonZeros()));
    for (int j = 0; j < nv; ++j)
        for (CSC::InnerIterator it(pb.M, j); it; ++it)
            if (it.row() >= j) t.emplace_back(static_cast<int>(it.row()), j, it.value());
    for (int k = 0; k < nb; ++k) {
        for (CSC::InnerIterator it(pb.G, k); it; ++it) t.emplace_back(nv + k, static_cast<int>(it.row()), it.value());
        for (CSC::InnerIterator it(pb.C, k); it; ++it)
            if (it.row() >= k) t.emplace_back(nv + static_cast<int>(it.row()), nv + k, -it.value());
    }
    CSC K(nv + nb, nv + nb);
    K.setFromTriplets(t.begin(), t.end());
    return K;
}

namespace {

double secondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// position[i] = k where order[k] = i: row i of A is row position[i] of P A P^T.
Eigen::VectorXi positions(const std::vector<int>& order) {
    Eigen::VectorXi position(static_cast<Eigen::Index>(order.size()));
    for (std::size_t k = 0; k < order.size(); ++k) position[order[k]] = static_cast<int>(k);
    return position;
}

// The lower triangle of P A P^T, A given by its lower triangle, P by `position` (positions()).
CSC permuted(const CSC& lowerA, const Eigen::VectorXi& position) {
    const Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> P(position);
    CSC A(lowerA.rows(), lowerA.cols());
    A.selfadjointView<Eigen::Lower>() = lowerA.selfadjointView<Eigen::Lower>().twistedBy(P);
    return A;
}

// The fill-reducing order `order` with every row of zero diagonal (in K: a bilateral row without compliance) moved
// directly behind the last of its neighbours with a nonzero diagonal (in K: its velocities). All of these are then
// eliminated before it, which makes its pivot nonzero (report, section on rows without compliance). Rows behind the
// same neighbour follow in their order in A, which keeps the rows of one joint together (on chain_fountain 20 % fewer
// rows of Y than in their fill-reducing order). A row without such neighbours (in K: a row without compliance that acts
// on no velocity, K singular) stays, and the factorization reports its zero pivot.
std::vector<int> movedOrder(const CSC& lowerA, const std::vector<int>& order) {
    const int n = static_cast<int>(order.size());
    const Vector diagonal = lowerA.diagonal();
    // order[k] is the row eliminated k-th, position[i] the step at which row i is eliminated: order[position[i]] = i.
    const Eigen::VectorXi position = positions(order);
    // Both triangles: column j holds all neighbours of row j. The lower triangle alone holds only those of larger index,
    // and in K the velocities come before the bilateral rows.
    const CSC A = lowerA.selfadjointView<Eigen::Lower>();
    std::vector<std::vector<int>> behind(static_cast<std::size_t>(n));  // behind[i]: the rows that follow row i directly
    std::vector<char> moved(static_cast<std::size_t>(n), 0);            // rows in some behind[i], skipped at their own place
    for (int j = 0; j < n; ++j) {
        if (diagonal[j] != 0) continue;  // a pivot of its own: stays
        // The neighbour i with a nonzero diagonal that `order` eliminates last. The test skips row j itself (an explicitly
        // stored C_kk = 0) and other rows of zero diagonal (none in K, whose C is diagonal): no pivots to wait for.
        int last = -1;
        for (CSC::InnerIterator it(A, j); it; ++it) {
            const int i = static_cast<int>(it.row());
            if (diagonal[i] != 0 && (last < 0 || position[i] > position[last])) last = i;
        }
        if (last < 0) continue;
        behind[last].push_back(j);
        moved[j] = 1;
    }
    // Each row of `order` that stays, directly followed by the rows moved behind it. Only rows of nonzero diagonal have
    // followers and those are never moved, so every row appears exactly once.
    std::vector<int> result;
    result.reserve(order.size());
    for (const int i : order) {
        if (moved[i]) continue;
        result.push_back(i);
        for (const int k : behind[i]) result.push_back(k);
    }
    return result;
}

// The elimination tree of L: the parent of column j is its first row below the diagonal, -1 at a root.
Eigen::VectorXi eliminationTree(const CSC& L) {
    Eigen::VectorXi parent = Eigen::VectorXi::Constant(L.cols(), -1);
    for (int j = 0; j < L.cols(); ++j)
        for (CSC::InnerIterator it(L, j); it; ++it)
            if (it.row() > j) {
                parent[j] = static_cast<int>(it.row());
                break;
            }
    return parent;
}

// The rows on the longest path from a column to its root, both included (a parent's index is larger than its child's).
int treeHeight(const Eigen::VectorXi& parent) {
    Eigen::VectorXi depth = Eigen::VectorXi::Ones(parent.size());  // rows from j to its root
    for (Eigen::Index j = parent.size() - 1; j >= 0; --j)
        if (parent[j] >= 0) depth[j] = depth[parent[j]] + 1;
    return parent.size() > 0 ? depth.maxCoeff() : 0;
}

}  // namespace

std::vector<int> factorOrder(const CSC& lowerA, Ordering ordering) {
    return movedOrder(lowerA, eliminationOrder(lowerA, ordering));
}

void checkNotBlocked(int c, double lambdaMax, double freeRho) {
    if (freeRho == 0) return;                  // H_c = 0: the contact acts on no velocity
    const double ratio = lambdaMax * freeRho;  // lambda_max(W_cc) / lambda_max(H_c^T diag(M)^-1 H_c)
    if (ratio >= std::sqrt(std::numeric_limits<double>::epsilon())) return;
    char text[512];
    std::snprintf(text, sizeof text,
                  "ffclib: contact %d is blocked by the bilateral rows: lambda_max(W_cc) / lambda_max(H_c^T diag(M)^-1 H_c) = %.1e < sqrt(eps). The rows "
                  "without compliance fix its relative velocity, so its percussion is not determined: the problem is possibly ill-posed (e.g. a contact "
                  "between two bodies that are joined rigidly and should not collide).",
                  c, ratio);
    throw std::invalid_argument(text);
}

LdltFactor::LdltFactor(const CSC& lowerA, Ordering ordering) {
    auto start = std::chrono::steady_clock::now();
    m_permutation = positions(factorOrder(lowerA, ordering));
    const CSC A = permuted(lowerA, m_permutation);
    m_ldlt.analyzePattern(A);
    m_analysisSeconds = secondsSince(start);
    start = std::chrono::steady_clock::now();
    m_ldlt.factorize(A);
    if (m_ldlt.info() != Eigen::Success) throw std::invalid_argument("ffclib LDL^T: a zero pivot (K singular: linearly dependent rows without compliance, i.e. redundant constraints)");
    m_inverseD = m_ldlt.vectorD().cwiseInverse();
    m_parent = eliminationTree(matrixL());
    m_height = treeHeight(m_parent);
    m_factorizationSeconds = secondsSince(start);
    const int n = size();
    m_y.setZero(n, 3);
    m_onPath.setConstant(n, false);
    m_path.reserve(static_cast<std::size_t>(n));
}

void LdltFactor::markPath(const CSC& B, int first, int k) {
    m_path.clear();
    for (int col = 0; col < k; ++col)
        for (CSC::InnerIterator it(B, first + col); it; ++it) {
            const int row = m_permutation[it.row()];
            m_y(row, col) += it.value();
            for (int j = row; j != -1 && !m_onPath[j]; j = m_parent[j]) {
                m_onPath[j] = true;
                m_path.push_back(j);
            }
        }
    std::sort(m_path.begin(), m_path.end());
}

Eigen::Matrix3d LdltFactor::forward(const CSC& B, int first, int k, Columns* Y) {
    const CSC& L = matrixL();
    markPath(B, first, k);

    // Forward substitution in ascending rows: row j of Y is final when it is reached (column j of L only updates rows
    // below j, which are its ancestors and hence on the path). Its contribution to Y^T D^-1 Y is added, and the
    // workspace is cleared behind it.
    if (Y) {
        Y->rows.resize(static_cast<Eigen::Index>(m_path.size()));
        Y->values.resize(static_cast<Eigen::Index>(m_path.size()), 3);
    }
    Eigen::Matrix3d W = Eigen::Matrix3d::Zero();
    int count = 0;  // nonzero rows of Y
    for (const int j : m_path) {
        const Eigen::RowVector3d y = m_y.row(j);
        if (!y.isZero(0)) {
            for (CSC::InnerIterator it(L, j); it; ++it)
                if (it.row() > j) m_y.row(it.row()) -= it.value() * y;
            W.noalias() += (m_inverseD[j] * y.transpose()) * y;
            if (Y) {
                Y->rows[count] = j;
                Y->values.row(count) = y;
            }
            ++count;
        }
        m_y.row(j).setZero();
        m_onPath[j] = false;
    }
    if (Y) {
        Y->rows.conservativeResize(count);
        Y->values.conservativeResize(count, 3);
    }
    return W;
}

Vector LdltFactor::forwardSolve(const Vector& x) const {
    Vector y(x.size());
    for (Eigen::Index i = 0; i < x.size(); ++i) y[m_permutation[i]] = x[i];
    m_ldlt.matrixL().solveInPlace(y);
    return y.cwiseProduct(m_inverseD);
}

Vector LdltFactor::backwardSolve(const Vector& t) const {
    Vector y = t;
    m_ldlt.matrixU().solveInPlace(y);
    Vector x(t.size());
    for (Eigen::Index i = 0; i < t.size(); ++i) x[i] = y[m_permutation[i]];
    return x;
}

SchurComplement::SchurComplement(const Problem& pb, Ordering ordering) : m_pb(pb), m_factor(kktMatrix(pb), ordering) {
    if (pb.nb() > 0) m_freeRho = freeContactRho(pb);
}

Eigen::Matrix3d SchurComplement::delassusBlock(int c, Columns* Y) {
    const Eigen::Matrix3d W = m_factor.forward(m_pb.H, 3 * c, 3, Y);
    // Without bilateral rows nothing blocks the contact.
    if (m_pb.nb() > 0) checkNotBlocked(c, largestEigenvalue(W), m_freeRho[c]);
    return W;
}

Solution SchurComplement::balance(const Vector& r, int refinements) const {
    const int nv = m_pb.nv(), nb = m_pb.nb();
    Vector rhs(nv + nb);
    rhs.head(nv) = m_pb.f + m_pb.H * r;
    rhs.tail(nb) = -m_pb.b;
    Vector x = m_factor.solve(rhs);
    for (int i = 0; i < refinements; ++i) {
        Vector residual = rhs;  // rhs - K x
        residual.head(nv).noalias() -= m_pb.M * x.head(nv);
        residual.head(nv).noalias() -= m_pb.G * x.tail(nb);
        residual.tail(nb).noalias() -= m_pb.G.transpose() * x.head(nv);
        residual.tail(nb).noalias() += m_pb.C * x.tail(nb);
        x += m_factor.solve(residual);
    }
    return {x.head(nv), r, -x.tail(nb)};
}

}  // namespace ffclib
