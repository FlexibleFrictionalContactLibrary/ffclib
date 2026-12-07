#include <ffclib/schur.hpp>

#include <algorithm>
#include <stdexcept>

namespace ffclib {

namespace {

// K = [M, G; G^T, -C], lower triangle.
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

// position[i] = k where order[k] = i: row i of A is row position[i] of P A P^T.
Eigen::VectorXi positions(const std::vector<int>& order) {
    Eigen::VectorXi position(static_cast<Eigen::Index>(order.size()));
    for (std::size_t k = 0; k < order.size(); ++k) position[order[k]] = static_cast<int>(k);
    return position;
}

// A itself if it is compressed, otherwise a compressed copy in `copy`.
const CSC& compressed(const CSC& A, CSC& copy) {
    if (A.isCompressed()) return A;
    copy = A;
    copy.makeCompressed();
    return copy;
}

// A with its values replaced by the numbers of its entries, 0, 1, ... in storage order (exact in double).
CSC entryNumbers(const CSC& A) {
    CSC numbers = A;
    for (Eigen::Index p = 0; p < numbers.nonZeros(); ++p) numbers.valuePtr()[p] = static_cast<double>(p);
    return numbers;
}

// The lower triangle of P A P^T, A given by its lower triangle, P by `position` (positions()).
CSC permuted(const CSC& lowerA, const Eigen::VectorXi& position) {
    const Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> P(position);
    CSC A(lowerA.rows(), lowerA.cols());
    A.selfadjointView<Eigen::Lower>() = lowerA.selfadjointView<Eigen::Lower>().twistedBy(P);
    A.makeCompressed();
    return A;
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

LdltFactor::LdltFactor(const CSC& lowerA, Ordering ordering) : m_permutation(positions(eliminationOrder(lowerA, ordering))) {
    CSC copy;
    const CSC& A = compressed(lowerA, copy);
    m_outer.assign(A.outerIndexPtr(), A.outerIndexPtr() + A.cols() + 1);
    m_inner.assign(A.innerIndexPtr(), A.innerIndexPtr() + A.nonZeros());
    // The pattern of P A P^T, and for each of its entries the entry of A it comes from.
    m_permuted = permuted(entryNumbers(A), m_permutation);
    m_source.resize(static_cast<std::size_t>(m_permuted.nonZeros()));
    for (std::size_t q = 0; q < m_source.size(); ++q) m_source[q] = static_cast<int>(m_permuted.valuePtr()[q]);
    permuteValues(A);
    m_ldlt.analyzePattern(m_permuted);
    factorize();
    m_parent = eliminationTree(matrixL());
    m_height = treeHeight(m_parent);
    const int n = size();
    m_y.setZero(n, 3);
    m_onPath.setConstant(n, false);
    m_path.reserve(static_cast<std::size_t>(n));
}

bool LdltFactor::samePattern(const CSC& lowerA) const {
    CSC copy;
    const CSC& A = compressed(lowerA, copy);
    return A.rows() == A.cols() && A.cols() + 1 == static_cast<Eigen::Index>(m_outer.size()) && std::equal(m_outer.begin(), m_outer.end(), A.outerIndexPtr()) &&
           A.nonZeros() == static_cast<Eigen::Index>(m_inner.size()) && std::equal(m_inner.begin(), m_inner.end(), A.innerIndexPtr());
}

void LdltFactor::refactorize(const CSC& lowerA) {
    CSC copy;
    const CSC& A = compressed(lowerA, copy);
    if (!samePattern(A)) throw std::invalid_argument("ffclib LDL^T: refactorize() needs the pattern of the analyzed matrix");
    permuteValues(A);
    factorize();
}

void LdltFactor::permuteValues(const CSC& A) {
    for (std::size_t q = 0; q < m_source.size(); ++q) m_permuted.valuePtr()[q] = A.valuePtr()[m_source[q]];
}

void LdltFactor::factorize() {
    m_ldlt.factorize(m_permuted);
    if (m_ldlt.info() != Eigen::Success) throw std::invalid_argument("ffclib LDL^T: a zero pivot (a row without compliance eliminated too early)");
    m_inverseD = m_ldlt.vectorD().cwiseInverse();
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

SchurComplement::SchurComplement(const Problem& pb, Ordering ordering) : m_pb(&pb), m_ordering(ordering) {
    m_factor.emplace(kktMatrix(pb), ordering);
}

bool SchurComplement::refactorize(const Problem& pb) {
    const CSC K = kktMatrix(pb);
    m_pb = &pb;
    if (m_factor->samePattern(K)) {
        m_factor->refactorize(K);
        return true;
    }
    m_factor.reset();  // before the new analysis: both would need their memory at once
    m_factor.emplace(K, m_ordering);
    return false;
}

Solution SchurComplement::balance(const Vector& r, int refinements) const {
    const int nv = m_pb->nv(), nb = m_pb->nb();
    Vector rhs(nv + nb);
    rhs.head(nv) = m_pb->f + m_pb->H * r;
    rhs.tail(nb) = -m_pb->b;
    Vector x = m_factor->solve(rhs);
    for (int i = 0; i < refinements; ++i) {
        Vector residual = rhs;  // rhs - K x
        residual.head(nv).noalias() -= m_pb->M * x.head(nv);
        residual.head(nv).noalias() -= m_pb->G * x.tail(nb);
        residual.tail(nb).noalias() -= m_pb->G.transpose() * x.head(nv);
        residual.tail(nb).noalias() += m_pb->C * x.tail(nb);
        x += m_factor->solve(residual);
    }
    return {x.head(nv), r, -x.tail(nb)};
}

}  // namespace ffclib
