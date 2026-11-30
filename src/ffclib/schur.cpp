#include <ffclib/schur.hpp>

#include <algorithm>
#include <stdexcept>

#include <Eigen/Eigenvalues>

namespace ffclib {

namespace {

// K = [M, G; G^T, -C - Delta] (lower triangle).
SparseMatrix kktMatrix(const Problem& pb, double eps) {
    const int nv = pb.nv(), nb = pb.nb();
    const Vector massDiagonal = pb.M.diagonal();
    std::vector<Eigen::Triplet<double>> t;
    t.reserve(static_cast<std::size_t>(pb.M.nonZeros() + pb.G.nonZeros() + pb.C.nonZeros() + nb));
    for (int j = 0; j < nv; ++j)
        for (SparseMatrix::InnerIterator it(pb.M, j); it; ++it)
            if (it.row() >= j) t.emplace_back(static_cast<int>(it.row()), j, it.value());
    for (int k = 0; k < nb; ++k) {
        double rowMobility = 0;  // d_k = sum_i G_ik^2 / M_ii
        for (SparseMatrix::InnerIterator it(pb.G, k); it; ++it) {
            t.emplace_back(nv + k, static_cast<int>(it.row()), it.value());
            rowMobility += it.value() * it.value() / massDiagonal[it.row()];
        }
        bool compliant = false;
        for (SparseMatrix::InnerIterator it(pb.C, k); it; ++it) {
            if (it.row() >= k) t.emplace_back(nv + static_cast<int>(it.row()), nv + k, -it.value());
            if (it.row() == k && it.value() != 0) compliant = true;
        }
        if (!compliant && eps > 0) t.emplace_back(nv + k, nv + k, -eps / (rowMobility > 0 ? rowMobility : 1.0));
    }
    SparseMatrix K(nv + nb, nv + nb);
    K.setFromTriplets(t.begin(), t.end());
    return K;
}

}  // namespace

SchurComplement::SchurComplement(const Problem& pb, double regularization) : m_pb(pb) {
    if (!(regularization >= 0)) throw std::invalid_argument("ffclib Schur complement: regularization must be >= 0");
    m_ldlt.compute(kktMatrix(pb, regularization));
    if (m_ldlt.info() != Eigen::Success) throw std::invalid_argument("ffclib Schur complement: K cannot be factorized (perfect rows need regularization > 0)");
    m_inverseD = m_ldlt.vectorD().cwiseInverse();
    const int n = size();
    // Parent in the elimination tree: the first row below the diagonal in each column of L (ascending rows).
    const SparseMatrix& L = m_ldlt.matrixL().nestedExpression();
    m_parent.assign(static_cast<std::size_t>(n), -1);
    for (int j = 0; j < n; ++j)
        for (SparseMatrix::InnerIterator it(L, j); it; ++it)
            if (it.row() > j) {
                m_parent[j] = static_cast<int>(it.row());
                break;
            }
    m_work.assign(3 * static_cast<std::size_t>(n), 0);
    m_mark.assign(static_cast<std::size_t>(n), -1);
}

void SchurComplement::contactBlock(int c, std::vector<int>& rows, std::vector<double>& values) {
    const SparseMatrix& L = m_ldlt.matrixL().nestedExpression();  // strictly lower part
    const auto& perm = m_ldlt.permutationP().indices();           // original index i is row perm[i] of P K P^T
    rows.clear();
    values.clear();
    std::vector<int> pattern;
    const int stamp = m_stamp++;
    for (int j = 0; j < 3; ++j)
        for (SparseMatrix::InnerIterator it(m_pb.H, 3 * c + j); it; ++it) {
            const int start = perm[it.row()];
            m_work[3 * static_cast<std::size_t>(start) + j] += it.value();
            // The pattern of L^-1 e_start is the path from start to the root of the elimination tree.
            for (int node = start; node != -1 && m_mark[node] != stamp; node = m_parent[node]) {
                m_mark[node] = stamp;
                pattern.push_back(node);
            }
        }
    std::sort(pattern.begin(), pattern.end());  // a topological order of the lower triangular solve
    for (const int j : pattern) {
        const std::size_t sj = 3 * static_cast<std::size_t>(j);
        const double x0 = m_work[sj], x1 = m_work[sj + 1], x2 = m_work[sj + 2];
        if (x0 == 0 && x1 == 0 && x2 == 0) continue;
        for (SparseMatrix::InnerIterator it(L, j); it; ++it) {
            if (it.row() <= j) continue;
            const std::size_t i = 3 * static_cast<std::size_t>(it.row());
            m_work[i] -= it.value() * x0;
            m_work[i + 1] -= it.value() * x1;
            m_work[i + 2] -= it.value() * x2;
        }
    }
    for (const int j : pattern) {
        const std::size_t sj = 3 * static_cast<std::size_t>(j);
        if (m_work[sj] != 0 || m_work[sj + 1] != 0 || m_work[sj + 2] != 0) {
            rows.push_back(j);
            values.insert(values.end(), {m_work[sj], m_work[sj + 1], m_work[sj + 2]});
        }
        m_work[sj] = m_work[sj + 1] = m_work[sj + 2] = 0;
    }
}

Solution SchurComplement::balance(const Vector& r, int refinements) const {
    const int nv = m_pb.nv(), nb = m_pb.nb();
    Vector rhs(nv + nb);
    rhs.head(nv) = m_pb.f + m_pb.H * r;
    rhs.tail(nb) = -m_pb.b;
    Vector x = m_ldlt.solve(rhs);
    for (int i = 0; i < refinements; ++i) {
        Vector res = rhs;  // rhs - K x with Delta = 0
        res.head(nv).noalias() -= m_pb.M * x.head(nv);
        res.head(nv).noalias() -= m_pb.G * x.tail(nb);
        res.tail(nb).noalias() -= m_pb.G.transpose() * x.head(nv);
        res.tail(nb).noalias() += m_pb.C * x.tail(nb);
        x += m_ldlt.solve(res);
    }
    return {x.head(nv), r, -x.tail(nb)};
}

Eigen::Matrix3d delassusBlock(const std::vector<int>& rows, const std::vector<double>& values, const Vector& inverseD) {
    Eigen::Matrix3d W = Eigen::Matrix3d::Zero();
    for (std::size_t p = 0; p < rows.size(); ++p) {
        const Eigen::Map<const Eigen::Vector3d> y(&values[3 * p]);
        W.noalias() += (inverseD[rows[p]] * y) * y.transpose();
    }
    return W;
}

double contactStep(const Eigen::Matrix3d& Wcc) {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig;
    eig.computeDirect(Wcc, Eigen::EigenvaluesOnly);
    return eig.eigenvalues()[2] > 0 ? 1 / eig.eigenvalues()[2] : 0;
}

}  // namespace ffclib
