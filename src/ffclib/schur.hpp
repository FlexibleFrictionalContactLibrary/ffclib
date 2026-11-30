#pragma once

#include <vector>

#include <Eigen/OrderingMethods>
#include <Eigen/SparseCholesky>

#include <ffclib/problem.hpp>

// The bilateral rows eliminated from the contact problem (Schur complement). For given percussions r the momentum
// balance and the bilateral rows are linear in (v, -lambda):
//
//   K [v; -lambda] = [f + H r; -b],   K = [M, G; G^T, -C - Delta]
//
// Delta is diagonal and nonzero only on the rows without compliance (C_kk = 0): Delta_kk = eps / d_k with the
// row's own diagonal mass-weighted norm d_k = sum_i G_ik^2 / M_ii (1 if the row acts on no velocity), i.e. a
// compliance eps times smaller than the row's own mobility, independent of units and scale. With it K is
// quasi-definite, so P K P^T = L D L^T exists for every symmetric ordering, also for redundant perfect rows (where
// lambda is not unique). Compliant rows are never changed.
//
// Eliminating (v, lambda) leaves u = W r + q with the effective Delassus matrix of the contacts
//
//   W = Hh^T K^-1 Hh = H^T (M + G (C + Delta)^-1 G^T)^-1 H = Y^T D^-1 Y,   Y = L^-1 P Hh,  Hh = [H; 0],
//
// which includes the stiffness of the compliant rows; without bilateral rows W = H^T M^-1 H. The column block
// Y_c of contact c is nonzero only on the ancestors of its velocities in the elimination tree of L and is computed
// on those rows alone.
namespace ffclib {

class SchurComplement {
   public:
    static constexpr double kDefaultRegularization = 1e-10;  // eps

    // Factorizes K once. Throws std::invalid_argument for regularization < 0 or if K has a zero pivot (possible
    // only with regularization 0 and perfect rows).
    explicit SchurComplement(const Problem& pb, double regularization = kDefaultRegularization);

    int size() const { return static_cast<int>(m_inverseD.size()); }  // nv + nb
    const Vector& inverseD() const { return m_inverseD; }             // D^-1, permuted order
    long factorNonZeros() const { return static_cast<long>(m_ldlt.matrixL().nestedExpression().nonZeros()); }

    // Y_c on its rows: `rows` (ascending permuted indices of K) and `values` (3 per row, row major). Not thread
    // safe (uses a workspace of the object).
    void contactBlock(int c, std::vector<int>& rows, std::vector<double>& values);

    // (v, lambda) of the percussions r, refined `refinements` times against K with Delta = 0.
    Solution balance(const Vector& r, int refinements) const;

   private:
    using Ldlt = Eigen::SimplicialLDLT<SparseMatrix, Eigen::Lower, Eigen::AMDOrdering<int>>;

    const Problem& m_pb;
    Ldlt m_ldlt;
    Vector m_inverseD;
    std::vector<int> m_parent;   // elimination tree
    std::vector<double> m_work;  // 3 dense columns
    std::vector<int> m_mark;
    int m_stamp{0};
};

// W_cc = Y_c^T D^-1 Y_c of a block from contactBlock().
Eigen::Matrix3d delassusBlock(const std::vector<int>& rows, const std::vector<double>& values, const Vector& inverseD);

// 1 / lambda_max(W_cc), or 0 if W_cc = 0.
double contactStep(const Eigen::Matrix3d& Wcc);

}  // namespace ffclib
