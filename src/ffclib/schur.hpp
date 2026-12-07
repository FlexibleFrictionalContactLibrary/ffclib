#pragma once

#include <optional>
#include <vector>

#include <Eigen/SparseCholesky>

#include <ffclib/ordering.hpp>
#include <ffclib/problem.hpp>

// The effective Delassus blocks of the contacts, with the bilateral rows eliminated (Schur complement).
//
// For given percussions r, the balance M v = f + H r + G lambda and the bilateral rows G^T v + b + C lambda = 0 are
// one linear system in (v, -lambda) with the symmetric KKT matrix
//
//   K = [M, G; G^T, -C]       (nv + nb rows: first the velocities, then the bilateral rows).
//
// Eliminating it, the contact velocities u = H^T v + w depend on r through the effective Delassus matrix
//
//   W = H^T M^-1 H - H^T M^-1 G S^-1 G^T M^-1 H,     S = G^T M^-1 G + C  (the Schur complement of M in K),
//
// the mobility of the contacts with the bilateral rows acting: the free mobility minus what the rows take away
// (without bilateral rows W = H^T M^-1 H). By the block inverse of K the bracket is (K^-1)_vv, the top left nv x nv
// block of K^-1,
//
//   W = H^T (K^-1)_vv H = Hh^T K^-1 Hh,      Hh = [H; 0]  (H padded with nb zero rows),
//
// which is what is computed here, without forming M^-1 or S. Its diagonal block of contact c,
// W_cc = Hh_c^T K^-1 Hh_c (3 x 3, Hh_c the three columns of contact c), is what contactRho() (error.hpp) needs. W
// itself is dense and never formed.
//
// Computation. K is factorized once, P K P^T = L D L^T (P a fill-reducing permutation, ordering.hpp; L unit lower
// triangular, D diagonal; LdltFactor). Then K^-1 = P^T L^-T D^-1 L^-1 P, so
//
//   W_cc = Y_c^T D^-1 Y_c = sum_j D_jj^-1 y_cj y_cj^T,     Y_c = L^-1 P Hh_c in R^(n x 3),
//
// Hh_c = [H_c; 0] the three columns of contact c (H_c in R^(nv x 3)) padded with nb zero rows, Y_c their forward
// substitution, y_cj^T in R^(1 x 3) its row j (j = 1..n, the rows of P K P^T, not the contacts).
//
// Y_c is sparse: a forward substitution with a right-hand side that is nonzero in row j fills only the rows on the
// path from j to the root of the elimination tree of L (parent of column j = its first row below the diagonal).
// delassusBlock() therefore visits only the union of these paths for the rows of H_c, in ascending order, and
// costs the entries of L in those columns, not a full solve. The paths are as long as the elimination tree is high, so
// the ordering matters (ordering.hpp: nested dissection keeps the tree low). Rows of the paths can still be exactly zero by
// cancellation (in rod problems most of them); their columns of L are skipped and they are not stored. All indices
// inside are those of P K P^T.
//
// The same factors give the contact velocities for all percussions without forming W:
//
//   u = W r + q = Y^T D^-1 Y r + q,    Y = L^-1 P Hh (the Y_c side by side),   q = H^T v_0 + w,
//
// v_0 the velocity of r = 0 (K [v_0; -lambda_0] = [f; -b]),
//
// so with t = D^-1 Y r (one vector of length nv + nb) a single contact reads u_c = q_c + Y_c^T t and a change dr_c
// of its percussion updates t += D^-1 Y_c dr_c, both on the rows of Y_c only (schur_gauss_seidel.hpp).
//
// Factorization. K is nonsingular if the rows without compliance (C_kk = 0) are not redundant (G^T M^-1 G + C
// positive definite). With C positive definite (every row compliant, all current problems) K is also
// quasi-definite, so L D L^T with 1 x 1 pivots exists for every symmetric ordering. A row without compliance has a
// zero diagonal entry: if the fill-reducing ordering eliminates it before the velocities it couples to, its pivot
// is zero although K is nonsingular, and the constructor throws (status.md: 2 x 2 pivots would avoid it).
namespace ffclib {

// P A P^T = L D L^T of a symmetric matrix A with a nonsingular D (positive definite or quasi-definite A) in the given
// ordering, and forward substitutions of sparse right-hand sides along the elimination tree of L.
//
// The analysis (the ordering P, the elimination tree and the pattern of L) depends only on the pattern of A. A matrix
// with the same pattern and other values is factorized by refactorize() with this analysis: only the numeric
// factorization is redone.
class LdltFactor {
   public:
    // A by its lower triangle. Throws std::invalid_argument if a pivot is zero.
    LdltFactor(const CSC& lowerA, Ordering ordering);

    // A has the pattern (the stored entries) of the matrix of the constructor.
    bool samePattern(const CSC& lowerA) const;

    // Factorizes A with this factor's analysis. Throws std::invalid_argument if A has another pattern (samePattern())
    // or a pivot is zero.
    void refactorize(const CSC& lowerA);

    // Y = L^-1 P B on its nonzero rows: `rows` (indices of P A P^T, ascending) and `values` (row k: row rows[k] of Y).
    struct Columns {
        Eigen::VectorXi rows;
        Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor> values;
    };

    // Y of the k <= 3 columns first .. first + k - 1 of B (B has at most as many rows as A; rows beyond B are zero)
    // and Y^T D^-1 Y (k x k in the top left, zero elsewhere). Columns of `values` beyond k are zero. Uses a workspace
    // of the object: not thread safe.
    Eigen::Matrix3d forward(const CSC& B, int first, int k, Columns* Y = nullptr);

    Vector forwardSolve(const Vector& x) const;   // D^-1 L^-1 P x
    Vector backwardSolve(const Vector& t) const;  // P^T L^-T t
    Vector solve(const Vector& x) const { return backwardSolve(forwardSolve(x)); }

    int size() const { return static_cast<int>(m_inverseD.size()); }
    const Vector& inverseD() const { return m_inverseD; }  // D^-1, rows of P A P^T
    long nonZeros() const { return static_cast<long>(m_ldlt.matrixL().nestedExpression().nonZeros()); }
    int height() const { return m_height; }                                     // rows on the longest path of the elimination tree
    const Eigen::VectorXi& permutation() const { return m_permutation; }        // row i of A is row permutation()[i] of P A P^T
    const CSC& matrixL() const { return m_ldlt.matrixL().nestedExpression(); }  // L as Eigen stores it (entries above the diagonal: none)

   private:
    // The values of A into m_permuted (A compressed, with the pattern of the constructor).
    void permuteValues(const CSC& A);

    // The numeric factorization of m_permuted, and D^-1.
    void factorize();

    // P B (columns first .. first + k - 1) into the workspace m_y, and in m_path the rows of Y, ascending: the union of
    // the paths from the rows of P B to the root, marked in m_onPath.
    void markPath(const CSC& B, int first, int k);

    Eigen::VectorXi m_permutation;                                                 // row i of A is row m_permutation[i] of P A P^T
    std::vector<int> m_outer, m_inner;                                             // the pattern of A (compressed columns)
    CSC m_permuted;                                                                // the lower triangle of P A P^T
    std::vector<int> m_source;                                                     // value q of m_permuted is value m_source[q] of A
    Eigen::SimplicialLDLT<CSC, Eigen::Lower, Eigen::NaturalOrdering<int>> m_ldlt;  // of P A P^T
    Vector m_inverseD;
    Eigen::VectorXi m_parent;  // elimination tree of L: parent of each column, -1 at a root
    int m_height{0};
    // Y, zero between calls; row major: the forward substitution reads and updates whole rows.
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor> m_y;
    Eigen::Array<bool, Eigen::Dynamic, 1> m_onPath;  // rows of the current Y, false between calls
    std::vector<int> m_path;                         // the same rows, in the order found
};

// The factorization of K of one problem at a time: refactorize() takes the next problem, and while K keeps its pattern
// (e.g. the time steps of one simulation between changes of the bodies or the bilateral rows) the analysis of K is
// reused (LdltFactor). The problem must outlive its use: the object refers to it.
class SchurComplement {
   public:
    // Factorizes K. Throws std::invalid_argument if a pivot is zero (possible only with rows without compliance).
    explicit SchurComplement(const Problem& pb, Ordering ordering = Ordering::NestedDissection);

    // Factorizes K of pb, which becomes this object's problem: with the analysis of the last factorization if K has
    // its pattern (returns true), otherwise with a new one (returns false). Throws as the constructor.
    bool refactorize(const Problem& pb);

    using Columns = LdltFactor::Columns;

    // W_cc of contact c (zero if H_c = 0); with `Y`, also Y_c on its nonzero rows (indices of P K P^T). Uses a
    // workspace of the object: not thread safe.
    Eigen::Matrix3d delassusBlock(int c, Columns* Y = nullptr) { return m_factor->forward(m_pb->H, 3 * c, 3, Y); }

    const LdltFactor& factor() const { return *m_factor; }
    const Vector& inverseD() const { return m_factor->inverseD(); }  // D^-1, rows of P K P^T
    long factorNonZeros() const { return m_factor->nonZeros(); }

    // (v, lambda) of the percussions r from K [v; -lambda] = [f + H r; -b], followed by `refinements` steps of
    // iterative refinement against K (round-off).
    Solution balance(const Vector& r, int refinements) const;

   private:
    const Problem* m_pb;
    Ordering m_ordering;
    std::optional<LdltFactor> m_factor;  // Eigen's factorizations cannot be copied or moved: replaced in place
};

}  // namespace ffclib
