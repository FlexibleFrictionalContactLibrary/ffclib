#pragma once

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
// Computation. K is factorized once, P K P^T = L D L^T (P a fill-reducing permutation, ordering.hpp, with the rows
// without compliance moved, see Factorization below; L unit lower triangular, D diagonal; LdltFactor). Then K^-1 = P^T L^-T D^-1 L^-1 P, so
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
// Factorization. K is nonsingular iff G^T M^-1 G + C is positive definite; with C diagonal: iff the columns of G of
// the rows without compliance (C_kk = 0) are linearly independent. With every row compliant K is quasi-definite and
// L D L^T with 1 x 1 pivots exists in every symmetric ordering. A row without compliance has a zero diagonal entry, so
// its pivot D_kk is only the sum of the updates of the rows eliminated before it: if the fill-reducing ordering puts
// it before all of its velocities, D_kk = 0 exactly although K is nonsingular. LdltFactor therefore moves every row
// with a zero diagonal entry directly behind the last of its velocities. In that order every leading block of
// P K P^T is nonsingular, so the factorization exists for every nonsingular K with C diagonal. Redundant rows without
// compliance (K singular) stop it only if a pivot is exactly zero; otherwise their pivots are rounding noise and W is
// meaningless.
//
// Blocked contacts. If the columns of H_c lie in the span of the columns of G of the rows without compliance, these
// rows fix the contact's relative velocity (its two sides are joined rigidly): W_cc = 0, every r_c in the cone is
// balanced by the rows, and r_c is not determined. Numerically W_cc is then rounding noise, and so is
// rho_c = 1 / lambda_max(W_cc). W_cc has the units of the problem (velocity per percussion), so "zero" needs a
// reference of the same units: the mobility of the contact without bilateral rows, H_c^T M^-1 H_c. The rows only take
// mobility away, lambda_max(W_cc) <= lambda_max(H_c^T M^-1 H_c) (error.hpp: W_cc is H_c^T M^-1 H_c minus a positive
// semidefinite term). The reference replaces M by its diagonal, which keeps it sparse and cheap (M^-1 H_c would be
// dense for a non-diagonal M). For a diagonal M the two agree; otherwise x^T M x <= k x^T diag(M) x for all x
// (Gershgorin, k the largest number of nonzeros in a row of M) bounds the reference by k times the exact one, so the
// test below fires only if the ratio with M itself is below k sqrt(eps). With
// rho_c^free = 1 / lambda_max(H_c^T diag(M)^-1 H_c) (freeContactRho(), error.hpp, computed once in the constructor),
// delassusBlock() throws if
//
//   lambda_max(W_cc) rho_c^free < sqrt(eps)       (eps the machine epsilon).

namespace ffclib {

// K = [M, G; G^T, -C] of a problem, lower triangle (what SchurComplement factorizes).
CSC kktMatrix(const Problem& pb);

// The elimination order of LdltFactor for A given by its lower triangle (order[k]: the row eliminated k-th): the
// fill-reducing ordering with every row of zero diagonal moved directly behind the last of its neighbours with a
// nonzero diagonal (above). The GPU solver hands it to cuDSS.
std::vector<int> factorOrder(const CSC& lowerA, Ordering ordering);

// The blocked-contact test (above) of contact c with lambda_max(W_cc) and rho_c^free (freeContactRho()): throws
// std::invalid_argument if lambda_max(W_cc) rho_c^free < sqrt(eps). rho_c^free = 0 (H_c = 0) passes.
void checkNotBlocked(int c, double lambdaMax, double freeRho);

// P A P^T = L D L^T of a symmetric matrix A of the form of K (M positive definite, C positive semidefinite and
// diagonal; A = M alone is a special case). The fill-reducing ordering is used as given, except that every row with a
// zero diagonal entry is moved directly behind the last of its neighbours with a nonzero diagonal entry, as described
// above for K. Forward substitutions of sparse right-hand sides follow the elimination tree of L.
class LdltFactor {
   public:
    // A by its lower triangle. Throws std::invalid_argument if a pivot is zero (for K: redundant rows without
    // compliance).
    LdltFactor(const CSC& lowerA, Ordering ordering);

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

    // Wall times of the constructor: the analysis (elimination order, P A P^T, symbolic analysis: the pattern of L) and
    // the numeric factorization (L, D and the elimination tree).
    double analysisSeconds() const { return m_analysisSeconds; }
    double factorizationSeconds() const { return m_factorizationSeconds; }

   private:
    // P B (columns first .. first + k - 1) into the workspace m_y, and in m_path the rows of Y, ascending: the union of
    // the paths from the rows of P B to the root, marked in m_onPath.
    void markPath(const CSC& B, int first, int k);

    Eigen::VectorXi m_permutation;                                                 // row i of A is row m_permutation[i] of P A P^T
    Eigen::SimplicialLDLT<CSC, Eigen::Lower, Eigen::NaturalOrdering<int>> m_ldlt;  // of P A P^T
    Vector m_inverseD;
    Eigen::VectorXi m_parent;  // elimination tree of L: parent of each column, -1 at a root
    int m_height{0};
    // Y, zero between calls; row major: the forward substitution reads and updates whole rows.
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor> m_y;
    Eigen::Array<bool, Eigen::Dynamic, 1> m_onPath;  // rows of the current Y, false between calls
    std::vector<int> m_path;                         // the same rows, in the order found
    double m_analysisSeconds{0}, m_factorizationSeconds{0};
};

class SchurComplement {
   public:
    // Factorizes K. Throws std::invalid_argument if a pivot is zero (LdltFactor: redundant rows without compliance).
    explicit SchurComplement(const Problem& pb, Ordering ordering = Ordering::NestedDissection);

    using Columns = LdltFactor::Columns;

    // W_cc of contact c (zero if H_c = 0); with `Y`, also Y_c on its nonzero rows (indices of P K P^T). Throws
    // std::invalid_argument for a blocked contact (see above). Uses a workspace of the object: not thread safe.
    Eigen::Matrix3d delassusBlock(int c, Columns* Y = nullptr);

    const LdltFactor& factor() const { return m_factor; }
    const Vector& inverseD() const { return m_factor.inverseD(); }  // D^-1, rows of P K P^T
    long factorNonZeros() const { return m_factor.nonZeros(); }

    // (v, lambda) of the percussions r from K [v; -lambda] = [f + H r; -b], followed by `refinements` steps of
    // iterative refinement against K (round-off).
    Solution balance(const Vector& r, int refinements) const;

   private:
    const Problem& m_pb;
    LdltFactor m_factor;
    Vector m_freeRho;  // freeContactRho(), the reference of the blocked-contact test; empty without bilateral rows
};

}  // namespace ffclib
