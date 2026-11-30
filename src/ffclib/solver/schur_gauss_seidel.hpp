#pragma once

#include <ffclib/solver/solver.hpp>

// Projected Gauss-Seidel on the contacts with the bilateral rows eliminated exactly (Schur complement).
//
// The bilateral rows are eliminated once with the factorization of schur.hpp (K = [M, G; G^T, -C - Delta],
// Delta only on the rows without compliance, relative to their own mobility). That leaves the contact problem in
// the relative velocities u = W r + q with the effective Delassus matrix W = Y^T D^-1 Y (schur.hpp) and the
// velocity q of r = 0. Each 3 x 3 column block Y_c is stored compactly on its rows (ancestors of the contact's
// velocities in the elimination tree). The sweep keeps t = D^-1 Y r (length nv + nb) and visits each contact c
// once:
//
//   u_c   = q_c + Y_c^T t                                     gather
//   r_c  <- proj_K(r_c - omega rho_c u_hat_c),  rho_c = 1 / lambda_max(W_cc),  W_cc = Y_c^T D^-1 Y_c
//   t    += D^-1 Y_c (r_c^new - r_c^old)                      scatter
//
// with u_hat_c as in gauss_seidel.hpp (De Saxce's shift for Coulomb's law). With LocalSolver::Exact the
// projection step is replaced by the exact solution of the contact's local problem u_c = W_cc r_c + (u_c - W_cc r_c)
// with all other contacts frozen (solver/local.hpp, closed form up to a quartic; the projection step if it fails):
// a nonsmooth block Gauss-Seidel (NSGS). K is factorized once per solve; a contact visit costs a gather and a scatter
// over the contact's rows and no linear solve, and the compliant forces are exact for the current r at every update,
// however stiff C is. After the sweeps (v, lambda) are solved from r with K and refined against Delta = 0.
//
// Stopping test as gauss_seidel.hpp, with rho_c from W_cc: a sweep converges if every contact met
// |d_N| <= atol + rtol |u_N| and ||d_T|| <= atol + rtol ||u_T||, d = (r_c - proj_K(r_c - omega rho_c u_hat_c)) /
// (omega rho_c), at the state before its update (for both local solvers). t is maintained by the scatters; a sweep
// that passes is confirmed by one more from t recomputed from r, so that round-off cannot fake convergence.
// For the convexified law it is block coordinate descent on the convex dual for 0 < omega < 2; for Coulomb's law
// convergence is not guaranteed. Contacts with W_cc = 0 keep their starting value.
//
// Mapping to a GPU: K is factorized once per problem (cuDSS), Y is a CSR matrix with three values per row
// (stacked contact blocks), the gather and scatter are rows of Y^T t and Y Delta r. Contacts c and d are
// independent iff their row sets are disjoint; contacts in different subtrees of the elimination tree are,
// apart from the shared separator rows near the root, so a nested-dissection ordering exposes the parallelism.
namespace ffclib {

// How a contact visit updates r_c: one projection step (PGS) or the exact local solution (NSGS).
enum class LocalSolver { Projection, Exact };

struct SchurGaussSeidelSettings {
    Law law{Law::Coulomb};
    double atol{1e-6};  // absolute tolerance, velocity units; > 0
    double rtol{0};     // relative tolerance; >= 0
    int max_sweeps{10000};
    double relaxation{1};  // omega: 1 Gauss-Seidel, between 1 and 2 over-relaxation (SOR)
    LocalSolver local_solver{LocalSolver::Projection};
    double regularization{1e-10};  // eps of schur.hpp: compliance of the rows without one, relative to their mobility; >= 0
    int refinement_steps{2};       // iterative refinement of the final (v, lambda) against delta = 0; >= 0
};

// Starts from the contact percussions of `guess` (its v and lambda are not used: they follow from r) or from
// zero. Throws std::invalid_argument for invalid settings, a guess that does not match the problem, or a K that
// cannot be factorized (perfect rows with regularization 0 may give a zero pivot).
Result schurGaussSeidel(const Problem& pb, const SchurGaussSeidelSettings& settings, const Solution* guess = nullptr);

}  // namespace ffclib
