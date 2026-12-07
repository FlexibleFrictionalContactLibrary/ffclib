#pragma once

#include <optional>

#include <ffclib/ordering.hpp>
#include <ffclib/schur.hpp>
#include <ffclib/solver/solver.hpp>

// Projected Gauss-Seidel on the contacts with the bilateral rows eliminated exactly (Schur complement).
//
// The bilateral rows are eliminated once with the factorization of schur.hpp (K = [M, G; G^T, -C]). That leaves
// the contact problem in the relative velocities u = W r + q with the effective Delassus matrix W = Y^T D^-1 Y
// (schur.hpp) and q = H^T v_0 + w, v_0 the velocity of r = 0. Each 3 x 3 column block Y_c is stored compactly on its rows (ancestors
// of the contact's velocities in the elimination tree). The sweep keeps t = D^-1 Y r (length nv + nb) and visits each contact c
// once:
//
//   u_c   = q_c + Y_c^T t                                     gather
//   r_c  <- proj_K(r_c - omega rho_c u_hat_c),  rho_c = 1 / lambda_max(W_cc),  W_cc = Y_c^T D^-1 Y_c
//   t    += D^-1 Y_c (r_c^new - r_c^old)                      scatter
//
// with u_hat_c as in gauss_seidel.hpp (De Saxce's shift for Coulomb's law). With LocalSolver::ProjectAlartCurnier
// the step is r_c <- projectAlartCurnier(r_c - omega rho_c u_c) (cone.hpp: r_N onto [0, inf), then r_T onto the disc
// of radius mu r_N), whose fixed points are Coulomb's law without the shift; it does not solve the convexified law.
// With LocalSolver::Exact the projection step is replaced by the exact solution of the contact's local problem
// u_c = W_cc r_c + (u_c - W_cc r_c) with all other contacts frozen (solver/local.hpp, closed form up to a quartic; the
// projection step if it fails). K is factorized once per solve; a contact visit costs a gather and a scatter over the
// contact's rows and no linear solve, and the compliant forces are exact for the current r at every update, however
// stiff C is. After the sweeps (v, lambda) are solved from r with K and refined against it.
//
// Stopping test as gauss_seidel.hpp, with rho_c from W_cc: a sweep converges if every contact met
// |d_N| <= atol + rtol |u_N| and ||d_T|| <= atol + rtol ||u_T||, d = (r_c - proj_K(r_c - omega rho_c u_hat_c)) /
// (omega rho_c), at the state before its update (for all local solvers: Coulomb's law with De Saxce's shift, whose
// solutions are those of Alart and Curnier's projections). t is maintained by the scatters; a sweep
// that passes is confirmed by one more from t recomputed from r, so that round-off cannot fake convergence.
// For the convexified law it is block coordinate descent on the convex dual for 0 < omega < 2; for Coulomb's law
// convergence is not guaranteed. Contacts with W_cc = 0 keep their starting value.
//
// Nesterov's extrapolation (nesterov.hpp, on by default) extrapolates r and t, which is linear in r.
//
// Mapping to a GPU: K is factorized once per problem (cuDSS), Y is a CSR matrix with three values per row
// (stacked contact blocks), the gather and scatter are rows of Y^T t and D^-1 Y dr. Contacts c and d are
// independent iff their row sets are disjoint; contacts in different subtrees of the elimination tree are,
// apart from the shared separator rows near the root, so a nested-dissection ordering exposes the parallelism.
namespace ffclib {

// How a contact visit updates r_c (the local solver): one projection onto the friction cone, a second-order cone
// (project-soc); Alart and Curnier's separate projections of the normal and the tangential part (project-alart-curnier,
// Coulomb's law only); or the exact solution of the local problem (exact-quartic, solver/local.hpp).
enum class LocalSolver { ProjectSoc, ProjectAlartCurnier, Exact };

struct SchurGaussSeidelSettings {
    Law law{Law::Coulomb};
    double atol{1e-6};  // absolute tolerance, velocity units; > 0
    double rtol{0};     // relative tolerance; >= 0
    int max_sweeps{10000};
    double relaxation{1};  // omega: 1 Gauss-Seidel, between 1 and 2 over-relaxation (SOR)
    LocalSolver local_solver{LocalSolver::ProjectSoc};
    int refinement_steps{2};                        // iterative refinement of the final (v, lambda) against K (round-off); >= 0
    Ordering ordering{Ordering::NestedDissection};  // fill-reducing ordering of K (ordering.hpp)
    bool nesterov{true};
};

// The solver for a sequence of problems, e.g. the time steps of one simulation. It keeps the factorization of K between
// solves: while K keeps its pattern (the same bodies and bilateral rows, other values) the ordering and the symbolic
// analysis of K are reused and only its numeric factorization is redone; a problem with another pattern is analyzed
// anew (schur.hpp). Results are the same as those of schurGaussSeidel(), which analyzes every problem.
class SchurGaussSeidel {
   public:
    // Throws std::invalid_argument for invalid settings (also LocalSolver::ProjectAlartCurnier with Law::Convexified).
    explicit SchurGaussSeidel(const SchurGaussSeidelSettings& settings = {});

    // Starts from the contact percussions of `guess` (its v and lambda are not used) or from zero. Throws
    // std::invalid_argument for a guess that does not match the problem or a K that cannot be factorized (schur.hpp: a
    // zero pivot of a row without compliance). The status says whether the analysis was reused.
    Result solve(const Problem& pb, const Solution* guess = nullptr);

   private:
    SchurGaussSeidelSettings m_settings;
    std::optional<SchurComplement> m_schur;  // of the last problem; refers to it only during solve()
};

// One problem: SchurGaussSeidel(settings).solve(pb, guess).
Result schurGaussSeidel(const Problem& pb, const SchurGaussSeidelSettings& settings, const Solution* guess = nullptr);

}  // namespace ffclib
