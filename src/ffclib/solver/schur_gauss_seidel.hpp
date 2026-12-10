#pragma once

#include <ffclib/ordering.hpp>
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
// convergence is not guaranteed. Contacts with H_c = 0 keep their starting value.
//
// Nesterov's extrapolation (nesterov.hpp, on by default) extrapolates r and t, which is linear in r.
//
// Group sweeps (Sweep::Colored, Relaxed, Jacobi). The contacts are partitioned into groups, renumbered group by group
// (each group a contiguous range in memory), and a sweep updates the groups one after another and the contacts of a
// group in parallel (OpenMP threads), all of them from the same t on the rows they share:
//
//   r_chi <- proj_K(r_chi - omega_chi P_chi u_hat_chi),   P = diag(rho_c I_3),
//
// each contact gathering u_c, updating r_c and scattering on the rows no other contact of its group touches (its
// exclusive rows), then the rows shared within the group updated row by row, t_j += D^-1_jj sum_c y_cj^T dr_c in the
// order of the contacts. The iterates do not depend on the number of threads (except through L_chi below), and the
// stopping test is the sequential one at the test step relaxation * rho_c, whatever the update step.
//
// - Colored: contacts whose row sets are disjoint do not interact (coloring.hpp: W_cd = 0, and their gathers and
//   scatters touch different entries of t). The colors of an exact coloring share no rows, omega_chi = relaxation, and
//   the iterates are those of the sequential sweep visiting the contacts color by color, bit for bit, for every local
//   solver. Many bodies with few contacts each (domino: 28 colors of about 11 000 contacts) color well; on one flexible
//   body (a rod) all contacts share the rows near the root of its elimination tree, every contact gets a color of its
//   own, and the colored sweep is the sequential one.
// - Relaxed: the colors of the relaxed coloring (coloring.hpp) may share the interface rows, those of more than
//   interface_multiplicity contacts (on a rod the rows near the root). The contacts of such a color are coupled, and
//   their group update is a projected gradient step on the color: it decreases the convex objective of the
//   convexified law, f(r) = r^T W r / 2 + q^T r, if omega_chi L_chi < 2 with L_chi = lambda_max(P^1/2 W_chi,chi P^1/2)
//   (block descent). Colors that share rows get omega_chi = min(relaxation, step_bound / L_chi), the others keep the
//   relaxation (L_chi = 1 by the choice of rho_c).
// - Jacobi: one group of all contacts, step min(relaxation, step_bound / L) rho_c with L = lambda_max(P^1/2 W P^1/2):
//   projected gradient descent preconditioned by P, with Nesterov's extrapolation FISTA (whose convergence guarantee for
//   the convexified law needs step_bound <= 1; the restarts protect larger steps).
// L_chi comes from a power iteration per group (at most power_iterations steps; its Rayleigh quotients approach L_chi
// from below). Only the projection steps are gradient steps: the exact local solver is rejected for Relaxed and Jacobi.
// With Nesterov's extrapolation, more threads change only the rounding of the sum in its restart test (nesterov.hpp),
// a yes/no decision, so the iterates of the colored sweep are the same unless that sum is within rounding of zero.
//
// The status reports the wall times of the parts: setup (analysis and numeric factorization of K, the contact blocks
// Y_c, W_cc, rho_c and q, the coloring with the renumbering and the shared rows, the power iteration), the sweeps (with Nesterov's extrapolation and the
// recomputations of t) and the final balance; the errors are computed after the timer stops.
namespace ffclib {

// How a contact visit updates r_c (the local solver): one projection onto the friction cone, a second-order cone
// (project-soc); Alart and Curnier's separate projections of the normal and the tangential part (project-alart-curnier,
// Coulomb's law only); or the exact solution of the local problem (exact-quartic, solver/local.hpp).
enum class LocalSolver { ProjectSoc, ProjectAlartCurnier, Exact };

// The order of the contact visits: one after another in their order (sequential), or group by group with the contacts
// of a group in parallel (above): the colors of an exact coloring (colored), of a relaxed coloring (relaxed), or all
// contacts at once (Jacobi).
enum class Sweep { Sequential, Colored, Relaxed, Jacobi };

// Relative growth of the Rayleigh quotient below which the power iteration for L_chi stops. The quotients increase
// towards L_chi from below; the margin of the step rule (step_bound < 2 for block descent) covers the rest.
inline constexpr double kPowerTolerance = 1e-3;

// The start vector of the power iteration (CPU and GPU solver): entries in [-1/2, 1/2) from a linear congruential
// generator, so that no eigenvector is missed by symmetry.
Vector powerIterationStart(Eigen::Index size);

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
    Sweep sweep{Sweep::Sequential};
    int threads{0};                  // OpenMP threads of the group sweeps; 0: OpenMP's default (OMP_NUM_THREADS); without OpenMP 1
    int interface_multiplicity{64};  // Relaxed: rows shared by more contacts do not separate the colors; >= 1
    double step_bound{1};            // Relaxed, Jacobi: relaxation of a coupled group min(relaxation, step_bound / L_chi); in (0, 2)
    int power_iterations{100};       // Relaxed, Jacobi: at most this many steps of the power iteration for L_chi; >= 1
};

// Starts from the contact percussions of `guess` (its v and lambda are not used) or from zero. Throws
// std::invalid_argument for invalid settings (also LocalSolver::ProjectAlartCurnier with Law::Convexified), a guess
// that does not match the problem, a zero pivot of K (redundant rows without compliance) or a blocked contact (schur.hpp).
Result schurGaussSeidel(const Problem& pb, const SchurGaussSeidelSettings& settings, const Solution* guess = nullptr);

}  // namespace ffclib
