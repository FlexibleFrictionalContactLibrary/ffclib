#pragma once

#include <vector>

#include <ffclib/problem.hpp>

// The conic solvers solve the convexified law (no De Saxce shift). Clarabel and SCS take it as the cone program
//
//   min 1/2 x'Px + q'x   s.t.   Ax + s = b,  s in K = {0}^zero x R+^nonneg x SOC(3)^k
//
// (KKT: Px + q + A'z = 0, z in K*, s'z = 0), here in the velocity form with the cones on the rows:
//
//   x = (v, pi),  P = blkdiag(M, C_KK),  q = (-f, 0)    pi: one entry per bilateral row in K, the rows with a
//                                                      nonzero column of C
//   zero rows     G^T v + C_:K pi + s = -b              the bilateral rows
//   nonneg rows   -sigma_c H_N,c^T v + s_c = sigma_c w_N,c          contacts without friction (mu_c = 0)
//   SOC rows      -sigma_c S_c H_c^T v + s_c = sigma_c S_c w_c      contacts with friction, S_c = diag(1, mu_c, mu_c)
//
// The solution is v from x and the percussions from the duals of the rows: lambda = -z_zero (also for the
// compliant rows, whose pi equals it at the optimum; perfect rows have no pi), r_c = sigma_c S_c z_c
// (r_c = (sigma_c z_c, 0, 0) without friction). Contacts that act on no velocity (H_c = 0) are left out and get
// r_c = 0.
//
// sigma_c = sqrt(rho_c) (contactRho()) gives both members of a contact pair the same units: s_c = sigma_c S_c u_c
// and z_c = S_c^-1 r_c / sigma_c. Their natural map is then the contact error of error.hpp in the cone's metric,
// ||z_c - proj(z_c - s_c)|| = sigma_c ||r'_c - proj(r'_c - rho_c u'_c)|| / rho_c with r'_c = S_c^-1 r_c and
// u'_c = S_c u_c, so a solver's complementarity measure follows that error. The scale does not change the
// solution, the duality gap or the central path of an interior point method (the Nesterov-Todd scaling is
// invariant under positive factors per cone), only the units in which the solvers' stopping tests see the
// contacts.
namespace ffclib {

// Settings of the conic solvers. They go to each solver's own stopping test, which is not the error of
// error.hpp; 0 keeps the solver's default. atol and rtol set the solver's absolute and relative tolerances
// (Clarabel, ConicXX: gap_abs = atol, gap_rel = feas = rtol; SCS: eps_abs, eps_rel; QOCO: abstol, reltol;
// cuOpt: the absolute and relative primal, dual and gap tolerances).
//
// The solvers' tests are residuals of the KKT conditions of the cone program, scaled by the largest data and
// iterates (Clarabel, ConicXX: 2-norms of q, x, z; QOCO: infinity norms, the gap relative to the objective
// 1/2 v'Mv - f'v; SCS: infinity norms). The errors of error.hpp are these residuals unscaled: the stationarity
// Px + q + A'z is the balance (plus C(pi - lambda) on the compliant rows), the zero rows are the bilateral rows,
// cone membership and complementarity the contacts. An interior point method stops with r_c . u_c of the order
// gap / nc at every contact, so the contact error ~ min(u_N,c, r_N,c / rho_c) is of the order
// sqrt(gap / (nc rho_c)): it falls only with the square root of the gap.
// The program a conic solver gets: the cone program of coneProgram() (velocity form: v the variables, the
// percussions the duals of the cone rows), its dual of dualProgram() (v and the percussions the variables), or the
// dual reduced by the copies pi = lambda of the compliant rows (reducedDualProgram()). cuOpt takes only the two dual
// forms (cuopt.hpp).
enum class ConicForm { Primal, Dual, ReducedDual };

struct ConicSettings {
    ConicForm form{ConicForm::Primal};
    double atol{0};
    double rtol{0};
    int max_iterations{0};
    double time_limit{0};  // seconds
    bool verbose{false};   // the solver's own output
};

struct ConeDims {
    int zero{0};
    int nonneg{0};
    std::vector<int> soc;  // dimension of each second-order cone {(t, x) : ||x|| <= t}
};

struct ConeProgram {
    CSC P;  // upper triangle
    Vector q;
    CSC A;
    Vector b;
    ConeDims dims;
    Vector sigma;               // nc, the scale sigma_c of the rows of contact c (0 for contacts left out)
    std::vector<int> contacts;  // the contact of each nonnegative and second-order cone, in the order of the cones
};

// rho = contactRho(pb), computed by the caller (outside the solvers' timing).
ConeProgram coneProgram(const Problem& pb, const Vector& rho);

// Whether contact c acts on a velocity (H_c != 0); the conic solvers leave out the others (r_c = 0).
bool actsOnVelocity(const Problem& pb, int c);

// The dual of a cone program (min 1/2 x'Px + q'x s.t. Ax + s = b, s in K) as a cone program in y = (x, z):
//
//   min 1/2 x'Px + b'z   s.t.   Px + A'z = -q   (zero rows),   z_K in K*   (rows -z_K + s = 0, s in K*)
//
// z_K the duals of the nonnegative and second-order cone rows, which are self-dual, so the dual has the same cones;
// the duals of the zero rows are free. Its optimality conditions are those of cp, its variables cp's primal x and
// dual z (P x + q + A'z = 0 is cp's stationarity, the dual's cone rows cp's dual cone membership). Only the cones and
// the matrices are set (sigma, contacts empty).
ConeProgram dualProgram(const ConeProgram& cp);

// The dual of cp = coneProgram(pb, rho) with its copies pi of the compliant multipliers eliminated (pi = lambda), in
// y = (v, lambda, t), t the duals z_K of cp's cone rows (r_c = sigma_c S_c t_c):
//
//   min 1/2 v'Mv + 1/2 lambda'C lambda + b'lambda + (sigma S w)'t
//   s.t. M v - G lambda - sum_c sigma_c H_c S_c t_c = f   (zero rows),   t in K   (rows -t + s = 0)
//
// nb variables and rows fewer than dualProgram(cp) when every row is compliant. sigma and contacts are cp's.
ConeProgram reducedDualProgram(const Problem& pb, const ConeProgram& cp);

// The solution from a primal-dual pair (x, z) of cp = coneProgram(pb, rho): v from x, the percussions from z.
Solution solutionFromConeProgram(const Problem& pb, const ConeProgram& cp, const Vector& x, const Vector& z);

// The solution from the primal-dual pair (x, z) of the program solved in `form`: cp itself (as above),
// dualProgram(cp), whose variables x = (cp's x, cp's z) are used, or reducedDualProgram(pb, cp), whose variables
// x = (v, lambda, t) are used (the duals z of both dual forms are not).
Solution solutionFromConeProgram(const Problem& pb, const ConeProgram& cp, ConicForm form, const Vector& x, const Vector& z);

}  // namespace ffclib
