#pragma once

#include "problem.hpp"

// The errors of a candidate solution (v, r, lambda), one per condition of the problem, each evaluated at the
// candidate itself:
//
//   balance      ||M v - (f + H r + G lambda)||_inf                              momentum
//   bilateral    ||G^T v + b + C lambda||_inf                                    velocity
//   contact      max_c ||r_c - proj_K(r_c - rho_c u_hat_c)|| / rho_c             velocity
//
// with u = H^T v + w, the Euclidean norm, rho_c = 1 / lambda_max(W_cc) per contact with the effective Delassus
// block W_cc of the bilateral rows eliminated (contactRho(), schur.hpp; H_c^T M^-1 H_c without bilateral rows;
// contacts with H_c = 0 have no velocity and are skipped), and the contact error for both laws:
//
//   Coulomb's law     u_hat_c = u_c + (mu_c ||u_T,c||, 0, 0)    (De Saxce's shift)
//   convexified law   u_hat_c = u_c                             (what conic solvers solve)
//
// Each vanishes exactly where its condition holds. NaN in the candidate gives NaN in the errors that use it.
namespace ffclib {

struct Errors {
    double balance{0};      // ||M v - (f + H r + G lambda)||_inf
    double bilateral{0};    // ||G^T v + b + C lambda||_inf
    double coulomb{0};      // contacts, Coulomb's law
    double convexified{0};  // contacts, convexified law
};

// rho_c = 1 / lambda_max(W_cc) per contact, with the contact's effective Delassus block
//
//   W_cc = H_c^T M^-1 H_c - H_c^T M^-1 G S^-1 G^T M^-1 H_c,   S = G^T M^-1 G + C,
//
// the free mobility minus what the bilateral rows take away (perfect rows C_kk = 0 included), H_c in R^(nv x 3)
// the contact's three force directions. The bracket M^-1 - M^-1 G S^-1 G^T M^-1 is (K^-1)_vv, the top left nv x nv
// block of K^-1 with K = [M, G; G^T, -C], so W_cc = Hh_c^T K^-1 Hh_c with Hh_c = [H_c; 0], which is how it is
// evaluated (schur.hpp). rho_c is the inverse of the contact's largest mobility with the bilateral rows acting; 0 for
// contacts with H_c = 0 (the contact acts on no velocity), which the errors skip. The weight of the contact error, and
// the scale of the contact rows of the conic solvers (cone_program.hpp). Factorizes K = [M, G; G^T, -C] once; throws
// std::invalid_argument for a zero pivot (redundant rows without compliance) or a contact blocked by the rows
// (W_cc = 0 up to rounding: the problem is possibly ill-posed), schur.hpp.
Vector contactRho(const Problem& pb);

// rho_c^free = 1 / lambda_max(H_c^T diag(M)^-1 H_c) per contact: as contactRho() without the bilateral rows and with M
// replaced by its diagonal (exact for a diagonal M), 0 for H_c = 0. No factorization; the reference of the
// blocked-contact test (schur.hpp).
Vector freeContactRho(const Problem& pb);

// Maximum that keeps NaN (std::max may drop it), for errors accumulated over rows or contacts.
double nanMax(double a, double b);

// The largest eigenvalue of a symmetric 3 x 3 matrix (of W_cc: rho_c = 1 / largestEigenvalue(W_cc) if positive). Reads
// only the lower triangle (SelfAdjointEigenSolver).
double largestEigenvalue(const Eigen::Matrix3d& A);

// The errors of `candidate`, with rho_c = contactRho(pb) computed here (one factorization of the problem's KKT
// matrix). `pb` must pass check(); throws std::invalid_argument if the sizes of v, r or lambda do not match it.
Errors errors(const Problem& pb, const Solution& candidate);

// The errors of `candidate` with the given rho (nc entries, as returned by contactRho(pb)), so that a caller who
// evaluates several candidates of one problem computes rho only once. Throws std::invalid_argument also if the size
// of rho does not match.
Errors errors(const Problem& pb, const Solution& candidate, const Vector& rho);

}  // namespace ffclib
