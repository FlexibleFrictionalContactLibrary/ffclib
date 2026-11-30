#pragma once

#include <Eigen/Core>

#include <ffclib/solver/solver.hpp>

// The frictional contact problem of one contact with all others frozen (a 3 x 3 SOCCP):
//
//   u = W r + q,   K* ∋ u_hat ⊥ r ∈ K,   W symmetric positive definite,
//
// u_hat = u + (mu ||u_T||, 0, 0) for Coulomb's law, u_hat = u for the convexified law. Its solutions are, in closed
// form up to the root of a quartic:
//
//   take-off   r = 0                       if q_hat(0) in K* (Coulomb: q_N >= 0; convexified: mu ||q_T|| <= q_N)
//   sticking   r = -W^-1 q                 if it lies in K (u = 0)
//   sliding    r = -(W + a B)^-1 q,  a > 0, r_N > 0, with a root of  p(a) = n(a)^T Q n(a),  n = adj(W + a B) q
//
// with Q = diag(-mu^2, 1, 1) (r on the cone's boundary) and
//
//   Coulomb      B = diag(0, 1, 1):              u_N = 0, u_T = -a r_T (sliding opposes the percussion)
//   convexified  B = diag(-mu, 1/mu, 1/mu):      u = a (mu r_N, -r_T / mu), the boundary of K* orthogonal to r
//
// The entries of adj(W + a B) are polynomials of degree <= 2 in a, so p has degree <= 4 (Bonnefon and Daviet,
// "Quartic formulation of Coulomb 3D frictional contact", INRIA RR-7465, 2011, for Coulomb's law). The roots are
// found from the companion matrix and polished by Newton's method on r(a)^T Q r(a). The convexified problem is a
// strictly convex cone QP with exactly one solution; Coulomb's local problem has at least one and may have several
// (sliding and sticking, or two sliding solutions), of which the one closest to `previous` is returned.
namespace ffclib {

// Writes the solution into r and returns true; returns false (r unchanged) if no candidate passes the check of its
// local natural map, e.g. for a singular W.
bool solveLocal(const Eigen::Matrix3d& W, const Eigen::Vector3d& q, double mu, Law law, const Eigen::Vector3d& previous, Eigen::Vector3d& r);

}  // namespace ffclib
