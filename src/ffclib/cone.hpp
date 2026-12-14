#pragma once

#include <algorithm>
#include <cmath>

#include <Eigen/Core>

// The friction cone of one contact, components (N, T1, T2):
//
//   K_mu  = { x : ||x_T|| <= mu x_N }     percussions
//   K_mu* = { y : mu ||y_T|| <= y_N }     velocities
//
// K_mu* is the dual cone of K_mu, { y : y^T x >= 0 for all x in K_mu }. The polar cone of K_mu,
// { y : y^T x <= 0 for all x in K_mu }, is its negative -K_mu* = { y : mu ||y_T|| <= -y_N }. Moreau's decomposition:
// every x = proj_{K_mu}(x) + proj_{-K_mu*}(x), the two parts orthogonal.
namespace ffclib {

// ||(a, b)||, without std::hypot's scaling (several times slower): overflows only beyond 1e154, where an iteration has
// diverged long before.
inline double tangentialNorm(double a, double b) {
    return std::sqrt(a * a + b * b);
}

// proj_{K_mu}(x): zero for x in the polar cone -K_mu* (tested first: at mu = 0 it catches every point with x_N <= 0),
// x itself for x in K_mu, otherwise the closest point on the boundary.
inline Eigen::Vector3d projectOntoFrictionCone(const Eigen::Vector3d& x, double mu) {
    const double tNorm = tangentialNorm(x[1], x[2]);
    if (mu * tNorm <= -x[0]) return Eigen::Vector3d::Zero();
    if (tNorm <= mu * x[0]) return x;
    // The closest boundary point (r, mu r x_T / ||x_T||) with r = (x_N + mu ||x_T||) / (1 + mu^2); tNorm > 0 here.
    const double r = (x[0] + mu * tNorm) / (1 + mu * mu);
    const double scaleT = mu * r / tNorm;
    return {r, scaleT * x[1], scaleT * x[2]};
}

// Alart and Curnier's projections, normal and tangential part separately: x_N onto [0, inf), then x_T onto the disc of
// radius mu x_N (the new normal part). r = projectAlartCurnier(r - rho u, mu) holds exactly where r and u satisfy
// Coulomb's law (without De Saxce's shift): u_N >= 0 ⊥ r_N >= 0, ||r_T|| <= mu r_N, r_T opposite to a nonzero u_T and
// on the boundary then.
inline Eigen::Vector3d projectAlartCurnier(const Eigen::Vector3d& x, double mu) {
    const double normal = std::max(0.0, x[0]);
    const double tNorm = tangentialNorm(x[1], x[2]);
    const double radius = mu * normal;
    if (tNorm <= radius) return {normal, x[1], x[2]};
    const double scaleT = radius / tNorm;  // tNorm > radius >= 0
    return {normal, scaleT * x[1], scaleT * x[2]};
}

}  // namespace ffclib
