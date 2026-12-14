#pragma once

#include <cmath>

// The local step of a contact for the GPU solver, on host and device: the projection onto the friction cone with the
// branches of cone.hpp, the natural map of the stopping test, and the largest eigenvalue of a symmetric 3 x 3 matrix.
// Plain C++ without Eigen, so that nvcc compiles it for the device; on the host it can be compared with cone.hpp.
#ifdef __CUDACC__
#define FFCLIB_HD __host__ __device__
#else
#define FFCLIB_HD
#endif

namespace ffclib::gpu {

struct Vec3 {
    double x{0}, y{0}, z{0};
};

FFCLIB_HD inline Vec3 operator+(Vec3 a, Vec3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
FFCLIB_HD inline Vec3 operator-(Vec3 a, Vec3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
FFCLIB_HD inline Vec3 operator*(double s, Vec3 a) {
    return {s * a.x, s * a.y, s * a.z};
}
FFCLIB_HD inline Vec3 operator/(Vec3 a, double s) {
    return {a.x / s, a.y / s, a.z / s};
}
FFCLIB_HD inline double dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
FFCLIB_HD inline bool isZero(Vec3 a) {
    return a.x == 0 && a.y == 0 && a.z == 0;
}
// ||(a, b)|| as cone.hpp's tangentialNorm().
FFCLIB_HD inline double tangentialNorm(double a, double b) {
    return sqrt(a * a + b * b);
}

// proj_{K_mu}(x), as projectOntoFrictionCone() of cone.hpp.
FFCLIB_HD inline Vec3 projectOntoFrictionCone(Vec3 x, double mu) {
    const double tNorm = tangentialNorm(x.y, x.z);
    if (mu * tNorm <= -x.x) return {0, 0, 0};
    if (tNorm <= mu * x.x) return x;
    const double r = (x.x + mu * tNorm) / (1 + mu * mu);
    const double scaleT = mu * r / tNorm;
    return {r, scaleT * x.y, scaleT * x.z};
}

// The projection step of a contact (schur_gauss_seidel.cpp's updateContact with LocalSolver::ProjectSoc): the new r
// with the update step omega rho, and the natural map d at the test step relaxation rho. coulomb: De Saxce's shift.
struct ContactStep {
    Vec3 r, naturalMap;
};

FFCLIB_HD inline ContactStep projectionStep(bool coulomb, double mu, double rho, double relaxation, double omega, Vec3 r0, Vec3 u) {
    const double step = relaxation * rho;
    Vec3 uHat = u;
    if (coulomb) uHat.x += mu * tangentialNorm(u.y, u.z);
    ContactStep out;
    out.r = projectOntoFrictionCone(r0 - step * uHat, mu);
    out.naturalMap = (1 / step) * (r0 - out.r);  // one division: three cost the contact kernel 4 registers
    if (omega != relaxation) out.r = projectOntoFrictionCone(r0 - omega * rho * uHat, mu);
    return out;
}

// The largest eigenvalue of the symmetric matrix [a00 a01 a02; a01 a11 a12; a02 a12 a22], in closed form (the
// trigonometric solution of the characteristic cubic).
FFCLIB_HD inline double largestEigenvalue(double a00, double a01, double a02, double a11, double a12, double a22) {
    const double offDiagonal = a01 * a01 + a02 * a02 + a12 * a12;
    if (offDiagonal == 0) return fmax(a00, fmax(a11, a22));
    const double q = (a00 + a11 + a22) / 3;
    const double b00 = a00 - q, b11 = a11 - q, b22 = a22 - q;
    const double p = sqrt((b00 * b00 + b11 * b11 + b22 * b22 + 2 * offDiagonal) / 6);
    // det((A - q I) / p) / 2, clamped against rounding
    const double det = b00 * (b11 * b22 - a12 * a12) - a01 * (a01 * b22 - a12 * a02) + a02 * (a01 * a12 - b11 * a02);
    const double half = fmin(1.0, fmax(-1.0, det / (2 * p * p * p)));
    return q + 2 * p * cos(acos(half) / 3);
}

}  // namespace ffclib::gpu
