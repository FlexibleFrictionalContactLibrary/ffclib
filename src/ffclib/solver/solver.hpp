#pragma once

#include <cmath>
#include <limits>
#include <string>

#include <ffclib/error.hpp>
#include <ffclib/problem.hpp>

// What all solvers share: the contact law they solve and their result.
namespace ffclib {

// Coulomb's law (with De Saxce's shift mu ||u_T||) or the convexified law (without), as in error.hpp.
enum class Law { Coulomb, Convexified };

// Growth of a sweep's absolute error over that of the first sweep beyond which an iteration has diverged: the first
// error then lies below the rounding of the current one, so the iterate keeps nothing of where it started.
inline constexpr double kDivergenceGrowth = 1 / std::numeric_limits<double>::epsilon();

// A sweep with absolute error `error` (velocity units) has diverged if that is not finite (NaN or overflow) or exceeds
// kDivergenceGrowth times the first sweep's error.
inline bool diverged(double error, double firstError) {
    return !std::isfinite(error) || error > kDivergenceGrowth * firstError;
}

struct Result {
    Solution solution;      // the solver's own v (Gauss-Seidel: M^-1 (f + H r + G lambda)), r, lambda
    bool converged{false};  // the solver met its stopping criterion (atol and rtol of its settings;
                            // conic solvers: in their own measures)
    std::string status;     // the solver's own description of the outcome
    int iterations{0};      // the solver's iterations (Gauss-Seidel: sweeps)
    Errors errors;          // errors(problem, solution)
    double seconds{0};      // wall time of the solve, setup included; without the error's weights rho_c
                            // (contactRho()) unless the solver uses them itself, and without the errors
};

}  // namespace ffclib
