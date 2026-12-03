#pragma once

#include <ffclib/solver/conic/cone_program.hpp>
#include <ffclib/solver/solver.hpp>

namespace ffclib {

// The convexified law with NVIDIA cuOpt's barrier method (GPU). cuOpt has no cone type: a second-order cone is a
// quadratic constraint sum_{i >= 1} s_i^2 - s_0^2 <= 0 with s_0 >= 0, and for problems with quadratic constraints cuOpt
// returns no dual values. The percussions must therefore be variables: cuOpt gets one of the two dual forms,
// chosen by ConicSettings::form, ConicForm::Dual (dualProgram(coneProgram(pb, rho)), the default) or
// ConicForm::ReducedDual (reducedDualProgram(pb, coneProgram(pb, rho)), without the copies pi of the compliant
// multipliers). ConicForm::Primal, the velocity form, has the percussions as duals and throws std::invalid_argument.
// Any cone program maps to cuOpt as: zero rows as equalities, one slack variable s_i per cone row
// (A_i y + s_i = b_i), s >= 0 on the nonnegative rows, each second-order cone as above, and the objective
// 1/2 y'Py + q'y as cuOpt's y'Qy + c'y with Q = P / 2.
//
// Contacts that act on no velocity are left out (r_c = 0). Built with FFCLIB_WITH_CUOPT (cuOpt >= 26.10.1).
// Result::converged: cuOpt's termination status OPTIMAL. Without a solution (e.g. no usable NVIDIA GPU),
// Result::status says why and the percussions are zero.
Result cuopt(const Problem& pb, const ConicSettings& settings = ConicSettings{ConicForm::Dual});

}  // namespace ffclib
