#include <ffclib/solver/conic/cuopt.hpp>

#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <cuopt/mathematical_optimization/cuopt_c.h>

namespace ffclib {

// The arrays are handed to cuOpt without conversion: cuOpt's default build has 32-bit indices and doubles.
static_assert(std::is_same_v<cuopt_int_t, CSC::StorageIndex>, "cuOpt's index type must match CSC");
static_assert(std::is_same_v<cuopt_float_t, double>, "cuOpt's float type must be double");

namespace {

// Owns cuOpt's handles; its destroy functions take the address of a handle.
struct Handles {
    cuOptSolverSettings settings{nullptr};
    cuOptOptimizationProblem problem{nullptr};
    cuOptSolution solution{nullptr};

    Handles() = default;
    Handles(const Handles&) = delete;
    Handles& operator=(const Handles&) = delete;
    ~Handles() {
        if (solution) cuOptDestroySolution(&solution);
        if (problem) cuOptDestroyProblem(&problem);
        if (settings) cuOptDestroySolverSettings(&settings);
    }
};

void require(cuopt_int_t code, const char* call) {
    if (code != CUOPT_SUCCESS) throw std::runtime_error(std::string("ffclib cuOpt: ") + call + " returned " + std::to_string(code));
}

const char* terminationName(cuopt_int_t status) {
    switch (status) {
        case CUOPT_TERMINATION_STATUS_NO_TERMINATION:
            return "NO_TERMINATION";
        case CUOPT_TERMINATION_STATUS_OPTIMAL:
            return "OPTIMAL";
        case CUOPT_TERMINATION_STATUS_INFEASIBLE:
            return "INFEASIBLE";
        case CUOPT_TERMINATION_STATUS_UNBOUNDED:
            return "UNBOUNDED";
        case CUOPT_TERMINATION_STATUS_ITERATION_LIMIT:
            return "ITERATION_LIMIT";
        case CUOPT_TERMINATION_STATUS_TIME_LIMIT:
            return "TIME_LIMIT";
        case CUOPT_TERMINATION_STATUS_NUMERICAL_ERROR:
            return "NUMERICAL_ERROR";
        case CUOPT_TERMINATION_STATUS_PRIMAL_FEASIBLE:
            return "PRIMAL_FEASIBLE";
        case CUOPT_TERMINATION_STATUS_FEASIBLE_FOUND:
            return "FEASIBLE_FOUND";
        case CUOPT_TERMINATION_STATUS_CONCURRENT_LIMIT:
            return "CONCURRENT_LIMIT";
        case CUOPT_TERMINATION_STATUS_WORK_LIMIT:
            return "WORK_LIMIT";
        case CUOPT_TERMINATION_STATUS_UNBOUNDED_OR_INFEASIBLE:
            return "UNBOUNDED_OR_INFEASIBLE";
        default:
            return "unknown termination status";
    }
}

}  // namespace

Result cuopt(const Problem& pb, const ConicSettings& st) {
    if (st.form == ConicForm::Primal)
        throw std::invalid_argument("ffclib cuOpt: the velocity form (ConicForm::Primal) has the percussions as duals, which cuOpt does not return; use ConicForm::Dual or ReducedDual");
    const Vector rho = contactRho(pb);  // the error's weights, not part of the solve
    const auto start = std::chrono::steady_clock::now();
    // A dual form: its variables are v and the percussions, cuOpt's primal solution.
    const ConeProgram primal = coneProgram(pb, rho);
    const ConeProgram cp = st.form == ConicForm::Dual ? dualProgram(primal) : reducedDualProgram(pb, primal);
    const int n = static_cast<int>(cp.A.cols()), m = static_cast<int>(cp.A.rows()), nz = cp.dims.zero;

    // Variables (y, s): y those of the program, s one slack per cone row. Rows: A_i y = b_i (zero rows) and
    // A_i y + s_i = b_i (cone rows), in compressed rows.
    const int nx = n + m - nz;
    std::vector<Eigen::Triplet<double>> t;
    for (int j = 0; j < n; ++j)
        for (CSC::InnerIterator it(cp.A, j); it; ++it) t.emplace_back(static_cast<int>(it.row()), j, it.value());
    for (int i = nz; i < m; ++i) t.emplace_back(i, n + i - nz, 1.0);
    CSR rows(m, nx);
    rows.setFromTriplets(t.begin(), t.end());
    rows.makeCompressed();

    // Objective y'Qy + c'y (cuOpt's form has no factor 1/2): Q = P / 2 over both triangles (cp.P holds the upper
    // one), c = q. Bounds: s >= 0 on the nonnegative rows and on the first row of each second-order cone.
    std::vector<int> qRows, qCols;
    std::vector<double> qValues;
    for (int j = 0; j < n; ++j)
        for (CSC::InnerIterator it(cp.P, j); it; ++it) {
            if (it.value() == 0) continue;
            const int i = static_cast<int>(it.row());
            qRows.push_back(i);
            qCols.push_back(j);
            qValues.push_back(0.5 * it.value());
            if (i != j) {
                qRows.push_back(j);
                qCols.push_back(i);
                qValues.push_back(0.5 * it.value());
            }
        }
    std::vector<double> cost(static_cast<std::size_t>(nx), 0.0);
    for (int j = 0; j < n; ++j) cost[j] = cp.q[j];
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> lower(static_cast<std::size_t>(nx), -inf), upper(static_cast<std::size_t>(nx), inf);
    for (int k = 0; k < cp.dims.nonneg; ++k) lower[n + k] = 0;
    for (int k = cp.dims.nonneg, cone = 0; cone < static_cast<int>(cp.dims.soc.size()); k += cp.dims.soc[cone++]) lower[n + k] = 0;
    std::vector<double> rhs(cp.b.data(), cp.b.data() + m);
    std::vector<char> senses(static_cast<std::size_t>(m), CUOPT_EQUAL), types(static_cast<std::size_t>(nx), CUOPT_CONTINUOUS);

    Handles h;
    require(cuOptCreateSolverSettings(&h.settings), "cuOptCreateSolverSettings");
    auto setInt = [&](const char* name, cuopt_int_t value) { require(cuOptSetIntegerParameter(h.settings, name, value), name); };
    auto setFloat = [&](const char* name, cuopt_float_t value) { require(cuOptSetFloatParameter(h.settings, name, value), name); };
    setInt(CUOPT_METHOD, CUOPT_METHOD_BARRIER);  // the method for quadratic constraints
    setInt(CUOPT_LOG_TO_CONSOLE, st.verbose ? 1 : 0);
    if (st.atol > 0)
        for (const char* name : {CUOPT_ABSOLUTE_PRIMAL_TOLERANCE, CUOPT_ABSOLUTE_DUAL_TOLERANCE, CUOPT_ABSOLUTE_GAP_TOLERANCE}) setFloat(name, st.atol);
    if (st.rtol > 0)
        for (const char* name : {CUOPT_RELATIVE_PRIMAL_TOLERANCE, CUOPT_RELATIVE_DUAL_TOLERANCE, CUOPT_RELATIVE_GAP_TOLERANCE}) setFloat(name, st.rtol);
    if (st.max_iterations > 0) setInt(CUOPT_ITERATION_LIMIT, st.max_iterations);
    if (st.time_limit > 0) setFloat(CUOPT_TIME_LIMIT, st.time_limit);

    require(cuOptCreateProblem(m, nx, CUOPT_MINIMIZE, 0.0, cost.data(), rows.outerIndexPtr(), rows.innerIndexPtr(), rows.valuePtr(), senses.data(), rhs.data(), lower.data(), upper.data(),
                               types.data(), &h.problem),
            "cuOptCreateProblem");
    if (!qValues.empty()) require(cuOptSetQuadraticObjective(h.problem, static_cast<cuopt_int_t>(qValues.size()), qRows.data(), qCols.data(), qValues.data()), "cuOptSetQuadraticObjective");
    // Each second-order cone (s_0, s_1, ...) as sum_{i >= 1} s_i^2 - s_0^2 <= 0 with s_0 >= 0 (bounds above).
    for (int k = cp.dims.nonneg, cone = 0; cone < static_cast<int>(cp.dims.soc.size()); k += cp.dims.soc[cone++]) {
        const int d = cp.dims.soc[cone];
        std::vector<cuopt_int_t> vars(static_cast<std::size_t>(d));
        std::vector<cuopt_float_t> coefficients(static_cast<std::size_t>(d), 1.0);
        for (int i = 0; i < d; ++i) vars[i] = n + k + i;
        coefficients[0] = -1;
        require(cuOptAddQuadraticConstraint(h.problem, d, vars.data(), vars.data(), coefficients.data(), 0, nullptr, nullptr, CUOPT_LESS_THAN, 0.0), "cuOptAddQuadraticConstraint");
    }

    Result res;
    Vector x = Vector::Zero(nx);
    const cuopt_int_t rc = cuOptSolve(h.problem, h.settings, &h.solution);
    if (!h.solution || rc != CUOPT_SUCCESS) {
        res.status = "no solution: cuOptSolve returned " + std::to_string(rc);
        if (rc == CUOPT_VALIDATION_ERROR) res.status += " (cuOpt reports this also without a usable NVIDIA GPU and driver)";
    } else {
        cuopt_int_t termination = -1;
        require(cuOptGetTerminationStatus(h.solution, &termination), "cuOptGetTerminationStatus");
        res.status = terminationName(termination);
        res.converged = termination == CUOPT_TERMINATION_STATUS_OPTIMAL;
        cuopt_int_t iterations = 0;
        if (cuOptGetSolutionIntAttribute(h.solution, CUOPT_SOLUTION_ATTR_LP_NUM_ITERATIONS, &iterations) == CUOPT_SUCCESS) res.iterations = iterations;
        require(cuOptGetPrimalSolution(h.solution, x.data()), "cuOptGetPrimalSolution");
    }
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    res.solution = solutionFromConeProgram(pb, primal, st.form, x.head(n), Vector());
    res.errors = errors(pb, res.solution, rho);
    return res;
}

}  // namespace ffclib
