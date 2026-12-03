#pragma once

#include <cmath>
#include <initializer_list>
#include <limits>
#include <vector>

#include <ffclib/problem.hpp>

// Nesterov's extrapolation between the sweeps of a Gauss-Seidel solver, with adaptive restart (O'Donoghue and Candes,
// "Adaptive restart for accelerated gradient schemes", 2015; as CardilloCxx's nesterovIterate()). With x_k the
// outputs of the sweeps and y_k their inputs,
//
//   x_{k+1} = sweep(y_k),   y_{k+1} = x_{k+1} + beta_{k+1} (x_{k+1} - x_k),   beta_{k+1} = (a_k - 1) / a_{k+1},
//   a_{k+1} = (1 + sqrt(1 + 4 a_k^2)) / 2,   a_0 = 1.
//
// The momentum restarts (y_{k+1} = x_{k+1}, a = 1) when the sweep's absolute error grows by more than kErrorGrowth,
// or when the step reverses its direction, (y_k - x_{k+1})^T (x_{k+1} - x_k) > 0, tested on the percussions
// (y_k - x_{k+1} is the gradient mapping of the sweep). The percussions and what the solver keeps linear in them (e.g. velocities)
// are extrapolated alike.
namespace ffclib {

class Nesterov {
   public:
    // Relative growth of the error between two sweeps that restarts the momentum.
    static constexpr double kErrorGrowth = 1.05;

    // The state vectors, updated by the sweeps in place: the percussions (all of them in the restart test) and the
    // vectors linear in them. With enabled = false every call does nothing.
    Nesterov(bool enabled, std::initializer_list<Vector*> percussions, std::initializer_list<Vector*> linear) : m_enabled(enabled), m_state(percussions), m_tested(percussions.size()) {
        m_state.insert(m_state.end(), linear.begin(), linear.end());
        if (!m_enabled) return;
        for (const Vector* x : m_state) m_previous.push_back(*x);
        m_input.resize(m_tested);
    }

    // Before a sweep: remembers its input y_k.
    void beforeSweep() {
        if (!m_enabled) return;
        for (std::size_t i = 0; i < m_tested; ++i) m_input[i] = *m_state[i];
        m_extrapolated = false;
    }

    // After a sweep with the given absolute error (velocity units, not relative to a tolerance): replaces its output
    // x_{k+1} by the next input y_{k+1}.
    void afterSweep(double error) {
        if (!m_enabled) return;
        const double a1 = 0.5 * (1 + std::sqrt(1 + 4 * m_a * m_a));
        const double beta = (m_a - 1) / a1;
        double direction = 0;
        for (std::size_t i = 0; i < m_tested; ++i) direction += (m_input[i] - *m_state[i]).dot(*m_state[i] - m_previous[i]);
        const bool restart = !(error <= kErrorGrowth * m_errorBefore) || direction > 0;
        m_errorBefore = error;
        if (restart) {
            reset();
            return;
        }
        for (std::size_t i = 0; i < m_state.size(); ++i) {
            Vector& x = *m_state[i];
            Vector extrapolated = x + beta * (x - m_previous[i]);
            m_previous[i].swap(x);  // x_k <- x_{k+1}
            x.swap(extrapolated);   // the next input
        }
        m_a = a1;
        m_extrapolated = beta != 0;
    }

    // Drops the momentum: the current state is the next input as it is.
    void reset() {
        if (!m_enabled) return;
        for (std::size_t i = 0; i < m_state.size(); ++i) m_previous[i] = *m_state[i];
        m_a = 1;
        m_extrapolated = false;
    }

    // After the last sweep: the state is the last sweep output, also if the loop ended after an extrapolation that no
    // sweep used.
    void finish() {
        if (!m_enabled || !m_extrapolated) return;
        for (std::size_t i = 0; i < m_state.size(); ++i) *m_state[i] = m_previous[i];
        m_extrapolated = false;
    }

    // The state was extrapolated by the last afterSweep, not computed by a sweep.
    bool extrapolated() const { return m_extrapolated; }

   private:
    bool m_enabled;
    std::vector<Vector*> m_state;
    std::size_t m_tested;            // the first m_tested state vectors are the percussions
    std::vector<Vector> m_previous;  // x_k
    std::vector<Vector> m_input;     // y_k of the percussions
    double m_a{1};
    double m_errorBefore{std::numeric_limits<double>::infinity()};
    bool m_extrapolated{false};
};

}  // namespace ffclib
