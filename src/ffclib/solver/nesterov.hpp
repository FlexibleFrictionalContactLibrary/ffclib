#pragma once

#include <cmath>
#include <initializer_list>
#include <limits>
#include <vector>

#include <ffclib/parallel.hpp>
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
//
// The vector operations run on `threads` contiguous chunks of each vector in parallel (OpenMP, parallel.hpp); the
// chunks depend only on the number of threads, and the direction test sums their dot products in chunk order, so
// results are reproducible for a given number of threads (one thread: one chunk, the plain vector operations).
namespace ffclib {

class Nesterov {
   public:
    // Relative growth of the error between two sweeps that restarts the momentum.
    static constexpr double kErrorGrowth = 1.05;

    // The state vectors, updated by the sweeps in place: the percussions (all of them in the restart test) and the
    // vectors linear in them. With enabled = false every call does nothing.
    Nesterov(bool enabled, std::initializer_list<Vector*> percussions, std::initializer_list<Vector*> linear, int threads = 1)
        : m_enabled(enabled), m_state(percussions), m_tested(percussions.size()), m_threads(threads) {
        m_state.insert(m_state.end(), linear.begin(), linear.end());
        if (!m_enabled) return;
        for (const Vector* x : m_state) m_previous.push_back(*x);
        for (std::size_t i = 0; i < m_tested; ++i) m_input.push_back(*m_state[i]);
    }

    // Before a sweep: remembers its input y_k.
    void beforeSweep() {
        if (!m_enabled) return;
        for (std::size_t i = 0; i < m_tested; ++i)
            forChunks(m_input[i].size(), [&](Eigen::Index begin, Eigen::Index size, int) { m_input[i].segment(begin, size) = m_state[i]->segment(begin, size); });
        m_extrapolated = false;
    }

    // After a sweep with the given absolute error (velocity units, not relative to a tolerance): replaces its output
    // x_{k+1} by the next input y_{k+1}.
    void afterSweep(double error) {
        if (!m_enabled) return;
        const double a1 = 0.5 * (1 + std::sqrt(1 + 4 * m_a * m_a));
        const double beta = (m_a - 1) / a1;
        double direction = 0;
        std::vector<double> chunkDirection(static_cast<std::size_t>(m_threads));
        for (std::size_t i = 0; i < m_tested; ++i) {
            const Vector &y = m_input[i], &x = *m_state[i], &previous = m_previous[i];
            forChunks(x.size(), [&](Eigen::Index begin, Eigen::Index size, int chunk) {
                chunkDirection[chunk] = (y.segment(begin, size) - x.segment(begin, size)).dot(x.segment(begin, size) - previous.segment(begin, size));
            });
            for (const double d : chunkDirection) direction += d;
        }
        const bool restart = !(error <= kErrorGrowth * m_errorBefore) || direction > 0;
        m_errorBefore = error;
        if (restart) {
            reset();
            return;
        }
        for (std::size_t i = 0; i < m_state.size(); ++i) {
            Vector &x = *m_state[i], &previous = m_previous[i];
            forChunks(x.size(), [&](Eigen::Index begin, Eigen::Index size, int) {
                const Vector output = x.segment(begin, size);
                x.segment(begin, size) += beta * (output - previous.segment(begin, size));  // the next input
                previous.segment(begin, size) = output;                                     // x_k <- x_{k+1}
            });
        }
        m_a = a1;
        m_extrapolated = beta != 0;
    }

    // Drops the momentum: the current state is the next input as it is.
    void reset() {
        if (!m_enabled) return;
        for (std::size_t i = 0; i < m_state.size(); ++i)
            forChunks(m_previous[i].size(), [&](Eigen::Index begin, Eigen::Index size, int) { m_previous[i].segment(begin, size) = m_state[i]->segment(begin, size); });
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
    // f(begin, size, chunk) on the chunks of [0, n), one per thread, in parallel.
    template <class F>
    void forChunks(Eigen::Index n, const F& f) const {
        const int chunks = m_threads;
        FFCLIB_OMP(omp parallel for num_threads(chunks) schedule(static, 1))
        for (int k = 0; k < chunks; ++k) {
            const Eigen::Index begin = n * k / chunks, end = n * (k + 1) / chunks;
            f(begin, end - begin, k);
        }
    }

    bool m_enabled;
    std::vector<Vector*> m_state;
    std::size_t m_tested;  // the first m_tested state vectors are the percussions
    int m_threads;
    std::vector<Vector> m_previous;  // x_k
    std::vector<Vector> m_input;     // y_k of the percussions
    double m_a{1};
    double m_errorBefore{std::numeric_limits<double>::infinity()};
    bool m_extrapolated{false};
};

}  // namespace ffclib
