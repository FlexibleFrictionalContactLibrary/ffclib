#pragma once

#include <vector>

#include <ffclib/problem.hpp>
#include <ffclib/solver/gpu/cuda_util.hpp>

// K = [M, G; G^T, -C] analyzed, factorized and solved by cuDSS on one stream (GPU solver, GpuSetup::Device).
//
// The lower triangle of K in compressed columns (schur.hpp: kktMatrix) is, read as compressed rows, its upper
// triangle: it is passed to cuDSS without conversion (symmetric, upper view). The ordering is the CPU's
// (schur.hpp: factorOrder), given to cuDSS as its user permutation in place of its own reordering: every row without
// compliance comes after its velocities, so every pivot is nonzero for a nonsingular K, and the factorization needs no
// pivoting (1 x 1 pivots, D diagonal). Matching is off (cuDSS's default). After the factorization the solver checks the
// status, that no pivot was perturbed, and, if cuDSS reports it, the inertia (nv positive, nb negative pivots:
// Sylvester's law, the Schur complement -C - G^T M^-1 G being negative definite for a nonsingular K).
namespace ffclib::gpu {

class CudssFactor {
   public:
    // Creates the handle on `stream` (the context part of the timings).
    explicit CudssFactor(cudaStream_t stream);
    CudssFactor(const CudssFactor&) = delete;
    CudssFactor& operator=(const CudssFactor&) = delete;
    ~CudssFactor();

    // Uploads K and runs the analysis (symbolic factorization) in the elimination order `order` (order[k]: the row of K
    // eliminated k-th).
    void analyze(const CSC& lowerK, std::vector<int> order);
    // Numeric factorization; throws std::invalid_argument like the CPU (a pivot that would need pivoting or
    // perturbation) and std::runtime_error if the inertia is not (nv, nb).
    void factorize(int nv, int nb);
    // x = the given phases (cudssPhase_t flags) applied to b; n x columns, column major, device memory.
    void execute(int phases, const double* b, double* x, int columns);
    void setRefinementSteps(int steps);
    int size() const { return m_n; }
    bool inertiaChecked() const { return m_inertiaChecked; }  // cuDSS reported the inertia, and it was (nv, nb)

   private:
    cudaStream_t m_stream;
    cudssHandle_t m_handle{nullptr};
    cudssConfig_t m_config{nullptr};
    cudssData_t m_data{nullptr};
    cudssMatrix_t m_matrix{nullptr};
    int m_n{0};
    bool m_inertiaChecked{false};
    std::vector<int> m_order;  // the user permutation, kept for cuDSS as long as the analysis
    DeviceBuffer<int> m_rowStart, m_column;
    DeviceBuffer<double> m_value;
};

}  // namespace ffclib::gpu
