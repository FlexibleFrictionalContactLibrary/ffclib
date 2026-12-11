#include <ffclib/solver/gpu/cudss_factor.hpp>

#include <stdexcept>
#include <string>
#include <utility>

namespace ffclib::gpu {

CudssFactor::CudssFactor(cudaStream_t stream) : m_stream(stream) {
    FFCLIB_CUDSS_CHECK(cudssCreate(&m_handle));
    FFCLIB_CUDSS_CHECK(cudssSetStream(m_handle, m_stream));
    FFCLIB_CUDSS_CHECK(cudssConfigCreate(&m_config));
    FFCLIB_CUDSS_CHECK(cudssDataCreate(m_handle, &m_data));
    cudssPivotType_t pivot = CUDSS_PIVOT_NONE;
    FFCLIB_CUDSS_CHECK(cudssConfigSet(m_config, CUDSS_CONFIG_PIVOT_TYPE, &pivot, sizeof pivot));
    // No matching (cuDSS's default picks one): its permutation would move the rows without compliance away from their
    // place behind their velocities in the user permutation.
    cudssMatchingAlg_t matching = CUDSS_MATCHING_ALG_NONE;
    FFCLIB_CUDSS_CHECK(cudssConfigSet(m_config, CUDSS_CONFIG_MATCHING_ALG, &matching, sizeof matching));
    int steps = 0;  // no refinement in the setup solves
    FFCLIB_CUDSS_CHECK(cudssConfigSet(m_config, CUDSS_CONFIG_IR_N_STEPS, &steps, sizeof steps));
}

CudssFactor::~CudssFactor() {
    if (m_matrix) cudssMatrixDestroy(m_matrix);
    if (m_data) cudssDataDestroy(m_handle, m_data);
    if (m_config) cudssConfigDestroy(m_config);
    if (m_handle) cudssDestroy(m_handle);
}

void CudssFactor::analyze(const CSC& lowerK, std::vector<int> order) {
    if (!lowerK.isCompressed()) throw std::invalid_argument("ffclib GPU: K must be compressed");
    m_n = static_cast<int>(lowerK.rows());
    m_order = std::move(order);
    FFCLIB_CUDSS_CHECK(cudssDataSet(m_handle, m_data, CUDSS_DATA_USER_PERM, m_order.data(), m_order.size() * sizeof(int)));
    m_rowStart.upload(lowerK.outerIndexPtr(), static_cast<std::size_t>(m_n) + 1, m_stream);
    m_column.upload(lowerK.innerIndexPtr(), static_cast<std::size_t>(lowerK.nonZeros()), m_stream);
    m_value.upload(lowerK.valuePtr(), static_cast<std::size_t>(lowerK.nonZeros()), m_stream);
    FFCLIB_CUDSS_CHECK(cudssMatrixCreateCsr(&m_matrix, m_n, m_n, lowerK.nonZeros(), m_rowStart.data(), nullptr, m_column.data(), m_value.data(), CUDA_R_32I, CUDA_R_32I, CUDA_R_64F,
                                            CUDSS_MTYPE_SYMMETRIC, CUDSS_MVIEW_UPPER, CUDSS_BASE_ZERO));
    // The dense matrices of the analysis and factorization are placeholders (cuDSS needs them, the phases do not
    // read them).
    DeviceBuffer<double> placeholder(static_cast<std::size_t>(m_n), m_stream);
    cudssMatrix_t x = nullptr, b = nullptr;
    FFCLIB_CUDSS_CHECK(cudssMatrixCreateDn(&x, m_n, 1, m_n, placeholder.data(), CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR));
    FFCLIB_CUDSS_CHECK(cudssMatrixCreateDn(&b, m_n, 1, m_n, placeholder.data(), CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR));
    const cudssStatus_t status = cudssExecute(m_handle, CUDSS_PHASE_ANALYSIS, m_config, m_data, m_matrix, x, b);
    cudssMatrixDestroy(x);
    cudssMatrixDestroy(b);
    FFCLIB_CUDSS_CHECK(status);
}

void CudssFactor::factorize(int nv, int nb) {
    DeviceBuffer<double> placeholder(static_cast<std::size_t>(m_n), m_stream);
    cudssMatrix_t x = nullptr, b = nullptr;
    FFCLIB_CUDSS_CHECK(cudssMatrixCreateDn(&x, m_n, 1, m_n, placeholder.data(), CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR));
    FFCLIB_CUDSS_CHECK(cudssMatrixCreateDn(&b, m_n, 1, m_n, placeholder.data(), CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR));
    const cudssStatus_t status = cudssExecute(m_handle, CUDSS_PHASE_FACTORIZATION, m_config, m_data, m_matrix, x, b);
    cudssMatrixDestroy(x);
    cudssMatrixDestroy(b);
    FFCLIB_CUDSS_CHECK(status);
    FFCLIB_CUDA_CHECK(cudaStreamSynchronize(m_stream));

    int info = 0, perturbed = 0, inertia[2] = {0, 0};
    std::size_t written = 0;
    FFCLIB_CUDSS_CHECK(cudssDataGet(m_handle, m_data, CUDSS_DATA_INFO, &info, sizeof info, &written));
    FFCLIB_CUDSS_CHECK(cudssDataGet(m_handle, m_data, CUDSS_DATA_NPIVOTS, &perturbed, sizeof perturbed, &written));
    if (info != 0 || perturbed != 0) throw std::invalid_argument("ffclib Schur Gauss-Seidel GPU: K cannot be factorized without pivoting (a zero pivot of a row without compliance)");
    // The inertia, where cuDSS reports it for this configuration.
    m_inertiaChecked = cudssDataGet(m_handle, m_data, CUDSS_DATA_INERTIA, inertia, sizeof inertia, &written) == CUDSS_STATUS_SUCCESS;
    if (m_inertiaChecked && (inertia[0] != nv || inertia[1] != nb))
        throw std::runtime_error("ffclib Schur Gauss-Seidel GPU: inertia of K (" + std::to_string(inertia[0]) + ", " + std::to_string(inertia[1]) + "), expected (" + std::to_string(nv) + ", " +
                                 std::to_string(nb) + ")");
}

void CudssFactor::execute(int phases, const double* b, double* x, int columns) {
    cudssMatrix_t xMatrix = nullptr, bMatrix = nullptr;
    FFCLIB_CUDSS_CHECK(cudssMatrixCreateDn(&xMatrix, m_n, columns, m_n, x, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR));
    FFCLIB_CUDSS_CHECK(cudssMatrixCreateDn(&bMatrix, m_n, columns, m_n, const_cast<double*>(b), CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR));
    const cudssStatus_t status = cudssExecute(m_handle, phases, m_config, m_data, m_matrix, xMatrix, bMatrix);
    cudssMatrixDestroy(xMatrix);
    cudssMatrixDestroy(bMatrix);
    FFCLIB_CUDSS_CHECK(status);
}

void CudssFactor::setRefinementSteps(int steps) {
    FFCLIB_CUDSS_CHECK(cudssConfigSet(m_config, CUDSS_CONFIG_IR_N_STEPS, &steps, sizeof steps));
}

}  // namespace ffclib::gpu
