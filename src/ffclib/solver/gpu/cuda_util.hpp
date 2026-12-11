#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cudss.h>

// Error checks, device memory and timers of the GPU solver (internal; includes CUDA headers).
namespace ffclib::gpu {

[[noreturn]] inline void fail(const char* what, const char* call, const char* file, int line) {
    throw std::runtime_error(std::string("ffclib GPU: ") + call + " failed (" + what + ") at " + file + ":" + std::to_string(line));
}

inline const char* cudssStatusName(cudssStatus_t status) {
    switch (status) {
        case CUDSS_STATUS_SUCCESS:
            return "success";
        case CUDSS_STATUS_NOT_INITIALIZED:
            return "not initialized";
        case CUDSS_STATUS_ALLOC_FAILED:
            return "allocation failed";
        case CUDSS_STATUS_INVALID_VALUE:
            return "invalid value";
        case CUDSS_STATUS_NOT_SUPPORTED:
            return "not supported";
        case CUDSS_STATUS_EXECUTION_FAILED:
            return "execution failed";
        case CUDSS_STATUS_INTERNAL_ERROR:
            return "internal error";
        case CUDSS_STATUS_IR_FAILED:
            return "iterative refinement failed";
    }
    return "unknown status";
}

}  // namespace ffclib::gpu

#define FFCLIB_CUDA_CHECK(call)                                                                                            \
    do {                                                                                                                   \
        const cudaError_t ffclibStatus = (call);                                                                           \
        if (ffclibStatus != cudaSuccess) ::ffclib::gpu::fail(cudaGetErrorString(ffclibStatus), #call, __FILE__, __LINE__); \
    } while (false)

#define FFCLIB_CUDSS_CHECK(call)                                                                                                                \
    do {                                                                                                                                        \
        const cudssStatus_t ffclibStatus = (call);                                                                                              \
        if (ffclibStatus != CUDSS_STATUS_SUCCESS) ::ffclib::gpu::fail(::ffclib::gpu::cudssStatusName(ffclibStatus), #call, __FILE__, __LINE__); \
    } while (false)

namespace ffclib::gpu {

// Device memory of n elements of T, allocated and freed in the order of a stream (cudaMallocAsync).
template <class T>
class DeviceBuffer {
   public:
    DeviceBuffer() = default;
    DeviceBuffer(std::size_t n, cudaStream_t stream) { allocate(n, stream); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept { swap(other); }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        swap(other);
        return *this;
    }
    ~DeviceBuffer() {
        if (m_data) cudaFreeAsync(m_data, m_stream);  // no throw from a destructor
    }

    void allocate(std::size_t n, cudaStream_t stream) {
        if (m_data) FFCLIB_CUDA_CHECK(cudaFreeAsync(m_data, m_stream));
        m_data = nullptr;
        m_size = n;
        m_stream = stream;
        if (n > 0) FFCLIB_CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&m_data), n * sizeof(T), stream));
    }
    // Allocates and copies `host` (asynchronous: `host` must stay alive until the stream reaches the copy).
    void upload(const std::vector<T>& host, cudaStream_t stream) { upload(host.data(), host.size(), stream); }
    void upload(const T* host, std::size_t n, cudaStream_t stream) {
        allocate(n, stream);
        if (n > 0) FFCLIB_CUDA_CHECK(cudaMemcpyAsync(m_data, host, n * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
    void zero(cudaStream_t stream) {
        if (m_size > 0) FFCLIB_CUDA_CHECK(cudaMemsetAsync(m_data, 0, m_size * sizeof(T), stream));
    }
    // Copies to the host and waits for the stream.
    std::vector<T> download(cudaStream_t stream) const {
        std::vector<T> host(m_size);
        if (m_size > 0) FFCLIB_CUDA_CHECK(cudaMemcpyAsync(host.data(), m_data, m_size * sizeof(T), cudaMemcpyDeviceToHost, stream));
        FFCLIB_CUDA_CHECK(cudaStreamSynchronize(stream));
        return host;
    }

    T* data() { return m_data; }
    const T* data() const { return m_data; }
    std::size_t size() const { return m_size; }

   private:
    void swap(DeviceBuffer& other) noexcept {
        std::swap(m_data, other.m_data);
        std::swap(m_size, other.m_size);
        std::swap(m_stream, other.m_stream);
    }
    T* m_data{nullptr};
    std::size_t m_size{0};
    cudaStream_t m_stream{nullptr};
};

// Elapsed time between two events recorded on a stream: start(), then stop() returns the seconds (waits for the
// stop event).
class StreamTimer {
   public:
    explicit StreamTimer(cudaStream_t stream) : m_stream(stream) {
        FFCLIB_CUDA_CHECK(cudaEventCreate(&m_start));
        FFCLIB_CUDA_CHECK(cudaEventCreate(&m_stop));
    }
    StreamTimer(const StreamTimer&) = delete;
    StreamTimer& operator=(const StreamTimer&) = delete;
    ~StreamTimer() {
        cudaEventDestroy(m_start);
        cudaEventDestroy(m_stop);
    }
    void start() { FFCLIB_CUDA_CHECK(cudaEventRecord(m_start, m_stream)); }
    double stop() {
        FFCLIB_CUDA_CHECK(cudaEventRecord(m_stop, m_stream));
        FFCLIB_CUDA_CHECK(cudaEventSynchronize(m_stop));
        float ms = 0;
        FFCLIB_CUDA_CHECK(cudaEventElapsedTime(&ms, m_start, m_stop));
        return 1e-3 * ms;
    }

   private:
    cudaStream_t m_stream;
    cudaEvent_t m_start{}, m_stop{};
};

}  // namespace ffclib::gpu
