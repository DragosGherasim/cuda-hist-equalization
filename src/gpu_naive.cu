#include "hist.hpp"

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(call)                                                         \
    do {                                                                         \
        cudaError_t err = (call);                                                \
        if (err != cudaSuccess) {                                                \
            throw std::runtime_error(std::string("CUDA error at ") +             \
                                     __FILE__ + ":" + std::to_string(__LINE__) + \
                                     " - " + cudaGetErrorString(err));           \
        }                                                                        \
    } while (0)

__global__ void histogram_naive_kernel(const uint8_t* __restrict__ pixels,
                                       size_t num_pixels,
                                       uint32_t* __restrict__ hist) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;

    // Grid-stride loop: each thread directly updates the global histogram via atomicAdd
    for (size_t i = idx; i < num_pixels; i += stride) {
        atomicAdd(&hist[pixels[i]], 1U);
    }
}

GpuTiming compute_histogram_gpu_naive(const uint8_t* pixels, size_t num_pixels, uint32_t hist[256]) {
    GpuTiming timing{};

    uint8_t* d_pixels = nullptr;
    uint32_t* d_hist = nullptr;

    const size_t pixels_bytes = num_pixels * sizeof(uint8_t);
    const size_t hist_bytes = 256 * sizeof(uint32_t);

    CUDA_CHECK(cudaMalloc(&d_pixels, pixels_bytes));
    CUDA_CHECK(cudaMalloc(&d_hist, hist_bytes));
    CUDA_CHECK(cudaMemset(d_hist, 0, hist_bytes));

    cudaEvent_t start_h2d, stop_h2d;
    cudaEvent_t start_kernel, stop_kernel;
    cudaEvent_t start_d2h, stop_d2h;

    CUDA_CHECK(cudaEventCreate(&start_h2d));
    CUDA_CHECK(cudaEventCreate(&stop_h2d));
    CUDA_CHECK(cudaEventCreate(&start_kernel));
    CUDA_CHECK(cudaEventCreate(&stop_kernel));
    CUDA_CHECK(cudaEventCreate(&start_d2h));
    CUDA_CHECK(cudaEventCreate(&stop_d2h));

    // 1. Host-to-Device transfer
    CUDA_CHECK(cudaEventRecord(start_h2d));
    CUDA_CHECK(cudaMemcpy(d_pixels, pixels, pixels_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(stop_h2d));
    CUDA_CHECK(cudaEventSynchronize(stop_h2d));
    CUDA_CHECK(cudaEventElapsedTime(&timing.h2d_ms, start_h2d, stop_h2d));

    // 2. Kernel launch configuration (256 threads/block; grid sized to saturate SMs)
    const int threads_per_block = 256;
    int max_blocks = static_cast<int>((num_pixels + threads_per_block - 1) / threads_per_block);
    int num_blocks = (max_blocks > 4096) ? 4096 : max_blocks;

    CUDA_CHECK(cudaEventRecord(start_kernel));
    histogram_naive_kernel<<<num_blocks, threads_per_block>>>(d_pixels, num_pixels, d_hist);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop_kernel));
    CUDA_CHECK(cudaEventSynchronize(stop_kernel));
    CUDA_CHECK(cudaEventElapsedTime(&timing.kernel_ms, start_kernel, stop_kernel));

    // 3. Device-to-Host transfer
    CUDA_CHECK(cudaEventRecord(start_d2h));
    CUDA_CHECK(cudaMemcpy(hist, d_hist, hist_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(stop_d2h));
    CUDA_CHECK(cudaEventSynchronize(stop_d2h));
    CUDA_CHECK(cudaEventElapsedTime(&timing.d2h_ms, start_d2h, stop_d2h));

    CUDA_CHECK(cudaEventDestroy(start_h2d));
    CUDA_CHECK(cudaEventDestroy(stop_h2d));
    CUDA_CHECK(cudaEventDestroy(start_kernel));
    CUDA_CHECK(cudaEventDestroy(stop_kernel));
    CUDA_CHECK(cudaEventDestroy(start_d2h));
    CUDA_CHECK(cudaEventDestroy(stop_d2h));

    CUDA_CHECK(cudaFree(d_pixels));
    CUDA_CHECK(cudaFree(d_hist));

    return timing;
}