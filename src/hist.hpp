#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct GrayImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> pixels;
};

struct GpuTiming {
    float h2d_ms = 0.0f;     // Host-to-Device memory transfer time
    float kernel_ms = 0.0f;  // CUDA kernel execution time
    float d2h_ms = 0.0f;     // Device-to-Host memory transfer time
};

// Binary PGM (P5) image I/O
GrayImage load_pgm(const std::string& filepath);
void save_pgm(const std::string& filepath, const GrayImage& img);

// Single-threaded CPU baseline implementation
void compute_histogram_cpu(const uint8_t* pixels, size_t num_pixels, uint32_t hist[256]);

// Contrast enhancement via Histogram Equalization (useful for visual verification)
GrayImage apply_equalization(const GrayImage& img, const uint32_t hist[256]);

// GPU implementations (defined in gpu_naive.cu and gpu_opt.cu)
GpuTiming compute_histogram_gpu_naive(const uint8_t* pixels, size_t num_pixels, uint32_t hist[256]);
GpuTiming compute_histogram_gpu_opt(const uint8_t* pixels, size_t num_pixels, uint32_t hist[256]);