#include "hist.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>

static bool verify_histogram(const uint32_t expected[256], const uint32_t actual[256]) {
    for (int i = 0; i < 256; ++i) {
        if (expected[i] != actual[i]) {
            std::cerr << "Mismatch at bin " << i << ": CPU=" << expected[i]
                      << ", GPU=" << actual[i] << "\n";
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <input.pgm> [--csv] [output_eq.pgm]\n";
        return 1;
    }

    std::string input_path = argv[1];
    bool csv_mode = false;
    std::string output_eq_path;

    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--csv") == 0) {
            csv_mode = true;
        } else {
            output_eq_path = argv[i];
        }
    }

    GrayImage img = load_pgm(input_path);
    const size_t num_pixels = img.pixels.size();

    uint32_t hist_cpu[256] = {0};
    uint32_t hist_gpu_naive[256] = {0};

    // 1. Single-threaded CPU baseline
    auto cpu_start = std::chrono::high_resolution_clock::now();
    compute_histogram_cpu(img.pixels.data(), num_pixels, hist_cpu);
    auto cpu_end = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();

    // 2. CUDA context warm-up run (not timed)
    compute_histogram_gpu_naive(img.pixels.data(), num_pixels, hist_gpu_naive);

    // 3. Timed GPU Naive execution
    GpuTiming naive_t = compute_histogram_gpu_naive(img.pixels.data(), num_pixels, hist_gpu_naive);
    bool naive_ok = verify_histogram(hist_cpu, hist_gpu_naive);

    double naive_transfer_ms = static_cast<double>(naive_t.h2d_ms) + naive_t.d2h_ms;
    double naive_total_ms = naive_transfer_ms + naive_t.kernel_ms;
    double transfer_fraction = (naive_total_ms > 0.0) ? (naive_transfer_ms / naive_total_ms) * 100.0 : 0.0;
    double speedup_e2e = (naive_total_ms > 0.0) ? (cpu_ms / naive_total_ms) : 0.0;
    double speedup_kernel = (naive_t.kernel_ms > 0.0) ? (cpu_ms / naive_t.kernel_ms) : 0.0;

    if (csv_mode) {
        // Format: width,height,pixels,cpu_ms,h2d_ms,kernel_ms,d2h_ms,gpu_total_ms,transfer_pct,speedup_e2e,speedup_kernel,valid
        std::printf("%d,%d,%zu,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f,%.2f,%d\n",
                    img.width, img.height, num_pixels,
                    cpu_ms, naive_t.h2d_ms, naive_t.kernel_ms, naive_t.d2h_ms,
                    naive_total_ms, transfer_fraction, speedup_e2e, speedup_kernel,
                    naive_ok ? 1 : 0);
    } else {
        std::printf("Resolution: %dx%d (%zu pixels)\n", img.width, img.height, num_pixels);
        std::printf("  [CPU]       Time: %.4f ms\n", cpu_ms);
        std::printf("  [GPU Naive] H2D: %.4f ms | Kernel: %.4f ms | D2H: %.4f ms | Total: %.4f ms\n",
                    naive_t.h2d_ms, naive_t.kernel_ms, naive_t.d2h_ms, naive_total_ms);
        std::printf("  [Metrics]   Transfer Fraction: %.2f%% | Speedup (E2E): %.2fx | Speedup (Kernel): %.2fx | Valid: %s\n",
                    transfer_fraction, speedup_e2e, speedup_kernel, naive_ok ? "PASS" : "FAIL");
    }

    if (!output_eq_path.empty()) {
        GrayImage eq = apply_equalization(img, hist_gpu_naive);
        save_pgm(output_eq_path, eq);
        if (!csv_mode) {
            std::cout << "Equalized image saved to: " << output_eq_path << "\n";
        }
    }

    return naive_ok ? 0 : 1;
}