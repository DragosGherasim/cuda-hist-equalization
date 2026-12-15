#include "hist.hpp"

#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

GrayImage load_pgm(const std::string& filepath) {
    std::ifstream file(filepath, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open file: " + filepath);
    }

    std::string magic;
    file >> magic;
    if (magic != "P5") {
        throw std::runtime_error("Invalid format (binary PGM P5 required): " + filepath);
    }

    // Skip optional header comments (# ...)
    char ch;
    file >> std::ws;
    while (file.peek() == '#') {
        file.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
        file >> std::ws;
    }

    int width = 0, height = 0, max_val = 0;
    file >> width >> height >> max_val;
    if (max_val != 255) {
        throw std::runtime_error("Image must be 8-bit grayscale (max_val = 255).");
    }

    // Consume the single whitespace character preceding the binary pixel block
    file.get(ch);

    GrayImage img;
    img.width = width;
    img.height = height;
    img.pixels.resize(static_cast<size_t>(width) * height);

    file.read(reinterpret_cast<char*>(img.pixels.data()), img.pixels.size());
    if (!file) {
        throw std::runtime_error("Error reading pixel data from: " + filepath);
    }

    return img;
}

void save_pgm(const std::string& filepath, const GrayImage& img) {
    std::ofstream file(filepath, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot save file: " + filepath);
    }
    file << "P5\n" << img.width << " " << img.height << "\n255\n";
    file.write(reinterpret_cast<const char*>(img.pixels.data()), img.pixels.size());
}

void compute_histogram_cpu(const uint8_t* pixels, size_t num_pixels, uint32_t hist[256]) {
    for (int i = 0; i < 256; ++i) {
        hist[i] = 0;
    }

    for (size_t i = 0; i < num_pixels; ++i) {
        hist[pixels[i]]++;
    }
}

GrayImage apply_equalization(const GrayImage& img, const uint32_t hist[256]) {
    size_t total_pixels = img.pixels.size();
    uint32_t cdf[256] = {0};
    cdf[0] = hist[0];
    uint32_t cdf_min = (hist[0] > 0) ? hist[0] : 0;

    for (int i = 1; i < 256; ++i) {
        cdf[i] = cdf[i - 1] + hist[i];
        if (cdf_min == 0 && hist[i] > 0) {
            cdf_min = cdf[i];
        }
    }

    // Build Look-Up Table (LUT) to remap pixel intensities [0..255]
    uint8_t lut[256] = {0};
    double denom = static_cast<double>(total_pixels - cdf_min);
    if (denom > 0.0) {
        for (int i = 0; i < 256; ++i) {
            double val = ((cdf[i] - cdf_min) / denom) * 255.0;
            lut[i] = static_cast<uint8_t>(val + 0.5);
        }
    }

    GrayImage out;
    out.width = img.width;
    out.height = img.height;
    out.pixels.resize(total_pixels);
    for (size_t i = 0; i < total_pixels; ++i) {
        out.pixels[i] = lut[img.pixels[i]];
    }
    return out;
}

#ifdef CPU_STANDALONE
int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <input.pgm> [output_eq.pgm]\n";
        return 1;
    }

    GrayImage img = load_pgm(argv[1]);
    uint32_t hist[256];

    auto start = std::chrono::high_resolution_clock::now();
    compute_histogram_cpu(img.pixels.data(), img.pixels.size(), hist);
    auto end = std::chrono::high_resolution_clock::now();

    double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "Resolution: " << img.width << "x" << img.height
              << " | CPU Time: " << elapsed_ms << " ms\n";

    if (argc >= 3) {
        GrayImage eq = apply_equalization(img, hist);
        save_pgm(argv[2], eq);
        std::cout << "Equalized image saved to: " << argv[2] << "\n";
    }

    return 0;
}
#endif