# Image Histogram Calculation for Contrast Enhancement (CUDA)

## Overview
This project explores GPU acceleration for **image histogram calculation**, a core algorithmic step in **Histogram Equalization** used for contrast enhancement in digital image processing and computer vision. Because computing pixel intensity distributions (`0–255`) across ultra-high-resolution images is memory-intensive and embarrassingly parallel across image regions, offloading the computation to a GPU significantly reduces execution time compared to sequential CPU processing.

## Implementations
To evaluate scalability and memory-access efficiency, three versions are implemented and benchmarked across varying image resolutions:

1. **CPU Baseline (Single-Threaded):** Sequential C/C++ implementation iterating through all pixels to accumulate intensity frequencies.
2. **GPU Naive:** Each CUDA thread processes pixels directly from global memory and updates a single shared global histogram using `atomicAdd`, suffering from heavy atomic contention.
3. **GPU Optimized (Shared Memory Privatization):** Each thread block computes a local, private histogram in fast on-chip `__shared__` memory to minimize atomic collisions, merging block results into global memory only once per block.

## Performance Analysis
Execution time, host-to-device data transfer overhead, and scalability are measured using CUDA Events and profiled with **NVIDIA Nsight Compute** to analyze memory throughput and atomic contention bottlenecks.