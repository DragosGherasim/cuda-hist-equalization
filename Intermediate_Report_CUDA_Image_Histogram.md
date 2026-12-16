# CUDA Acceleration of Image Histogram Calculation for Contrast Enhancement

**PGPU Intermediate Report**  
**Team:** [Student 1 name] and Dragoș [surname]  
**Course:** GPU Programming (PGPU)  
**Date:** [submission date]

> **Draft status:** Replace every bracketed field with measured or verified information before submission. No experimental values have been assumed. The intermediate submission covers the CPU baseline and naïve CUDA implementation; shared-memory privatization belongs in the final report.

## a. Problem

Contrast enhancement helps make details in poorly contrasted images easier to see. Histogram equalization is a standard image-processing method: it measures how often each intensity value occurs, builds a cumulative distribution from that histogram, and uses the distribution to remap pixel intensities. This report studies the histogram calculation stage for grayscale images with 8-bit intensities (0–255). The resulting histogram has 256 bins and is an input to the later equalization stage.

For an image with \(N = W \times H\) pixels and a fixed number of bins \(B=256\), a single-threaded CPU histogram takes \(O(N+B)\) time and \(O(B)\) additional storage. Each pixel contributes one increment to a bin. The scan is parallel across pixels, but updates can target the same bin, so concurrent implementations must handle collisions correctly.

This component is suitable for GPU acceleration because large images expose many independent pixel reads and updates. A GPU can process many pixels concurrently, especially when the image is large enough to offset kernel launch and host-device transfer costs. The actual speedup depends on image size, pixel distribution, atomic contention, memory bandwidth, and transfer overhead; it must be measured rather than assumed.

Histogram-based contrast adjustment is used in image editing and computer vision workflows. Examples include photo-editing software, camera image-processing pipelines, medical-image visualization, and image enhancement stages in machine-vision systems. **Add verified, named commercial examples and citations here** (for example, specific product documentation describing histogram/equalization functionality). Avoid claiming a named product uses this exact CUDA implementation unless its documentation confirms that fact.

## b. Method

### b.1. Naïve / initial approach

The CPU baseline scans the grayscale image once. For every pixel, it increments the corresponding one of 256 histogram counters. The CPU implementation is single-threaded and provides the reference output and runtime.

In the naïve CUDA implementation, threads read pixels from device global memory and update a single 256-bin global histogram with `atomicAdd`. Each thread handles one pixel or a small fixed number of pixels according to the final kernel design. Atomic operations preserve correctness when multiple threads update the same bin, but they serialize conflicting updates. Images with many pixels concentrated in a small range of intensities may therefore experience substantial contention.

The input image is copied from host memory to device memory, the histogram is initialized, the kernel is launched, and the 256-bin result is copied back. Record separately the end-to-end time and the transfer/kernel timings so the transfer fraction can be computed. The final implementation details to fill in are: **[threads per block]**, **[pixels processed per thread]**, **[grid sizing rule]**, and **[histogram counter type]**.

The shared-memory privatized histogram is planned as an optimization for the final report and is not evaluated in this intermediate report. In that version each block builds a local histogram before contributing its bins to the global result.

## c. Experimental results

### c.1. Hardware and software

Complete this table from the machine actually used for the reported runs. If different machines were used, list each and identify which results came from which machine.

| Item | Experimental setup |
|---|---|
| CPU model | [manufacturer and exact model] |
| GPU model | [exact NVIDIA model] |
| GPU compute capability | [value from device query] |
| CPU RAM / GPU memory | [capacity] / [capacity] |
| Operating system | [distribution/version] |
| CUDA Toolkit / `nvcc` | [version] |
| NVIDIA driver | [version] |
| Compiler and flags | [compiler, version, flags] |
| Profiling tool | [Nsight Systems / Nsight Compute and version] |

### c.2. Dataset

The experiment uses **[dataset name/source]**, consisting of **[grayscale or color]** images. For color images, state how they were converted to grayscale and whether conversion time is included in the benchmark. Report the image dimensions, number of images, file format, and total pixels. Include the dataset URL and access date, or state that synthetic images were generated and describe the generation method and intensity distributions.

Use the same image data for CPU and CUDA comparisons. To measure scalability, test multiple input sizes, for example **[list dimensions or pixel counts]**. State whether image decoding, grayscale conversion, allocation, initialization, and output validation are included in each timing. The histogram must be checked against the CPU result for every test case.

### c.3. Scalability

Plot runtime against total input pixels for the single-threaded CPU implementation and naïve CUDA implementation. Use the same input cases and timing convention for both. Include repeated runs and report the median or mean with a measure of variation. If showing speedup, define it as `CPU runtime / CUDA end-to-end runtime` and label the axis clearly.

**Figure 1. Runtime versus image size**  
[Insert graph here: CPU baseline and naïve CUDA end-to-end runtime. Include units, legend, input sizes, and error bars if available.]

| Image dimensions | Pixels | CPU runtime (ms) | CUDA H2D (ms) | CUDA kernel (ms) | CUDA D2H (ms) | CUDA end-to-end (ms) | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| [W × H] | [N] | [measured] | [measured] | [measured] | [measured] | [measured] | [CPU / CUDA] |
| [W × H] | [N] | [measured] | [measured] | [measured] | [measured] | [measured] | [CPU / CUDA] |
| [W × H] | [N] | [measured] | [measured] | [measured] | [measured] | [measured] | [CPU / CUDA] |

### c.4. Results analysis

#### c.4.1. Fraction of end-to-end runtime spent transferring data

For each CUDA implementation and input size, calculate the transfer fraction as

\[
 f_{transfer} = \frac{t_{H2D}+t_{D2H}}{t_{end-to-end}} \times 100\%.
\]

For the naïve implementation, the input image is transferred to the GPU and the small 256-bin histogram is returned. Insert measured values below. Define whether allocation, initialization, and synchronization are included in end-to-end time, and ensure the timing intervals do not overlap or double-count work.

| Image size | H2D + D2H (ms) | End-to-end (ms) | Transfer fraction |
|---|---:|---:|---:|
| [N pixels] | [measured] | [measured] | [calculated]% |
| [N pixels] | [measured] | [measured] | [calculated]% |

#### c.4.2. Ideal acceleration estimate and comparison

An idealized upper bound based only on concurrency can be estimated as \(S_{ideal} \approx \min(T, C_{eff})\), where \(T\) is the number of independent pixel-processing threads available in the workload and \(C_{eff}\) is the number of effective processing contexts supported concurrently by the GPU. Use the GPU’s verified hardware properties and the achieved kernel launch configuration to explain how \(C_{eff}\) was estimated. This is a simplified bound: histogram atomics, memory bandwidth, scheduling, instruction cost, and transfers reduce real speedup.

For each image size, compare the measured end-to-end speedup with this estimate. The image provides at most \(N\) pixel updates, while the histogram has only 256 counters, so atomic contention can limit scaling even when many threads are available. The final discussion should quantify the gap and identify whether transfers, atomic contention, or another measured factor is the main limitation.

**Measured GPU facts:** [number of SMs] SMs; [maximum resident warps/threads per SM]; [block size]; [number of blocks]; [estimated effective processing contexts and method].  
**Comparison:** [measured best speedup] versus [idealized estimate], with explanation based on profiler/timing evidence.

## References

1. [Course homework announcement / course platform link], accessed [date].
2. [Dataset source and URL], accessed [date].
3. [Official CUDA documentation for atomic operations / histogram implementation], [URL and access date].
4. [Verified product/application documentation supporting the real-world examples], [URLs and access dates].
