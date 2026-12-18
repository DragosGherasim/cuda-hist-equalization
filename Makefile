NVCC = nvcc
CXX = g++
HOST_CXX = g++-13
ARCH = -arch=sm_75

NVCC_FLAGS = -O3 $(ARCH) -std=c++17 -ccbin $(HOST_CXX)
CXX_FLAGS = -O3 -std=c++17 -Wall

TARGET = hist_bench
SRCS = src/main.cu src/cpu_hist.cpp src/gpu_naive.cu

all: $(TARGET)

$(TARGET): $(SRCS) src/hist.hpp
	$(NVCC) $(NVCC_FLAGS) $(SRCS) -o $(TARGET)

cpu_only: src/cpu_hist.cpp src/hist.hpp
	$(CXX) $(CXX_FLAGS) src/cpu_hist.cpp -DCPU_STANDALONE -o hist_cpu

clean:
	rm -f $(TARGET) hist_cpu