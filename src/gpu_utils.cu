// PDNSim - GPU Accelerated Power Distribution Network Simulator
// CUDA Utility Functions Implementation

// Note: This is a .cu file that will be compiled with NVCC
// The actual CUDA implementations can be added here as needed

#include "gpu_utils.h"

namespace pdnsim {

// CUDA kernels can be defined here when needed
// For now, this file serves as a placeholder for future CUDA kernel implementations

// Example: Simple kernel to initialize an array (can be used later)
__global__ void initialize_array_kernel(double* arr, int size, double value) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    arr[idx] = value;
  }
}

// Host wrapper for initialization kernel
void InitializeDeviceArray(double* d_arr, int size, double value) {
  const int threads_per_block = 256;
  const int blocks = (size + threads_per_block - 1) / threads_per_block;

  initialize_array_kernel<<<blocks, threads_per_block>>>(d_arr, size, value);
  CUDA_CHECK_LAST_ERROR();
}

// Helper to zero out device memory
void CudaUtils::MemsetZero(void* d_ptr, size_t bytes) {
  CUDA_CHECK(cudaMemset(d_ptr, 0, bytes));
}

}  // namespace pdnsim
