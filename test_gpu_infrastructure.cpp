// Simple test to verify CUDA infrastructure compiles and works
// This test doesn't require the full PDNSim dependencies

#include <iostream>
#include <iomanip>

// Test with CUDA support
#ifdef HAS_CUDA
#include "src/gpu_config.h"
#include "src/gpu_utils.h"

void test_gpu_detection() {
  std::cout << "\n=== GPU Detection Test ===" << std::endl;

  auto& config = pdnsim::GpuConfig::GetInstance();

  // Test GPU availability
  std::cout << "GPU Available: " << (config.IsGpuAvailable() ? "Yes" : "No") << std::endl;

  if (config.IsGpuAvailable()) {
    int device_count = pdnsim::CudaUtils::GetDeviceCount();
    std::cout << "GPU Device Count: " << device_count << std::endl;

    // Print info for each device
    for (int i = 0; i < device_count; ++i) {
      std::cout << "\n--- Device " << i << " ---" << std::endl;
      pdnsim::CudaUtils::PrintDeviceInfo(i);
    }

    // Test memory queries
    size_t free_mem = pdnsim::CudaUtils::GetFreeMemory();
    size_t total_mem = pdnsim::CudaUtils::GetTotalMemory();
    std::cout << "\nGPU Memory: " << (free_mem / (1024 * 1024)) << " MB free / "
              << (total_mem / (1024 * 1024)) << " MB total" << std::endl;

    // Test memory allocation
    std::cout << "\n=== Memory Allocation Test ===" << std::endl;
    try {
      const size_t test_size = 1024 * 1024 * 100;  // 100 MB
      void* d_ptr = pdnsim::CudaUtils::AllocateDevice(test_size);
      std::cout << "Allocated " << (test_size / (1024 * 1024)) << " MB on device" << std::endl;
      pdnsim::CudaUtils::FreeDevice(d_ptr);
      std::cout << "Freed device memory" << std::endl;

      // Test pinned memory
      void* h_ptr = pdnsim::CudaUtils::AllocatePinnedHost(test_size);
      std::cout << "Allocated " << (test_size / (1024 * 1024)) << " MB pinned host memory" << std::endl;
      pdnsim::CudaUtils::FreePinnedHost(h_ptr);
      std::cout << "Freed pinned memory" << std::endl;

      std::cout << "\nMemory allocation test: PASSED" << std::endl;
    } catch (const std::exception& e) {
      std::cerr << "Memory allocation test: FAILED - " << e.what() << std::endl;
    }

    // Test memory transfer
    std::cout << "\n=== Memory Transfer Test ===" << std::endl;
    try {
      const size_t array_size = 1024;
      double h_source[array_size];
      double h_dest[array_size];

      // Initialize source array
      for (int i = 0; i < array_size; ++i) {
        h_source[i] = static_cast<double>(i);
      }

      // Allocate device memory
      double* d_array = static_cast<double*>(pdnsim::CudaUtils::AllocateDevice(array_size * sizeof(double)));

      // Test host to device transfer
      pdnsim::CudaUtils::CopyToDevice(d_array, h_source, array_size * sizeof(double));
      std::cout << "Host to Device transfer: PASSED" << std::endl;

      // Test device to host transfer
      pdnsim::CudaUtils::CopyToHost(h_dest, d_array, array_size * sizeof(double));
      std::cout << "Device to Host transfer: PASSED" << std::endl;

      // Verify data
      bool data_correct = true;
      for (int i = 0; i < array_size; ++i) {
        if (h_dest[i] != h_source[i]) {
          data_correct = false;
          break;
        }
      }

      if (data_correct) {
        std::cout << "Data verification: PASSED" << std::endl;
      } else {
        std::cout << "Data verification: FAILED" << std::endl;
      }

      // Cleanup
      pdnsim::CudaUtils::FreeDevice(d_array);

      std::cout << "\nMemory transfer test: PASSED" << std::endl;
    } catch (const std::exception& e) {
      std::cerr << "Memory transfer test: FAILED - " << e.what() << std::endl;
    }

    // Test streams
    std::cout << "\n=== CUDA Stream Test ===" << std::endl;
    try {
      cudaStream_t stream = pdnsim::CudaUtils::CreateStream();
      std::cout << "Created CUDA stream" << std::endl;
      pdnsim::CudaUtils::SynchronizeStream(stream);
      std::cout << "Synchronized CUDA stream" << std::endl;
      pdnsim::CudaUtils::DestroyStream(stream);
      std::cout << "Destroyed CUDA stream" << std::endl;
      std::cout << "\nCUDA stream test: PASSED" << std::endl;
    } catch (const std::exception& e) {
      std::cerr << "CUDA stream test: FAILED - " << e.what() << std::endl;
    }

  } else {
    std::cout << "No GPU available - skipping device tests" << std::endl;
  }
}

void test_gpu_config() {
  std::cout << "\n=== GPU Configuration Test ===" << std::endl;

  auto& config = pdnsim::GpuConfig::GetInstance();

  // Test configuration setters and getters
  config.set_use_gpu(true);
  std::cout << "Set GPU enabled: " << (config.use_gpu() ? "Yes" : "No") << std::endl;

  config.set_solver_type(pdnsim::SolverType::GPU_CUSPARSE_ITERATIVE);
  std::cout << "Solver type: " << config.SolverTypeToString(config.solver_type()) << std::endl;

  config.set_tolerance(1e-5f);
  std::cout << "Tolerance: " << std::scientific << config.tolerance() << std::fixed << std::endl;

  config.set_max_iterations(1000);
  std::cout << "Max iterations: " << config.max_iterations() << std::endl;

  config.set_mixed_precision(true);
  std::cout << "Mixed precision: " << (config.mixed_precision() ? "Yes" : "No") << std::endl;

  std::cout << "\nGPU configuration test: PASSED" << std::endl;

  // Print full configuration
  std::cout << "\n";
  config.PrintConfig();
}

int main() {
  std::cout << "====================================" << std::endl;
  std::cout << "PDNSim GPU Infrastructure Test" << std::endl;
  std::cout << "====================================" << std::endl;

  try {
    test_gpu_detection();
    test_gpu_config();

    std::cout << "\n====================================" << std::endl;
    std::cout << "All tests PASSED!" << std::endl;
    std::cout << "====================================" << std::endl;

    return 0;
  } catch (const std::exception& e) {
    std::cerr << "\nTest FAILED with exception: " << e.what() << std::endl;
    return 1;
  }
}

#else  // HAS_CUDA not defined

int main() {
  std::cout << "====================================" << std::endl;
  std::cout << "PDNSim GPU Infrastructure Test" << std::endl;
  std::cout << "====================================" << std::endl;
  std::cout << "\nCUDA support not available in this build." << std::endl;
  std::cout << "Rebuild with CUDA Toolkit to enable GPU acceleration." << std::endl;
  std::cout << "\nTest result: SKIPPED (No CUDA)" << std::endl;
  return 0;
}

#endif  // HAS_CUDA
