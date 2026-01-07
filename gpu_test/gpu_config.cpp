// PDNSim - GPU Accelerated Power Distribution Network Simulator
// GPU Configuration Implementation

#include "gpu_config.h"
#include "gpu_utils.h"
#include <cstdlib>
#include <cstring>
#include <iostream>

namespace pdnsim {

GpuConfig& GpuConfig::GetInstance() {
  static GpuConfig instance;
  return instance;
}

GpuConfig::GpuConfig()
    : use_gpu_(false),
      solver_type_(SolverType::AUTO),
      gpu_device_id_(DEFAULT_GPU_DEVICE),
      tolerance_(DEFAULT_TOLERANCE),
      max_iterations_(DEFAULT_MAX_ITERATIONS),
      mixed_precision_(DEFAULT_MIXED_PRECISION),
      enable_validation_(DEFAULT_VALIDATION),
      gpu_available_(false) {
  // Check GPU availability
  gpu_available_ = CudaUtils::IsDeviceAvailable();

  // Load configuration from environment
  LoadFromEnv();
}

void GpuConfig::LoadFromEnv() {
  // Check PDNSIM_USE_GPU environment variable
  const char* use_gpu_str = std::getenv("PDNSIM_USE_GPU");
  if (use_gpu_str != nullptr) {
    if (std::strcmp(use_gpu_str, "1") == 0 ||
        std::strcmp(use_gpu_str, "true") == 0 ||
        std::strcmp(use_gpu_str, "TRUE") == 0 ||
        std::strcmp(use_gpu_str, "yes") == 0) {
      use_gpu_ = true;
    } else if (std::strcmp(use_gpu_str, "0") == 0 ||
               std::strcmp(use_gpu_str, "false") == 0 ||
               std::strcmp(use_gpu_str, "FALSE") == 0 ||
               std::strcmp(use_gpu_str, "no") == 0) {
      use_gpu_ = false;
    }
  }

  // Check PDNSIM_SOLVER_TYPE environment variable
  const char* solver_str = std::getenv("PDNSIM_SOLVER_TYPE");
  if (solver_str != nullptr) {
    solver_type_ = StringToSolverType(solver_str);
  }

  // Check PDNSIM_GPU_DEVICE environment variable
  const char* device_str = std::getenv("PDNSIM_GPU_DEVICE");
  if (device_str != nullptr) {
    gpu_device_id_ = std::atoi(device_str);
  }

  // Check PDNSIM_TOLERANCE environment variable
  const char* tol_str = std::getenv("PDNSIM_TOLERANCE");
  if (tol_str != nullptr) {
    tolerance_ = static_cast<float>(std::atof(tol_str));
  }

  // Check PDNSIM_MAX_ITERATIONS environment variable
  const char* iters_str = std::getenv("PDNSIM_MAX_ITERATIONS");
  if (iters_str != nullptr) {
    max_iterations_ = std::atoi(iters_str);
  }

  // Check PDNSIM_MIXED_PRECISION environment variable
  const char* mixed_str = std::getenv("PDNSIM_MIXED_PRECISION");
  if (mixed_str != nullptr) {
    if (std::strcmp(mixed_str, "1") == 0 ||
        std::strcmp(mixed_str, "true") == 0) {
      mixed_precision_ = true;
    } else if (std::strcmp(mixed_str, "0") == 0 ||
               std::strcmp(mixed_str, "false") == 0) {
      mixed_precision_ = false;
    }
  }

  // Check PDNSIM_VALIDATE_GPU environment variable
  const char* validate_str = std::getenv("PDNSIM_VALIDATE_GPU");
  if (validate_str != nullptr) {
    if (std::strcmp(validate_str, "1") == 0 ||
        std::strcmp(validate_str, "true") == 0) {
      enable_validation_ = true;
    } else if (std::strcmp(validate_str, "0") == 0 ||
               std::strcmp(validate_str, "false") == 0) {
      enable_validation_ = false;
    }
  }

  // If GPU is requested but not available, print warning
  if (use_gpu_ && !gpu_available_) {
    std::cerr << "WARNING: GPU requested but no CUDA device available. "
              << "Falling back to CPU." << std::endl;
    use_gpu_ = false;
  }

  // Default to AUTO solver if GPU is available
  if (solver_type_ == SolverType::AUTO && gpu_available_) {
    // AUTO mode will select based on problem size at runtime
  }
}

const char* GpuConfig::SolverTypeToString(SolverType type) const {
  switch (type) {
    case SolverType::CPU_SUPERLU:
      return "cpu";
    case SolverType::GPU_CUSPARSE_ITERATIVE:
      return "gpu";
    case SolverType::AUTO:
      return "auto";
    default:
      return "unknown";
  }
}

SolverType GpuConfig::StringToSolverType(const char* str) const {
  if (str == nullptr) {
    return SolverType::AUTO;
  }

  if (std::strcmp(str, "cpu") == 0 ||
      std::strcmp(str, "CPU") == 0 ||
      std::strcmp(str, "superlu") == 0) {
    return SolverType::CPU_SUPERLU;
  }

  if (std::strcmp(str, "gpu") == 0 ||
      std::strcmp(str, "GPU") == 0 ||
      std::strcmp(str, "cuda") == 0 ||
      std::strcmp(str, "cusparse") == 0) {
    return SolverType::GPU_CUSPARSE_ITERATIVE;
  }

  if (std::strcmp(str, "auto") == 0 ||
      std::strcmp(str, "AUTO") == 0) {
    return SolverType::AUTO;
  }

  // Default to AUTO for unrecognized values
  return SolverType::AUTO;
}

bool GpuConfig::IsGpuAvailable() const {
  return gpu_available_;
}

void GpuConfig::PrintConfig() const {
  std::cout << "=== PDNSim GPU Configuration ===" << std::endl;
  std::cout << "GPU Available: " << (gpu_available_ ? "Yes" : "No") << std::endl;
  std::cout << "Use GPU: " << (use_gpu_ ? "Yes" : "No") << std::endl;
  std::cout << "Solver Type: " << SolverTypeToString(solver_type_) << std::endl;

  if (use_gpu_ || solver_type_ == SolverType::AUTO) {
    std::cout << "GPU Device ID: " << gpu_device_id_ << std::endl;

    if (gpu_available_) {
      CudaUtils::PrintDeviceInfo(gpu_device_id_);
      size_t free_mem = CudaUtils::GetFreeMemory();
      size_t total_mem = CudaUtils::GetTotalMemory();
      std::cout << "GPU Memory: " << (free_mem / (1024 * 1024)) << " MB free / "
                << (total_mem / (1024 * 1024)) << " MB total" << std::endl;
    }
  }

  std::cout << "Tolerance: " << tolerance_ << std::endl;
  std::cout << "Max Iterations: " << max_iterations_ << std::endl;
  std::cout << "Mixed Precision: " << (mixed_precision_ ? "Yes" : "No") << std::endl;
  std::cout << "Enable Validation: " << (enable_validation_ ? "Yes" : "No") << std::endl;
  std::cout << "===============================" << std::endl;
}

}  // namespace pdnsim
