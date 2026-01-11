// PDNSim - GPU Accelerated Power Distribution Network Simulator
// GPU Configuration Header

#ifndef PDNSIM_GPU_CONFIG_H_
#define PDNSIM_GPU_CONFIG_H_

namespace pdnsim {

// Solver type enumeration
enum class SolverType {
  CPU_SUPERLU,              // Use SuperLU direct solver on CPU
  GPU_CUSPARSE_ITERATIVE,   // Use cuSPARSE iterative solver on GPU
  GPU_CUSOLVER_DIRECT,      // Use cuSOLVER direct solver on GPU
  AUTO                      // Automatically select based on problem size
};

// GPU configuration singleton
class GpuConfig {
public:
  // Get singleton instance
  static GpuConfig& GetInstance();

  // Load configuration from environment variables
  void LoadFromEnv();

  // Configuration getters
  bool use_gpu() const { return use_gpu_; }
  SolverType solver_type() const { return solver_type_; }
  int gpu_device_id() const { return gpu_device_id_; }
  float tolerance() const { return tolerance_; }
  int max_iterations() const { return max_iterations_; }
  bool mixed_precision() const { return mixed_precision_; }
  bool enable_validation() const { return enable_validation_; }

  // Configuration setters
  void set_use_gpu(bool enable) { use_gpu_ = enable; }
  void set_solver_type(SolverType type) { solver_type_ = type; }
  void set_gpu_device_id(int device_id) { gpu_device_id_ = device_id; }
  void set_tolerance(float tol) { tolerance_ = tol; }
  void set_max_iterations(int iters) { max_iterations_ = iters; }
  void set_mixed_precision(bool enable) { mixed_precision_ = enable; }
  void set_enable_validation(bool enable) { enable_validation_ = enable; }

  // Helper methods
  const char* SolverTypeToString(SolverType type) const;
  SolverType StringToSolverType(const char* str) const;
  bool IsGpuAvailable() const;
  void PrintConfig() const;

private:
  // Private constructor for singleton
  GpuConfig();

  // Configuration parameters
  bool use_gpu_;                    // Enable GPU acceleration
  SolverType solver_type_;          // Which solver to use
  int gpu_device_id_;               // GPU device ID (0-based)
  float tolerance_;                 // Convergence tolerance for iterative solver
  int max_iterations_;              // Maximum iterations for iterative solver
  bool mixed_precision_;            // Use FP32 with FP64 refinement
  bool enable_validation_;          // Validate GPU results against CPU
  bool gpu_available_;              // GPU detected and available

  // Default values
  static constexpr int DEFAULT_GPU_DEVICE = 0;
  static constexpr float DEFAULT_TOLERANCE = 1e-6f;
  static constexpr int DEFAULT_MAX_ITERATIONS = 500;
  static constexpr bool DEFAULT_MIXED_PRECISION = true;
  static constexpr bool DEFAULT_VALIDATION = true;
};

}  // namespace pdnsim

#endif  // PDNSIM_GPU_CONFIG_H_
