// PDNSim - GPU Accelerated Power Distribution Network Simulator
// GPU Iterative Solver Interface

#ifndef PDNSIM_GPU_SOLVER_H_
#define PDNSIM_GPU_SOLVER_H_

#include "gpu_utils.h"
#include "gpu_gmat.h"
#include <vector>

namespace pdnsim {

// Iterative solver type
enum class IterativeSolverType {
  CONJUGATE_GRADIENT,  // CG - for symmetric positive-definite matrices
  BICGSTAB,            // BiCGSTAB - for general matrices
  GMRES                // GMRES - for general matrices
};

// Forward declaration of implementation class (Pimpl idiom)
class GPUSparseSolverImpl;

// GPU Sparse Matrix Solver using cuSPARSE
class GPUSparseSolver {
public:
  GPUSparseSolver();
  ~GPUSparseSolver();

  // Main solve interface: Solve GV = J
  bool Solve(const CSRMatrix& G,              // Conductance matrix (CSR format)
             const std::vector<double>& J,    // Current vector (RHS)
             std::vector<double>& V,          // Voltage vector (solution)
             int n,                            // Matrix dimension
             float tolerance = 1e-6f,
             int max_iterations = 500);

  // Set solver type
  void SetSolverType(IterativeSolverType type);

  // Preconditioner control
  void UsePreconditioner(bool enable);

  // Mixed precision control
  void UseMixedPrecision(bool enable);

  // Statistics
  int GetIterationCount() const;
  double GetFinalResidual() const;
  float GetSolveTime() const;

  // Diagnostics
  void PrintStatistics() const;

private:
  // Pimpl pointer to hide CUDA-specific types
  GPUSparseSolverImpl* pimpl;
};

// GPU Direct Solver using cuSOLVER
// Uses sparse LU factorization for direct solve (works with MNA matrices)
class GPUDirectSolver {
public:
  GPUDirectSolver();
  ~GPUDirectSolver();

  // Main solve interface: Solve GV = J
  bool Solve(const CSRMatrix& G,              // Conductance matrix (CSR format)
             const std::vector<double>& J,    // Current vector (RHS)
             std::vector<double>& V,          // Voltage vector (solution)
             int n,                            // Matrix dimension
             int nnz);                         // Number of non-zeros

  // Statistics
  double GetSolveTime() const;
  void PrintStatistics() const;

private:
  // Pimpl pointer to hide CUDA-specific types
  class GPUDirectSolverImpl;
  GPUDirectSolverImpl* pimpl;
};

}  // namespace pdnsim

#endif  // PDNSIM_GPU_SOLVER_H_
