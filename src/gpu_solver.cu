// PDNSim - GPU Accelerated Power Distribution Network Simulator
// GPU Iterative Solver Implementation

#include "gpu_solver.h"
#include "gpu_config.h"
#include <cuda_runtime.h>
#include <cusparse.h>
#include <iostream>
#include <cmath>
#include <numeric>

namespace pdnsim {

// CUDA kernel for vector operations
__global__ void vector_dot_kernel(
    const double* a,
    const double* b,
    double* partial_dot,
    int n
)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    int lane = threadIdx.x % 32;
    if (lane == 0) {
      partial_dot[blockIdx.x] = 0.0;
    }
    __syncthreads();

    double val = a[idx] * b[idx];

    // Warp-level reduction
    for (int offset = 16; offset > 0; offset /= 2) {
      val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }

    if (lane == 0) {
      atomicAdd((unsigned long long*)&partial_dot[blockIdx.x], __double_as_longlong(val));
    }
  }
}

__global__ void vector_norm_kernel(
    const double* x,
    double* partial_norm,
    int n
)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    int lane = threadIdx.x % 32;
    if (lane == 0) {
      partial_norm[blockIdx.x] = 0.0;
    }
    __syncthreads();

    double val = x[idx] * x[idx];

    // Warp-level reduction
    for (int offset = 16; offset > 0; offset /= 2) {
      val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }

    if (lane == 0) {
      atomicAdd((unsigned long long*)&partial_norm[blockIdx.x], __double_as_longlong(val));
    }
  }
}

__global__ void vector_axpy_kernel(
    double a,
    const double* x,
    double* y,
    int n
)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    y[idx] = a * x[idx] + y[idx];
  }
}

__global__ void vector_copy_kernel(const double* src, double* dst, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    dst[idx] = src[idx];
  }
}

__global__ void vector_scale_kernel(double a, double* x, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    x[idx] = a * x[idx];
  }
}

// Jacobi preconditioner application
__global__ void apply_jacobi_kernel(
    const double* M_inv,
    const double* r,
    double* z,
    int n
)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    z[idx] = M_inv[idx] * r[idx];
  }
}

// =============================================================================
// GPUSparseSolverImpl - Implementation class with CUDA-specific types
// =============================================================================

class GPUSparseSolverImpl {
public:
  // cuSPARSE handles
  cusparseHandle_t m_cusparse_handle;
  cusparseSpMatDescr_t m_matrix_desc;
  cusparseDnVecDescr_t m_x_desc;  // Solution vector (V)
  cusparseDnVecDescr_t m_b_desc;  // RHS vector (J)

  // Device memory
  double* d_G_values;      // G matrix values (device)
  int* d_G_col_indices;   // G matrix column indices (device)
  int* d_G_row_ptr;       // G matrix row pointers (device)

  double* d_x;             // Solution vector (device)
  double* d_b;             // RHS vector (device)

  // Preconditioner (Jacobi - diagonal scaling)
  double* d_M_inv;         // Inverse diagonal of preconditioner

  // Temporary vectors (for iterations)
  double* d_r;             // Residual
  double* d_p;             // Search direction
  double* d_Ap;            // A * p (matrix-vector product)

  // Solver state
  IterativeSolverType m_solver_type;
  bool m_use_preconditioner;
  bool m_mixed_precision;
  int m_max_iterations;
  float m_tolerance;

  // Statistics
  int m_iterations;
  double m_initial_residual;
  double m_residual_norm;
  float m_solve_time_ms;

  GPUSparseSolverImpl()
    : m_cusparse_handle(nullptr),
      m_matrix_desc(nullptr),
      m_x_desc(nullptr),
      m_b_desc(nullptr),
      d_G_values(nullptr),
      d_G_col_indices(nullptr),
      d_G_row_ptr(nullptr),
      d_x(nullptr),
      d_b(nullptr),
      d_M_inv(nullptr),
      d_r(nullptr),
      d_p(nullptr),
      d_Ap(nullptr),
      m_solver_type(IterativeSolverType::CONJUGATE_GRADIENT),
      m_use_preconditioner(true),
      m_mixed_precision(true),
      m_max_iterations(500),
      m_tolerance(1e-6f),
      m_iterations(0),
      m_initial_residual(0.0),
      m_residual_norm(0.0),
      m_solve_time_ms(0.0f)
  {
    // Create cuSPARSE handle
    cusparseStatus_t status = cusparseCreate(&m_cusparse_handle);
    if (status != CUSPARSE_STATUS_SUCCESS) {
      std::cerr << "ERROR: Failed to create cuSPARSE handle" << std::endl;
    }
  }

  ~GPUSparseSolverImpl() {
    Cleanup();
  }

  // Helper methods
  bool Initialize(const CSRMatrix& G, int n);
  void Cleanup();
  bool AllocateDeviceMemory(int n, int nnz);
  void UploadMatrix(const CSRMatrix& G, int n);
  void UploadVectors(const std::vector<double>& J,
                     std::vector<double>& V, int n);
  void DownloadVectors(std::vector<double>& V, int n);

  // Iterative solvers
  bool SolveCG(int n);

  // Matrix-vector operations
  bool MatVecMul(const double* d_x, double* d_y, int n);
  double VectorNorm(const double* d_vec, int n);
  double VectorDot(const double* d_a, const double* d_b, int n);
  void VectorAXPY(double a, const double* d_x, double* d_y, int n);
  void VectorCopy(const double* d_src, double* d_dst, int n);
  void VectorScale(double a, double* d_vec, int n);

  // Preconditioner
  bool SetupJacobiPreconditioner(const CSRMatrix& G, int n);
  bool ApplyJacobiPreconditioner(const double* d_r, double* d_z, int n);
};

// =============================================================================
// GPUSparseSolver - Wrapper class (Public API)
// =============================================================================

GPUSparseSolver::GPUSparseSolver()
    : pimpl(new GPUSparseSolverImpl())
{
}

GPUSparseSolver::~GPUSparseSolver() {
  delete pimpl;
}

bool GPUSparseSolver::Solve(const CSRMatrix& G,
                            const std::vector<double>& J,
                            std::vector<double>& V,
                            int n,
                            float tolerance,
                            int max_iterations)
{
  pimpl->m_tolerance = tolerance;
  pimpl->m_max_iterations = max_iterations;

  std::cout << "\n=== GPU Iterative Solver ===" << std::endl;
  std::cout << "Matrix size: " << n << " x " << n << std::endl;
  std::cout << "Non-zeros: " << G.nnz << std::endl;
  std::cout << "Solver type: Conjugate Gradient" << std::endl;
  std::cout << "Preconditioner: " << (pimpl->m_use_preconditioner ? "Jacobi" : "None") << std::endl;
  std::cout << "Mixed precision: " << (pimpl->m_mixed_precision ? "Yes" : "No") << std::endl;
  std::cout << "Tolerance: " << tolerance << std::endl;
  std::cout << "Max iterations: " << max_iterations << std::endl;

  // Initialize solver
  if (!pimpl->Initialize(G, n)) {
    std::cerr << "ERROR: GPU solver initialization failed" << std::endl;
    return false;
  }

  // Upload vectors
  pimpl->UploadVectors(J, V, n);

  // Solve using Conjugate Gradient
  bool success = pimpl->SolveCG(n);

  // Download solution
  pimpl->DownloadVectors(V, n);

  std::cout << "Solve time: " << pimpl->m_solve_time_ms << " ms" << std::endl;
  std::cout << "==============================\n" << std::endl;

  return success;
}

void GPUSparseSolver::SetSolverType(IterativeSolverType type) {
  pimpl->m_solver_type = type;
}

void GPUSparseSolver::UsePreconditioner(bool enable) {
  pimpl->m_use_preconditioner = enable;
}

void GPUSparseSolver::UseMixedPrecision(bool enable) {
  pimpl->m_mixed_precision = enable;
}

int GPUSparseSolver::GetIterationCount() const {
  return pimpl->m_iterations;
}

double GPUSparseSolver::GetFinalResidual() const {
  return pimpl->m_residual_norm;
}

float GPUSparseSolver::GetSolveTime() const {
  return pimpl->m_solve_time_ms;
}

void GPUSparseSolver::PrintStatistics() const {
  std::cout << "\n=== GPU Solver Statistics ===" << std::endl;
  std::cout << "Iterations: " << pimpl->m_iterations << std::endl;
  std::cout << "Initial residual: " << pimpl->m_initial_residual << std::endl;
  std::cout << "Final residual: " << pimpl->m_residual_norm << std::endl;
  std::cout << "Solve time: " << pimpl->m_solve_time_ms << " ms" << std::endl;
  std::cout << "=============================\n" << std::endl;
}

// =============================================================================
// GPUSparseSolverImpl Method Definitions
// =============================================================================

bool GPUSparseSolverImpl::Initialize(const CSRMatrix& G, int n) {
  // Allocate device memory
  if (!AllocateDeviceMemory(n, G.nnz)) {
    return false;
  }

  // Upload matrix to device
  UploadMatrix(G, n);

  // Create cuSPARSE matrix descriptor
  size_t bufferSize = 0;
  cusparseStatus_t status;

  status = cusparseCreateCsr(
      &m_matrix_desc,
      n,                          // rows
      n,                          // cols
      G.nnz,                      // non-zeros
      d_G_row_ptr,
      d_G_col_indices,
      d_G_values,
      CUSPARSE_INDEX_32I,
      CUSPARSE_INDEX_32I,
      CUSPARSE_INDEX_BASE_ZERO,
      CUDA_R_64F
  );

  if (status != CUSPARSE_STATUS_SUCCESS) {
    std::cerr << "ERROR: Failed to create CSR matrix descriptor" << std::endl;
    return false;
  }

  // Create vector descriptors
  status = cusparseCreateDnVec(&m_x_desc, n, d_x, CUDA_R_64F);
  if (status != CUSPARSE_STATUS_SUCCESS) {
    std::cerr << "ERROR: Failed to create x vector descriptor" << std::endl;
    return false;
  }

  status = cusparseCreateDnVec(&m_b_desc, n, d_b, CUDA_R_64F);
  if (status != CUSPARSE_STATUS_SUCCESS) {
    std::cerr << "ERROR: Failed to create b vector descriptor" << std::endl;
    return false;
  }

  // Setup preconditioner if enabled
  if (m_use_preconditioner) {
    if (!SetupJacobiPreconditioner(G, n)) {
      std::cerr << "WARNING: Failed to setup preconditioner, continuing without it" << std::endl;
      m_use_preconditioner = false;
    }
  }

  return true;
}

void GPUSparseSolverImpl::Cleanup() {
  // Destroy descriptors
  if (m_x_desc != nullptr) {
    cusparseDestroyDnVec(m_x_desc);
    m_x_desc = nullptr;
  }
  if (m_b_desc != nullptr) {
    cusparseDestroyDnVec(m_b_desc);
    m_b_desc = nullptr;
  }
  if (m_matrix_desc != nullptr) {
    cusparseDestroySpMat(m_matrix_desc);
    m_matrix_desc = nullptr;
  }

  // Free device memory
  CudaUtils::FreeDevice(d_G_values);
  CudaUtils::FreeDevice(d_G_col_indices);
  CudaUtils::FreeDevice(d_G_row_ptr);
  CudaUtils::FreeDevice(d_x);
  CudaUtils::FreeDevice(d_b);
  CudaUtils::FreeDevice(d_M_inv);
  CudaUtils::FreeDevice(d_r);
  CudaUtils::FreeDevice(d_p);
  CudaUtils::FreeDevice(d_Ap);

  // Destroy cuSPARSE handle
  if (m_cusparse_handle != nullptr) {
    cusparseDestroy(m_cusparse_handle);
    m_cusparse_handle = nullptr;
  }
}

bool GPUSparseSolverImpl::AllocateDeviceMemory(int n, int nnz) {
  // Matrix data
  d_G_values = static_cast<double*>(CudaUtils::AllocateDevice(nnz * sizeof(double)));
  d_G_col_indices = static_cast<int*>(CudaUtils::AllocateDevice(nnz * sizeof(int)));
  d_G_row_ptr = static_cast<int*>(CudaUtils::AllocateDevice((n + 1) * sizeof(int)));

  // Vectors
  d_x = static_cast<double*>(CudaUtils::AllocateDevice(n * sizeof(double)));
  d_b = static_cast<double*>(CudaUtils::AllocateDevice(n * sizeof(double)));
  d_r = static_cast<double*>(CudaUtils::AllocateDevice(n * sizeof(double)));
  d_p = static_cast<double*>(CudaUtils::AllocateDevice(n * sizeof(double)));
  d_Ap = static_cast<double*>(CudaUtils::AllocateDevice(n * sizeof(double)));

  // Preconditioner
  if (m_use_preconditioner) {
    d_M_inv = static_cast<double*>(CudaUtils::AllocateDevice(n * sizeof(double)));
  }

  return true;
}

void GPUSparseSolverImpl::UploadMatrix(const CSRMatrix& G, int n) {
  // Upload matrix to device
  CudaUtils::CopyToDevice(d_G_values, G.values.data(), G.nnz * sizeof(double));
  CudaUtils::CopyToDevice(d_G_col_indices, G.col_indices.data(), G.nnz * sizeof(int));
  CudaUtils::CopyToDevice(d_G_row_ptr, G.row_ptr.data(), (n + 1) * sizeof(int));
}

void GPUSparseSolverImpl::UploadVectors(const std::vector<double>& J,
                                        std::vector<double>& V, int n) {
  // Upload RHS vector J
  CudaUtils::CopyToDevice(d_b, J.data(), n * sizeof(double));

  // Upload initial guess V (if provided, otherwise zeros)
  if (!V.empty()) {
    CudaUtils::CopyToDevice(d_x, V.data(), n * sizeof(double));
  } else {
    CUDA_CHECK(cudaMemset(d_x, 0, n * sizeof(double)));
  }
}

void GPUSparseSolverImpl::DownloadVectors(std::vector<double>& V, int n) {
  // Download solution vector V
  V.resize(n);
  CudaUtils::CopyToHost(V.data(), d_x, n * sizeof(double));
}

// =============================================================================
// Matrix-Vector Operations
// =============================================================================

bool GPUSparseSolverImpl::MatVecMul(const double* d_x, double* d_y, int n) {
  // y = G * x using cuSPARSE
  const double alpha = 1.0;
  const double beta = 0.0;

  cusparseStatus_t status = cusparseSpMV(
      m_cusparse_handle,
      CUSPARSE_OPERATION_NON_TRANSPOSE,
      &alpha,
      m_matrix_desc,
      m_x_desc,
      &beta,
      m_b_desc,
      CUDA_R_64F,
      CUSPARSE_SPMV_ALG_DEFAULT,
      nullptr  // buffer
  );

  // Swap descriptors since y is stored in m_b_desc
  std::swap(d_y, d_b);

  return (status == CUSPARSE_STATUS_SUCCESS);
}

double GPUSparseSolverImpl::VectorNorm(const double* d_vec, int n) {
  // Compute ||vec||_2
  const int threads_per_block = 256;
  const int blocks = (n + threads_per_block - 1) / threads_per_block;

  double* d_partial_norm;
  d_partial_norm = static_cast<double*>(CudaUtils::AllocateDevice(blocks * sizeof(double)));

  vector_norm_kernel<<<blocks, threads_per_block>>>(d_vec, d_partial_norm, n);
  CUDA_CHECK_LAST_ERROR();

  // Copy partial results and sum on host
  std::vector<double> partial_norms(blocks);
  CudaUtils::CopyToHost(partial_norms.data(), d_partial_norm, blocks * sizeof(double));

  double norm = std::sqrt(std::accumulate(partial_norms.begin(), partial_norms.end(), 0.0));

  CudaUtils::FreeDevice(d_partial_norm);

  return norm;
}

double GPUSparseSolverImpl::VectorDot(const double* d_a, const double* d_b, int n) {
  // Compute a^T * b
  const int threads_per_block = 256;
  const int blocks = (n + threads_per_block - 1) / threads_per_block;

  double* d_partial_dot;
  d_partial_dot = static_cast<double*>(CudaUtils::AllocateDevice(blocks * sizeof(double)));

  vector_dot_kernel<<<blocks, threads_per_block>>>(d_a, d_b, d_partial_dot, n);
  CUDA_CHECK_LAST_ERROR();

  // Copy partial results and sum on host
  std::vector<double> partial_dots(blocks);
  CudaUtils::CopyToHost(partial_dots.data(), d_partial_dot, blocks * sizeof(double));

  double dot = std::accumulate(partial_dots.begin(), partial_dots.end(), 0.0);

  CudaUtils::FreeDevice(d_partial_dot);

  return dot;
}

void GPUSparseSolverImpl::VectorAXPY(double a, const double* d_x, double* d_y, int n) {
  // y = a*x + y
  const int threads_per_block = 256;
  const int blocks = (n + threads_per_block - 1) / threads_per_block;

  vector_axpy_kernel<<<blocks, threads_per_block>>>(a, d_x, d_y, n);
  CUDA_CHECK_LAST_ERROR();
}

void GPUSparseSolverImpl::VectorCopy(const double* d_src, double* d_dst, int n) {
  // dst = src
  const int threads_per_block = 256;
  const int blocks = (n + threads_per_block - 1) / threads_per_block;

  vector_copy_kernel<<<blocks, threads_per_block>>>(d_src, d_dst, n);
  CUDA_CHECK_LAST_ERROR();
}

void GPUSparseSolverImpl::VectorScale(double a, double* d_vec, int n) {
  // vec = a * vec
  const int threads_per_block = 256;
  const int blocks = (n + threads_per_block - 1) / threads_per_block;

  vector_scale_kernel<<<blocks, threads_per_block>>>(a, d_vec, n);
  CUDA_CHECK_LAST_ERROR();
}

// =============================================================================
// Preconditioner
// =============================================================================

bool GPUSparseSolverImpl::SetupJacobiPreconditioner(const CSRMatrix& G, int n) {
  // M = diag(G), M_inv = 1./diag(G)
  std::vector<double> diag(n, 0.0);

  // Extract diagonal from CSR matrix
  for (int i = 0; i < n; ++i) {
    int row_start = G.row_ptr[i];
    int row_end = G.row_ptr[i + 1];

    for (int j = row_start; j < row_end; ++j) {
      if (G.col_indices[j] == i) {
        diag[i] = G.values[j];
        break;
      }
    }
  }

  // Compute inverse diagonal
  for (int i = 0; i < n; ++i) {
    if (std::abs(diag[i]) < 1e-15) {
      diag[i] = 1.0;  // Avoid division by zero
    } else {
      diag[i] = 1.0 / diag[i];
    }
  }

  // Upload to device
  CudaUtils::CopyToDevice(d_M_inv, diag.data(), n * sizeof(double));

  return true;
}

bool GPUSparseSolverImpl::ApplyJacobiPreconditioner(const double* d_r, double* d_z, int n) {
  // z = M^-1 * r (element-wise for Jacobi)
  const int threads_per_block = 256;
  const int blocks = (n + threads_per_block - 1) / threads_per_block;

  apply_jacobi_kernel<<<blocks, threads_per_block>>>(d_M_inv, d_r, d_z, n);
  CUDA_CHECK_LAST_ERROR();

  return true;
}

// =============================================================================
// Conjugate Gradient Solver
// =============================================================================

bool GPUSparseSolverImpl::SolveCG(int n) {
  CudaTimer timer;

  // Initial: x = initial guess (already uploaded)
  // r = b - A*x
  MatVecMul(d_x, d_r, n);           // d_r = A*x
  VectorScale(-1.0, d_r, n);         // d_r = -d_r
  VectorAXPY(1.0, d_b, d_r, n);      // d_r = b + d_r = b - A*x

  double r_norm = VectorNorm(d_r, n);
  m_initial_residual = r_norm;

  std::cout << "  Initial residual: " << r_norm << std::endl;

  // Preconditioning: z = M^-1 * r
  if (m_use_preconditioner) {
    ApplyJacobiPreconditioner(d_r, d_p, n);
  } else {
    VectorCopy(d_r, d_p, n);
  }

  double p_dot_Ap = VectorDot(d_r, d_p, n);

  // Main CG loop
  for (m_iterations = 0; m_iterations < m_max_iterations; ++m_iterations) {
    // Ap = A * p
    MatVecMul(d_p, d_Ap, n);

    // alpha = (r^T * z) / (p^T * Ap)
    double alpha = p_dot_Ap / VectorDot(d_p, d_Ap, n);

    // x = x + alpha * p
    VectorAXPY(alpha, d_p, d_x, n);

    // r_new = r - alpha * Ap
    VectorAXPY(-alpha, d_Ap, d_r, n);

    // Check convergence
    double r_new_norm = VectorNorm(d_r, n);

    if ((m_iterations + 1) % 100 == 0 || r_new_norm < m_tolerance) {
      std::cout << "  Iteration " << (m_iterations + 1)
                << ": residual = " << r_new_norm << std::endl;
    }

    if (r_new_norm < m_tolerance) {
      m_residual_norm = r_new_norm;
      std::cout << "  Converged in " << (m_iterations + 1) << " iterations" << std::endl;
      return true;
    }

    // Preconditioning
    double r_dot_z_new;
    if (m_use_preconditioner) {
      double z_new[1];
      ApplyJacobiPreconditioner(d_r, d_r, n);  // Reuse d_r as z for now
      r_dot_z_new = VectorDot(d_r, d_r, n);
    } else {
      r_dot_z_new = r_new_norm * r_new_norm;
    }

    // beta = (r_new^T * z_new) / (r^T * z)
    double beta = r_dot_z_new / p_dot_Ap;

    // p = z_new + beta * p
    if (m_use_preconditioner) {
      VectorScale(beta, d_p, n);
      VectorAXPY(1.0, d_r, d_p, n);  // d_r is z_new
    } else {
      VectorScale(beta, d_p, n);
      VectorAXPY(1.0, d_r, d_p, n);
    }

    p_dot_Ap = r_dot_z_new;
  }

  m_residual_norm = VectorNorm(d_r, n);
  std::cout << "  WARNING: Did not converge in " << m_max_iterations
            << " iterations. Final residual: " << m_residual_norm << std::endl;

  return false;
}

}  // namespace pdnsim
