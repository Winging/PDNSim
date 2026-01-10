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
  double* d_temp;          // Temporary vector for SpMV output

  // cuSPARSE buffer
  void* d_spmv_buffer;     // Workspace for cuSPARSE SpMV
  size_t m_spmv_buffer_size;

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
      d_temp(nullptr),
      d_spmv_buffer(nullptr),
      m_spmv_buffer_size(0),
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

  // Allocate cuSPARSE SpMV buffer
  // First query the buffer size
  cusparseDnVecDescr_t temp_desc;
  status = cusparseCreateDnVec(&temp_desc, n, d_temp, CUDA_R_64F);
  if (status != CUSPARSE_STATUS_SUCCESS) {
    std::cerr << "ERROR: Failed to create temp vector descriptor" << std::endl;
    return false;
  }

  const double alpha = 1.0;
  const double beta = 0.0;

  status = cusparseSpMV_bufferSize(
      m_cusparse_handle,
      CUSPARSE_OPERATION_NON_TRANSPOSE,
      &alpha,
      m_matrix_desc,
      m_x_desc,
      &beta,
      temp_desc,
      CUDA_R_64F,
      CUSPARSE_SPMV_ALG_DEFAULT,
      &m_spmv_buffer_size
  );

  cusparseDestroyDnVec(temp_desc);

  if (status != CUSPARSE_STATUS_SUCCESS) {
    std::cerr << "ERROR: Failed to query SpMV buffer size" << std::endl;
    return false;
  }

  // Allocate the buffer
  if (m_spmv_buffer_size > 0) {
    CUDA_CHECK(cudaMalloc(&d_spmv_buffer, m_spmv_buffer_size));
    std::cout << "  Allocated SpMV buffer: " << m_spmv_buffer_size << " bytes" << std::endl;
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
  CudaUtils::FreeDevice(d_temp);

  // Free cuSPARSE buffer
  if (d_spmv_buffer != nullptr) {
    CUDA_CHECK(cudaFree(d_spmv_buffer));
    d_spmv_buffer = nullptr;
  }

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
  d_temp = static_cast<double*>(CudaUtils::AllocateDevice(n * sizeof(double)));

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
  std::cout << "  UploadVectors: J.size()=" << J.size() << ", n=" << n << std::endl;
  std::cout << "  UploadVectors: d_b=" << d_b << ", d_x=" << d_x << std::endl;

  // Upload RHS vector J
  CudaUtils::CopyToDevice(d_b, J.data(), n * sizeof(double));

  // Verify upload by copying back
  std::vector<double> verify(n);
  CudaUtils::CopyToHost(verify.data(), d_b, n * sizeof(double));
  double verify_norm = 0.0;
  for (int i = 0; i < n; ++i) {
    verify_norm += verify[i] * verify[i];
  }
  verify_norm = std::sqrt(verify_norm);
  std::cout << "  After upload+download: ||verify|| = " << verify_norm << " (should be ~1.56)" << std::endl;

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

  // Create temporary descriptors for input/output vectors
  cusparseDnVecDescr_t x_desc, y_desc;
  cusparseStatus_t status;

  // Remove const for input (cuSPARSE doesn't modify it, but API needs non-const)
  status = cusparseCreateDnVec(&x_desc, n, const_cast<double*>(d_x), CUDA_R_64F);
  if (status != CUSPARSE_STATUS_SUCCESS) {
    std::cerr << "ERROR: Failed to create x descriptor in MatVecMul" << std::endl;
    return false;
  }

  status = cusparseCreateDnVec(&y_desc, n, d_y, CUDA_R_64F);
  if (status != CUSPARSE_STATUS_SUCCESS) {
    std::cerr << "ERROR: Failed to create y descriptor in MatVecMul" << std::endl;
    cusparseDestroyDnVec(x_desc);
    return false;
  }

  // Perform SpMV: y = alpha * G * x + beta * y
  status = cusparseSpMV(
      m_cusparse_handle,
      CUSPARSE_OPERATION_NON_TRANSPOSE,
      &alpha,
      m_matrix_desc,
      x_desc,
      &beta,
      y_desc,
      CUDA_R_64F,
      CUSPARSE_SPMV_ALG_DEFAULT,
      d_spmv_buffer
  );

  // Cleanup
  cusparseDestroyDnVec(x_desc);
  cusparseDestroyDnVec(y_desc);

  if (status != CUSPARSE_STATUS_SUCCESS) {
    std::cerr << "ERROR: cuSPARSE SpMV failed" << std::endl;
    return false;
  }

  return true;
}

double GPUSparseSolverImpl::VectorNorm(const double* d_vec, int n) {
  // Compute ||vec||_2
  const int threads_per_block = 256;
  const int blocks = (n + threads_per_block - 1) / threads_per_block;

  // Debug: Print pointer
  std::cout << "  VectorNorm: d_vec pointer = " << d_vec << std::endl;

  // Debug: Read first few values of input vector
  std::vector<double> input_sample(5);
  CUDA_CHECK(cudaMemcpy(input_sample.data(), d_vec, 5 * sizeof(double), cudaMemcpyDeviceToHost));
  std::cout << "  VectorNorm: d_vec first 5 values = [" << input_sample[0] << " " << input_sample[1] << " " << input_sample[2] << " " << input_sample[3] << " " << input_sample[4] << "]" << std::endl;

  // Use pinned host memory for partial results
  double* h_partial_norm;
  CUDA_CHECK(cudaHostAlloc(&h_partial_norm, blocks * sizeof(double), cudaHostAllocDefault));

  // Initialize to zero on host
  std::fill(h_partial_norm, h_partial_norm + blocks, 0.0);

  // Allocate device memory
  double* d_partial_norm;
  CUDA_CHECK(cudaMalloc(&d_partial_norm, blocks * sizeof(double)));

  // Copy zeros to device
  CUDA_CHECK(cudaMemcpy(d_partial_norm, h_partial_norm, blocks * sizeof(double), cudaMemcpyHostToDevice));

  // Launch kernel
  vector_norm_kernel<<<blocks, threads_per_block>>>(d_vec, d_partial_norm, n);
  CUDA_CHECK_LAST_ERROR();

  // Synchronize
  CUDA_CHECK(cudaDeviceSynchronize());

  // Copy back to host
  CUDA_CHECK(cudaMemcpy(h_partial_norm, d_partial_norm, blocks * sizeof(double), cudaMemcpyDeviceToHost));

  double norm = std::sqrt(std::accumulate(h_partial_norm, h_partial_norm + blocks, 0.0));

  // Cleanup
  cudaFree(d_partial_norm);
  cudaFreeHost(h_partial_norm);

  return norm;
}

double GPUSparseSolverImpl::VectorDot(const double* d_a, const double* d_b, int n) {
  // Compute a^T * b
  const int threads_per_block = 256;
  const int blocks = (n + threads_per_block - 1) / threads_per_block;

  // Use pinned host memory for partial results
  double* h_partial_dot;
  CUDA_CHECK(cudaHostAlloc(&h_partial_dot, blocks * sizeof(double), cudaHostAllocDefault));

  // Initialize to zero on host
  std::fill(h_partial_dot, h_partial_dot + blocks, 0.0);

  // Allocate device memory
  double* d_partial_dot;
  CUDA_CHECK(cudaMalloc(&d_partial_dot, blocks * sizeof(double)));

  // Copy zeros to device
  CUDA_CHECK(cudaMemcpy(d_partial_dot, h_partial_dot, blocks * sizeof(double), cudaMemcpyHostToDevice));

  // Launch kernel
  vector_dot_kernel<<<blocks, threads_per_block>>>(d_a, d_b, d_partial_dot, n);
  CUDA_CHECK_LAST_ERROR();

  // Synchronize
  CUDA_CHECK(cudaDeviceSynchronize());

  // Copy back to host
  CUDA_CHECK(cudaMemcpy(h_partial_dot, d_partial_dot, blocks * sizeof(double), cudaMemcpyDeviceToHost));

  double dot = std::accumulate(h_partial_dot, h_partial_dot + blocks, 0.0);

  // Cleanup
  cudaFree(d_partial_dot);
  cudaFreeHost(h_partial_dot);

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

  // Debug: Check d_b pointer
  std::cout << "  SolveCG: d_b pointer = " << d_b << std::endl;

  // Debug: Check that RHS (d_b) was uploaded correctly
  double b_norm = VectorNorm(d_b, n);
  std::cout << "  DEBUG: ||b|| = " << b_norm << " (should be ~1.1)" << std::endl;

  // Initial: x = initial guess (already uploaded)
  // With x=0, r should equal b after r = b - A*0 = b

  // r = A*x
  if (!MatVecMul(d_x, d_r, n)) {
    std::cerr << "  ERROR: First MatVecMul failed!" << std::endl;
    return false;
  }

  // Check: with x=0, d_r should be 0
  double Ax_norm = VectorNorm(d_r, n);
  std::cout << "  DEBUG: After first MatVecMul with x=0: ||Ax|| = " << Ax_norm << " (should be 0)" << std::endl;

  VectorScale(-1.0, d_r, n);         // d_r = -d_r
  VectorAXPY(1.0, d_b, d_r, n);      // d_r = b + d_r = b - A*x

  // Check: d_r should equal d_b now
  double r_norm = VectorNorm(d_r, n);
  m_initial_residual = r_norm;

  std::cout << "  Initial residual: " << r_norm << " (should equal ||b|| = " << b_norm << ")" << std::endl;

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
