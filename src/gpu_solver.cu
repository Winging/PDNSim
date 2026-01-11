// PDNSim - GPU Accelerated Power Distribution Network Simulator
// GPU Iterative Solver Implementation

#include "gpu_solver.h"
#include "gpu_config.h"
#include <cuda_runtime.h>
#include <cusparse.h>
#include <cusolverSp.h>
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
  extern __shared__ double s_data[];

  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int lane = threadIdx.x % 32;
  int warp_id = threadIdx.x / 32;

  // Initialize shared memory for this warp
  if (lane == 0) {
    s_data[warp_id] = 0.0;
  }
  __syncthreads();

  double val = 0.0;
  if (idx < n) {
    val = a[idx] * b[idx];
  }

  // Warp-level reduction
  for (int offset = 16; offset > 0; offset /= 2) {
    val += __shfl_down_sync(0xFFFFFFFF, val, offset);
  }

  // Lane 0 adds to shared memory
  if (lane == 0) {
    s_data[warp_id] += val;
  }
  __syncthreads();

  // Block-level reduction: first warp reduces all warp results
  if (warp_id == 0) {
    double block_sum = 0.0;
    if (threadIdx.x < (blockDim.x + 31) / 32) {  // Number of warps
      block_sum = s_data[threadIdx.x];
    }

    for (int offset = 16; offset > 0; offset /= 2) {
      block_sum += __shfl_down_sync(0xFFFFFFFF, block_sum, offset);
    }

    // Lane 0 writes the final result
    if (lane == 0) {
      partial_dot[blockIdx.x] = block_sum;
    }
  }
}

__global__ void vector_norm_kernel(
    const double* x,
    double* partial_norm,
    int n
)
{
  extern __shared__ double s_data[];

  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int lane = threadIdx.x % 32;
  int warp_id = threadIdx.x / 32;

  // Initialize shared memory for this warp
  if (lane == 0) {
    s_data[warp_id] = 0.0;
  }
  __syncthreads();

  double val = 0.0;
  if (idx < n) {
    val = x[idx] * x[idx];
  }

  // Warp-level reduction
  for (int offset = 16; offset > 0; offset /= 2) {
    val += __shfl_down_sync(0xFFFFFFFF, val, offset);
  }

  // Lane 0 adds to shared memory
  if (lane == 0) {
    s_data[warp_id] += val;
  }
  __syncthreads();

  // Block-level reduction: first warp reduces all warp results
  if (warp_id == 0) {
    double block_sum = 0.0;
    if (threadIdx.x < (blockDim.x + 31) / 32) {  // Number of warps
      block_sum = s_data[threadIdx.x];
    }

    for (int offset = 16; offset > 0; offset /= 2) {
      block_sum += __shfl_down_sync(0xFFFFFFFF, block_sum, offset);
    }

    // Lane 0 writes the final result
    if (lane == 0) {
      partial_norm[blockIdx.x] = block_sum;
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
  double* d_p;             // Search direction (CG) / p (BiCGSTAB)
  double* d_Ap;            // A * p (matrix-vector product) / v (BiCGSTAB)
  double* d_temp;          // Temporary vector for SpMV output

  // BiCGSTAB-specific vectors
  double* d_r_shadow;      // Shadow residual (r̂), fixed at initial residual
  double* d_s;             // Intermediate residual
  double* d_t;             // A * shat
  double* d_shat;          // Preconditioned s
  double* d_phat;          // Preconditioned p
  double* d_v;             // A-conjugate direction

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
      d_r_shadow(nullptr),
      d_s(nullptr),
      d_t(nullptr),
      d_shat(nullptr),
      d_phat(nullptr),
      d_v(nullptr),
      d_spmv_buffer(nullptr),
      m_spmv_buffer_size(0),
      m_solver_type(IterativeSolverType::CONJUGATE_GRADIENT),  // PCG for SPD matrices (pure Nodal Analysis)
      m_use_preconditioner(true),  // Enable Jacobi for SPD matrices
      m_mixed_precision(true),
      m_max_iterations(1000),  // Increase iterations for BiCGSTAB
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
  bool SolveBiCGSTAB(int n);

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

  // Display solver type
  switch (pimpl->m_solver_type) {
    case IterativeSolverType::CONJUGATE_GRADIENT:
      std::cout << "Solver type: Conjugate Gradient" << std::endl;
      break;
    case IterativeSolverType::BICGSTAB:
      std::cout << "Solver type: BiCGSTAB (Bi-Conjugate Gradient Stabilized)" << std::endl;
      break;
    case IterativeSolverType::GMRES:
      std::cout << "Solver type: GMRES" << std::endl;
      break;
  }

  std::cout << "Preconditioner: " << (pimpl->m_use_preconditioner ? "Jacobi" : "None") << std::endl;
  std::cout << "Tolerance: " << tolerance << std::endl;
  std::cout << "Max iterations: " << max_iterations << std::endl;

  // Initialize solver
  if (!pimpl->Initialize(G, n)) {
    std::cerr << "ERROR: GPU solver initialization failed" << std::endl;
    return false;
  }

  // Upload vectors
  pimpl->UploadVectors(J, V, n);

  // Solve using selected algorithm
  bool success = false;
  switch (pimpl->m_solver_type) {
    case IterativeSolverType::CONJUGATE_GRADIENT:
      success = pimpl->SolveCG(n);
      break;
    case IterativeSolverType::BICGSTAB:
      success = pimpl->SolveBiCGSTAB(n);
      break;
    case IterativeSolverType::GMRES:
      std::cerr << "ERROR: GMRES not yet implemented" << std::endl;
      break;
  }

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
  CudaUtils::FreeDevice(d_r_shadow);
  CudaUtils::FreeDevice(d_s);
  CudaUtils::FreeDevice(d_t);
  CudaUtils::FreeDevice(d_shat);
  CudaUtils::FreeDevice(d_phat);
  CudaUtils::FreeDevice(d_v);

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

  // BiCGSTAB-specific vectors
  d_r_shadow = static_cast<double*>(CudaUtils::AllocateDevice(n * sizeof(double)));
  d_s = static_cast<double*>(CudaUtils::AllocateDevice(n * sizeof(double)));
  d_t = static_cast<double*>(CudaUtils::AllocateDevice(n * sizeof(double)));
  d_shat = static_cast<double*>(CudaUtils::AllocateDevice(n * sizeof(double)));
  d_phat = static_cast<double*>(CudaUtils::AllocateDevice(n * sizeof(double)));
  d_v = static_cast<double*>(CudaUtils::AllocateDevice(n * sizeof(double)));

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
  std::cout << "  UploadVectors: uploading J (first 5 values = [" << J[0] << " " << J[1] << " " << J[2] << " " << J[3] << " " << J[4] << "])" << std::endl;
  std::cout << "  UploadVectors: uploading to d_b=" << d_b << std::endl;
  CudaUtils::CopyToDevice(d_b, J.data(), n * sizeof(double));
  CUDA_CHECK(cudaDeviceSynchronize());
  std::cout << "  UploadVectors: upload completed" << std::endl;

  // Verify upload by copying back
  std::vector<double> verify(n, 888.0);  // Initialize to known value
  std::cout << "  Before CopyToHost: verify first 5 = [" << verify[0] << " " << verify[1] << " " << verify[2] << " " << verify[3] << " " << verify[4] << "]" << std::endl;
  CudaUtils::CopyToHost(verify.data(), d_b, n * sizeof(double));

  // Synchronize to ensure copy completed
  CUDA_CHECK(cudaDeviceSynchronize());

  std::cout << "  After CopyToHost: verify first 5 = [" << verify[0] << " " << verify[1] << " " << verify[2] << " " << verify[3] << " " << verify[4] << "]" << std::endl;
  std::cout << "  After CopyToHost: verify last 5 = [" << verify[n-5] << " " << verify[n-4] << " " << verify[n-3] << " " << verify[n-2] << " " << verify[n-1] << "]" << std::endl;

  double verify_norm = 0.0;
  for (int i = 0; i < n; ++i) {
    verify_norm += verify[i] * verify[i];
  }
  verify_norm = std::sqrt(verify_norm);
  std::cout << "  After upload+download: ||verify|| = " << verify_norm << " (should be ~1.56)" << std::endl;

  // SECOND verify immediately after - to catch if d_b is being modified
  std::vector<double> verify2(5, 999.0);  // Initialize to known value
  std::cout << "  Before cudaMemcpy: verify2 = [" << verify2[0] << " " << verify2[1] << " " << verify2[2] << " " << verify2[3] << " " << verify2[4] << "]" << std::endl;
  CUDA_CHECK(cudaMemcpy(verify2.data(), d_b, 5 * sizeof(double), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaDeviceSynchronize());
  std::cout << "  After cudaMemcpy: verify2 = [" << verify2[0] << " " << verify2[1] << " " << verify2[2] << " " << verify2[3] << " " << verify2[4] << "]" << std::endl;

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
  std::cout << "  VectorNorm ENTER: d_vec=" << d_vec << ", n=" << n << std::endl;
  std::cout << "  VectorNorm: d_b member=" << d_b << " (for comparison)" << std::endl;

  // Compute ||vec||_2
  const int threads_per_block = 256;
  const int blocks = (n + threads_per_block - 1) / threads_per_block;

  try {
    // Debug: Read first few and last few values of input vector
    std::vector<double> input_sample_first5(5);
    std::vector<double> input_sample_last5(5);
    cudaError_t err = cudaMemcpy(input_sample_first5.data(), d_vec, 5 * sizeof(double), cudaMemcpyDeviceToHost);
    cudaError_t err2 = cudaMemcpy(input_sample_last5.data(), d_vec + n - 5, 5 * sizeof(double), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess || err2 != cudaSuccess) {
      std::cout << "  VectorNorm: cudaMemcpy FAILED - " << cudaGetErrorString(err) << ", " << cudaGetErrorString(err2) << std::endl;
    } else {
      std::cout << "  VectorNorm: d_vec first 5 = [" << input_sample_first5[0] << " " << input_sample_first5[1] << " "
                << input_sample_first5[2] << " " << input_sample_first5[3] << " " << input_sample_first5[4] << "]" << std::endl;
      std::cout << "  VectorNorm: d_vec last 5 = [" << input_sample_last5[0] << " " << input_sample_last5[1] << " "
                << input_sample_last5[2] << " " << input_sample_last5[3] << " " << input_sample_last5[4] << "]" << std::endl;
    }
  } catch (const std::exception& e) {
    std::cout << "  VectorNorm: EXCEPTION during debug output - " << e.what() << std::endl;
  }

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

  // Launch kernel with shared memory for warp-level reduction
  // Each block has (threads_per_block / 32) warps, each warp needs 1 double
  int warps_per_block = (threads_per_block + 31) / 32;
  size_t shared_mem_size = warps_per_block * sizeof(double);
  vector_norm_kernel<<<blocks, threads_per_block, shared_mem_size>>>(d_vec, d_partial_norm, n);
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

  // Launch kernel with shared memory for warp-level reduction
  int warps_per_block = (threads_per_block + 31) / 32;
  size_t shared_mem_size = warps_per_block * sizeof(double);
  vector_dot_kernel<<<blocks, threads_per_block, shared_mem_size>>>(d_a, d_b, d_partial_dot, n);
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

  // Debug: Read d_b directly BEFORE calling VectorNorm
  // Check last 5 values where C4 bumps are
  std::vector<double> direct_read_last5(5);
  CUDA_CHECK(cudaMemcpy(direct_read_last5.data(), d_b + n - 5, 5 * sizeof(double), cudaMemcpyDeviceToHost));
  std::cout << "  SolveCG: direct read from d_b (last 5) BEFORE VectorNorm = ["
            << direct_read_last5[0] << " " << direct_read_last5[1] << " "
            << direct_read_last5[2] << " " << direct_read_last5[3] << " "
            << direct_read_last5[4] << "]" << std::endl;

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

// =============================================================================
// BiCGSTAB Solver (Bi-Conjugate Gradient Stabilized)
// =============================================================================

bool GPUSparseSolverImpl::SolveBiCGSTAB(int n) {
  std::cout << "=== GPU BiCGSTAB Solver ===" << std::endl;
  CudaTimer timer;

  // Initialize x = 0 (already done)
  // r0 = b - Ax0 = b (since x0 = 0)
  VectorCopy(d_b, d_r, n);              // r = b

  // r̂0 = r (shadow residual, stays constant throughout)
  VectorCopy(d_r, d_r_shadow, n);      // r̂ = r

  double r_shadow_dot_r = VectorDot(d_r_shadow, d_r, n);
  double rho = r_shadow_dot_r;
  double alpha = 1.0;
  double omega = 1.0;

  // v0 = 0, p0 = 0
  cudaMemset(d_v, 0, n * sizeof(double));
  cudaMemset(d_p, 0, n * sizeof(double));

  m_initial_residual = VectorNorm(d_r, n);
  std::cout << "  Initial residual: " << m_initial_residual << std::endl;

  if (m_initial_residual < m_tolerance) {
    std::cout << "  Initial residual is below tolerance. Solution is trivial (x=0)." << std::endl;
    m_residual_norm = m_initial_residual;
    m_iterations = 0;
    return true;
  }

  const double tolerance_sq = m_tolerance * m_tolerance;

  for (int iter = 1; iter <= m_max_iterations; ++iter) {
    double rho_old = rho;
    rho = VectorDot(d_r_shadow, d_r, n);

    // Check for breakdown
    if (std::abs(rho) < 1e-30) {
      std::cerr << "  ERROR: BiCGSTAB breakdown (rho = 0)" << std::endl;
      return false;
    }

    double beta = (rho / rho_old) * (alpha / omega);

    // p = r + beta * (p - omega * v)
    // First: p = p - omega * v
    VectorAXPY(-omega, d_v, d_p, n);
    // Then: p = r + beta * p
    VectorScale(beta, d_p, n);
    VectorAXPY(1.0, d_r, d_p, n);

    // Preconditioning: phat = M^-1 * p
    if (m_use_preconditioner) {
      if (!ApplyJacobiPreconditioner(d_p, d_phat, n)) {
        std::cerr << "  ERROR: Preconditioner failed" << std::endl;
        return false;
      }
    } else {
      VectorCopy(d_p, d_phat, n);
    }

    // v = A * phat
    if (!MatVecMul(d_phat, d_v, n)) {
      std::cerr << "  ERROR: MatVecMul failed for v" << std::endl;
      return false;
    }

    // r_shadow_dot_v = (r̂, v)
    double r_shadow_dot_v = VectorDot(d_r_shadow, d_v, n);

    // Check for breakdown
    if (std::abs(r_shadow_dot_v) < 1e-30) {
      std::cerr << "  ERROR: BiCGSTAB breakdown (r_shadow_dot_v = 0)" << std::endl;
      return false;
    }

    alpha = rho / r_shadow_dot_v;

    // Check for numerical breakdown (alpha becomes too large)
    if (std::abs(alpha) > 1e6) {
      std::cerr << "  WARNING: BiCGSTAB numerical breakdown detected (alpha = "
                << alpha << ")" << std::endl;
      std::cerr << "  This indicates the MNA matrix structure is incompatible with BiCGSTAB." << std::endl;
      std::cerr << "  The shadow residual (r̂) is nearly orthogonal to A*r, causing" << std::endl;
      std::cerr << "  (r̂, A*r) ≈ 0, which makes alpha = rho / (r̂, A*r) explode." << std::endl;
      std::cerr << "  This is a fundamental limitation of BiCGSTAB on circuit matrices." << std::endl;
      std::cerr << "  Falling back to SuperLU solver..." << std::endl;
      return false;
    }

    // s = r - alpha * v
    VectorCopy(d_r, d_s, n);
    VectorAXPY(-alpha, d_v, d_s, n);

    double s_norm = VectorNorm(d_s, n);

    // Check if s is small enough
    if (s_norm < m_tolerance) {
      // x = x + alpha * phat
      VectorAXPY(alpha, d_phat, d_x, n);
      m_residual_norm = s_norm;
      m_iterations = iter;
      std::cout << "  Converged in " << iter << " iterations (s small)" << std::endl;
      return true;
    }

    // Preconditioning: shat = M^-1 * s
    if (m_use_preconditioner) {
      if (!ApplyJacobiPreconditioner(d_s, d_shat, n)) {
        std::cerr << "  ERROR: Preconditioner failed for shat" << std::endl;
        return false;
      }
    } else {
      VectorCopy(d_s, d_shat, n);
    }

    // t = A * shat
    if (!MatVecMul(d_shat, d_t, n)) {
      std::cerr << "  ERROR: MatVecMul failed for t" << std::endl;
      return false;
    }

    // omega = (t, s) / (t, t)
    double t_dot_s = VectorDot(d_t, d_s, n);
    double t_dot_t = VectorDot(d_t, d_t, n);

    // Check for breakdown
    if (std::abs(t_dot_t) < 1e-30) {
      std::cerr << "  ERROR: BiCGSTAB breakdown (t_dot_t = 0)" << std::endl;
      return false;
    }

    omega = t_dot_s / t_dot_t;

    // x = x + alpha * phat + omega * shat
    VectorAXPY(alpha, d_phat, d_x, n);
    VectorAXPY(omega, d_shat, d_x, n);

    // r = s - omega * t
    VectorCopy(d_s, d_r, n);
    VectorAXPY(-omega, d_t, d_r, n);

    m_residual_norm = VectorNorm(d_r, n);

    // Detailed debug output for first 20 iterations and every 50th iteration
    if (iter <= 20 || iter % 50 == 0) {
      std::cout << "  Iteration " << iter << ": residual=" << m_residual_norm
                << ", rho=" << rho
                << ", alpha=" << alpha
                << ", beta=" << beta
                << ", omega=" << omega
                << ", s_norm=" << s_norm
                << std::endl;
    } else if (iter % 10 == 0) {
      std::cout << "  Iteration " << iter << ": residual = " << m_residual_norm << std::endl;
    }

    if (m_residual_norm < m_tolerance) {
      m_iterations = iter;
      std::cout << "  Converged in " << iter << " iterations" << std::endl;
      return true;
    }

    // Check for stagnation
    if (std::abs(omega) < 1e-30) {
      std::cerr << "  ERROR: BiCGSTAB breakdown (omega = 0)" << std::endl;
      return false;
    }
  }

  std::cout << "  WARNING: Did not converge in " << m_max_iterations
            << " iterations. Final residual: " << m_residual_norm << std::endl;

  return false;
}

// =============================================================================
// GPU Direct Solver using cuSOLVER (Sparse LU Factorization)
// =============================================================================

class GPUDirectSolver::GPUDirectSolverImpl {
public:
  // cuSOLVER handles
  cusolverSpHandle_t m_cusolver_handle;
  cusparseHandle_t m_cusparse_handle;

  // Matrix descriptors
  cusparseMatDescr_t m_matrix_desc;

  // Device memory for matrix
  double* d_G_values;        // Non-zero values
  int* d_G_row_ptr;          // Row pointers (CSR format)
  int* d_G_col_indices;      // Column indices

  // Device memory for vectors
  double* d_b;                // RHS vector (J)
  double* d_x;                // Solution vector (V)

  // Pinned host memory for faster transfers
  double* h_b;
  double* h_x;

  // LU factorization workspace
  void* d_workspace;
  size_t m_workspace_size;

  // Statistics
  double m_solve_time_ms;

  GPUDirectSolverImpl()
    : m_cusolver_handle(nullptr),
      m_cusparse_handle(nullptr),
      m_matrix_desc(nullptr),
      d_G_values(nullptr),
      d_G_row_ptr(nullptr),
      d_G_col_indices(nullptr),
      d_b(nullptr),
      d_x(nullptr),
      h_b(nullptr),
      h_x(nullptr),
      d_workspace(nullptr),
      m_workspace_size(0),
      m_solve_time_ms(0.0)
  {
    // Create cuSOLVER handle
    cusolverStatus_t status = cusolverSpCreate(&m_cusolver_handle);
    if (status != CUSOLVER_STATUS_SUCCESS) {
      std::cerr << "ERROR: Failed to create cuSOLVER handle" << std::endl;
    }

    // Create cuSPARSE handle
    cusparseStatus_t status2 = cusparseCreate(&m_cusparse_handle);
    if (status2 != CUSPARSE_STATUS_SUCCESS) {
      std::cerr << "ERROR: Failed to create cuSPARSE handle" << std::endl;
    }
  }

  ~GPUDirectSolverImpl() {
    Cleanup();
  }

  bool Initialize(int n, int nnz);
  void Cleanup();
  bool UploadMatrix(const CSRMatrix& G, int n, int nnz);
  bool UploadVectors(const std::vector<double>& J, int n);
  bool DownloadVectors(std::vector<double>& V, int n);
  bool SolveDirect(int n, int nnz);
};

bool GPUDirectSolver::GPUDirectSolverImpl::Initialize(int n, int nnz) {
  cudaError_t cuda_status;

  // Allocate device memory for matrix
  cuda_status = cudaMalloc((void**)&d_G_values, nnz * sizeof(double));
  if (cuda_status != cudaSuccess) {
    std::cerr << "ERROR: cudaMalloc d_G_values failed" << std::endl;
    return false;
  }

  cuda_status = cudaMalloc((void**)&d_G_row_ptr, (n + 1) * sizeof(int));
  if (cuda_status != cudaSuccess) {
    std::cerr << "ERROR: cudaMalloc d_G_row_ptr failed" << std::endl;
    return false;
  }

  cuda_status = cudaMalloc((void**)&d_G_col_indices, nnz * sizeof(int));
  if (cuda_status != cudaSuccess) {
    std::cerr << "ERROR: cudaMalloc d_G_col_indices failed" << std::endl;
    return false;
  }

  // Allocate device memory for vectors
  cuda_status = cudaMalloc((void**)&d_b, n * sizeof(double));
  if (cuda_status != cudaSuccess) {
    std::cerr << "ERROR: cudaMalloc d_b failed" << std::endl;
    return false;
  }

  cuda_status = cudaMalloc((void**)&d_x, n * sizeof(double));
  if (cuda_status != cudaSuccess) {
    std::cerr << "ERROR: cudaMalloc d_x failed" << std::endl;
    return false;
  }

  // Allocate pinned host memory
  cuda_status = cudaMallocHost((void**)&h_b, n * sizeof(double));
  if (cuda_status != cudaSuccess) {
    std::cerr << "WARNING: cudaMallocHost h_b failed, using regular memory" << std::endl;
    h_b = new double[n];
  }

  cuda_status = cudaMallocHost((void**)&h_x, n * sizeof(double));
  if (cuda_status != cudaSuccess) {
    std::cerr << "WARNING: cudaMallocHost h_x failed, using regular memory" << std::endl;
    h_x = new double[n];
  }

  // Create matrix descriptor for general matrix (non-symmetric)
  cusparseStatus_t status = cusparseCreateMatDescr(&m_matrix_desc);
  if (status != CUSPARSE_STATUS_SUCCESS) {
    std::cerr << "ERROR: Failed to create matrix descriptor" << std::endl;
    return false;
  }

  // Set matrix properties: general (non-symmetric), 0-based indexing
  cusparseSetMatType(m_matrix_desc, CUSPARSE_MATRIX_TYPE_GENERAL);
  cusparseSetMatIndexBase(m_matrix_desc, CUSPARSE_INDEX_BASE_ZERO);

  return true;
}

void GPUDirectSolver::GPUDirectSolverImpl::Cleanup() {
  if (d_G_values) cudaFree(d_G_values);
  if (d_G_row_ptr) cudaFree(d_G_row_ptr);
  if (d_G_col_indices) cudaFree(d_G_col_indices);
  if (d_b) cudaFree(d_b);
  if (d_x) cudaFree(d_x);
  if (d_workspace) cudaFree(d_workspace);

  if (h_b) {
    cudaFreeHost(h_b);
  } else if (h_b) {
    delete[] h_b;
  }

  if (h_x) {
    cudaFreeHost(h_x);
  } else if (h_x) {
    delete[] h_x;
  }

  if (m_matrix_desc) cusparseDestroyMatDescr(m_matrix_desc);
  if (m_cusolver_handle) cusolverSpDestroy(m_cusolver_handle);
  if (m_cusparse_handle) cusparseDestroy(m_cusparse_handle);
}

bool GPUDirectSolver::GPUDirectSolverImpl::UploadMatrix(const CSRMatrix& G, int n, int nnz) {
  cudaError_t status;

  // Upload matrix values
  status = cudaMemcpy(d_G_values, G.values.data(), nnz * sizeof(double), cudaMemcpyHostToDevice);
  if (status != cudaSuccess) {
    std::cerr << "ERROR: cudaMemcpy d_G_values failed" << std::endl;
    return false;
  }

  // Upload row pointers
  status = cudaMemcpy(d_G_row_ptr, G.row_ptr.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice);
  if (status != cudaSuccess) {
    std::cerr << "ERROR: cudaMemcpy d_G_row_ptr failed" << std::endl;
    return false;
  }

  // Upload column indices
  status = cudaMemcpy(d_G_col_indices, G.col_indices.data(), nnz * sizeof(int), cudaMemcpyHostToDevice);
  if (status != cudaSuccess) {
    std::cerr << "ERROR: cudaMemcpy d_G_col_indices failed" << std::endl;
    return false;
  }

  return true;
}

bool GPUDirectSolver::GPUDirectSolverImpl::UploadVectors(const std::vector<double>& J, int n) {
  // Copy to pinned host memory
  memcpy(h_b, J.data(), n * sizeof(double));

  // Upload to device
  cudaError_t status = cudaMemcpy(d_b, h_b, n * sizeof(double), cudaMemcpyHostToDevice);
  if (status != cudaSuccess) {
    std::cerr << "ERROR: cudaMemcpy d_b failed" << std::endl;
    return false;
  }

  return true;
}

bool GPUDirectSolver::GPUDirectSolverImpl::DownloadVectors(std::vector<double>& V, int n) {
  // Download from device
  cudaError_t status = cudaMemcpy(h_x, d_x, n * sizeof(double), cudaMemcpyDeviceToHost);
  if (status != cudaSuccess) {
    std::cerr << "ERROR: cudaMemcpy d_x failed" << std::endl;
    return false;
  }

  // Copy to output vector
  memcpy(V.data(), h_x, n * sizeof(double));

  return true;
}

bool GPUDirectSolver::GPUDirectSolverImpl::SolveDirect(int n, int nnz) {
  // Start timing
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);

  // Use QR factorization to solve Ax = b
  // QR works for general (non-symmetric) matrices and has GPU support
  int singularity = 0;  // Flag to indicate if matrix is singular

  cusolverStatus_t status = cusolverSpDcsrlsvqr(
      m_cusolver_handle,        // handle
      n,                        // rows/cols of A (square matrix)
      nnz,                      // nonzeros of A
      m_matrix_desc,            // descriptor of A
      d_G_values,               // values of A (CSR format)
      d_G_row_ptr,              // row pointer of A
      d_G_col_indices,          // column indices of A
      d_b,                      // right hand side (RHS)
      0.0,                      // tolerance
      0,                        // reorder (0 = no reordering)
      d_x,                      // solution vector
      &singularity);            // singularity flag

  if (status != CUSOLVER_STATUS_SUCCESS) {
    std::cerr << "ERROR: cusolverSpDcsrlsvqr failed with status: " << status << std::endl;
    if (status == 301) {
      std::cerr << "  This could indicate the matrix is singular or not full rank" << std::endl;
    }
    return false;
  }

  if (singularity > 0) {
    std::cerr << "WARNING: Matrix is singular or not full rank (singularity at index " << singularity << ")" << std::endl;
  }

  // Stop timing
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float elapsed_time_ms = 0.0f;
  cudaEventElapsedTime(&elapsed_time_ms, start, stop);
  m_solve_time_ms = static_cast<double>(elapsed_time_ms);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  return true;
}

// =============================================================================
// GPUDirectSolver - Wrapper class (Public API)
// =============================================================================

GPUDirectSolver::GPUDirectSolver()
    : pimpl(new GPUDirectSolverImpl())
{
}

GPUDirectSolver::~GPUDirectSolver() {
  delete pimpl;
}

bool GPUDirectSolver::Solve(const CSRMatrix& G,
                            const std::vector<double>& J,
                            std::vector<double>& V,
                            int n,
                            int nnz)
{
  std::cout << "\n=== GPU Direct Solver (cuSOLVER) ===" << std::endl;
  std::cout << "Matrix size: " << n << " x " << n << std::endl;
  std::cout << "Non-zeros: " << nnz << std::endl;
  std::cout << "Method: Sparse LU Factorization" << std::endl;

  // Initialize solver
  if (!pimpl->Initialize(n, nnz)) {
    std::cerr << "ERROR: GPU direct solver initialization failed" << std::endl;
    return false;
  }

  // Upload matrix
  if (!pimpl->UploadMatrix(G, n, nnz)) {
    std::cerr << "ERROR: Failed to upload matrix to GPU" << std::endl;
    return false;
  }

  // Upload RHS vector
  if (!pimpl->UploadVectors(J, n)) {
    std::cerr << "ERROR: Failed to upload vectors to GPU" << std::endl;
    return false;
  }

  // Solve
  if (!pimpl->SolveDirect(n, nnz)) {
    std::cerr << "ERROR: GPU direct solve failed" << std::endl;
    return false;
  }

  // Download solution
  if (!pimpl->DownloadVectors(V, n)) {
    std::cerr << "ERROR: Failed to download solution from GPU" << std::endl;
    return false;
  }

  std::cout << "Solve time: " << pimpl->m_solve_time_ms << " ms" << std::endl;
  std::cout << "=====================================\n" << std::endl;

  return true;
}

double GPUDirectSolver::GetSolveTime() const {
  return pimpl->m_solve_time_ms;
}

void GPUDirectSolver::PrintStatistics() const {
  std::cout << "\n=== GPU Direct Solver Statistics ===" << std::endl;
  std::cout << "Solve time: " << pimpl->m_solve_time_ms << " ms" << std::endl;
  std::cout << "=====================================\n" << std::endl;
}
}  // namespace pdnsim
