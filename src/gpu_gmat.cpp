// PDNSim - GPU Accelerated Power Distribution Network Simulator
// GPU Matrix Host-Side Implementation

#include "gpu_gmat.h"
#include "node.h"
#include <iostream>
#include <stdexcept>

// CUDA kernel declarations (defined in gpu_gmat.cu)
namespace pdnsim {
  __global__ void build_spatial_hash_kernel(
      const GPUNode* nodes,
      int num_nodes,
      int* d_keys,
      int* d_values,
      int table_size
  );
}

using Node = ::Node;  // Use global Node class

// =============================================================================
// COOMatrix Implementation
// =============================================================================

void COOMatrix::AllocateDevice() {
  if (nnz == 0) {
    throw std::runtime_error("Cannot allocate device memory for empty COO matrix");
  }

  size_t row_bytes = nnz * sizeof(int);
  size_t col_bytes = nnz * sizeof(int);
  size_t val_bytes = nnz * sizeof(double);

  d_row_indices = static_cast<int*>(CudaUtils::AllocateDevice(row_bytes));
  d_col_indices = static_cast<int*>(CudaUtils::AllocateDevice(col_bytes));
  d_values = static_cast<double*>(CudaUtils::AllocateDevice(val_bytes));
}

void COOMatrix::CopyToDevice() {
  if (nnz == 0) {
    throw std::runtime_error("Cannot copy empty COO matrix to device");
  }

  size_t row_bytes = nnz * sizeof(int);
  size_t col_bytes = nnz * sizeof(int);
  size_t val_bytes = nnz * sizeof(double);

  CudaUtils::CopyToDevice(d_row_indices, row_indices.data(), row_bytes);
  CudaUtils::CopyToDevice(d_col_indices, col_indices.data(), col_bytes);
  CudaUtils::CopyToDevice(d_values, values.data(), val_bytes);
}

void COOMatrix::FreeDevice() {
  if (d_row_indices != nullptr) {
    CudaUtils::FreeDevice(d_row_indices);
    d_row_indices = nullptr;
  }
  if (d_col_indices != nullptr) {
    CudaUtils::FreeDevice(d_col_indices);
    d_col_indices = nullptr;
  }
  if (d_values != nullptr) {
    CudaUtils::FreeDevice(d_values);
    d_values = nullptr;
  }
}

// =============================================================================
// CSRMatrix Implementation
// =============================================================================

void CSRMatrix::AllocateDevice() {
  if (nnz == 0 || num_rows == 0) {
    throw std::runtime_error("Cannot allocate device memory for empty CSR matrix");
  }

  size_t row_ptr_bytes = (num_rows + 1) * sizeof(int);
  size_t col_bytes = nnz * sizeof(int);
  size_t val_bytes = nnz * sizeof(double);

  d_row_ptr = static_cast<int*>(CudaUtils::AllocateDevice(row_ptr_bytes));
  d_col_indices = static_cast<int*>(CudaUtils::AllocateDevice(col_bytes));
  d_values = static_cast<double*>(CudaUtils::AllocateDevice(val_bytes));
}

void CSRMatrix::CopyToDevice() {
  if (nnz == 0 || num_rows == 0) {
    throw std::runtime_error("Cannot copy empty CSR matrix to device");
  }

  size_t row_ptr_bytes = (num_rows + 1) * sizeof(int);
  size_t col_bytes = nnz * sizeof(int);
  size_t val_bytes = nnz * sizeof(double);

  CudaUtils::CopyToDevice(d_row_ptr, row_ptr.data(), row_ptr_bytes);
  CudaUtils::CopyToDevice(d_col_indices, col_indices.data(), col_bytes);
  CudaUtils::CopyToDevice(d_values, values.data(), val_bytes);
}

void CSRMatrix::FreeDevice() {
  if (d_row_ptr != nullptr) {
    CudaUtils::FreeDevice(d_row_ptr);
    d_row_ptr = nullptr;
  }
  if (d_col_indices != nullptr) {
    CudaUtils::FreeDevice(d_col_indices);
    d_col_indices = nullptr;
  }
  if (d_values != nullptr) {
    CudaUtils::FreeDevice(d_values);
    d_values = nullptr;
  }
}

// =============================================================================
// SpatialHashTable Implementation
// =============================================================================

void SpatialHashTable::Allocate(int size) {
  table_size = size;
  size_t bytes = size * sizeof(int);

  d_keys = static_cast<int*>(CudaUtils::AllocateDevice(bytes));
  d_values = static_cast<int*>(CudaUtils::AllocateDevice(bytes));

  // Initialize to zero
  CUDA_CHECK(cudaMemset(d_keys, 0, bytes));
  CUDA_CHECK(cudaMemset(d_values, 0, bytes));
}

void SpatialHashTable::FreeDevice() {
  if (d_keys != nullptr) {
    CudaUtils::FreeDevice(d_keys);
    d_keys = nullptr;
  }
  if (d_values != nullptr) {
    CudaUtils::FreeDevice(d_values);
    d_values = nullptr;
  }
}

void SpatialHashTable::Build(const std::vector<Node*>& nodes) {
  // Convert nodes to GPU format
  std::vector<GPUNode> gpu_nodes;
  gpu_nodes.reserve(nodes.size());

  for (const auto* node : nodes) {
    GPUNode gpu_node;
    NodeLoc loc = node->GetLoc();
    gpu_node.x = loc.first;
    gpu_node.y = loc.second;
    gpu_node.layer = node->GetLayerNum();
    gpu_node.global_idx = node->GetGLoc();
    gpu_node.current = node->GetCurrent();
    gpu_node.voltage = node->GetVoltage();
    gpu_nodes.push_back(gpu_node);
  }

  // Allocate hash table (2x size for load factor < 0.5)
  int hash_size = nodes.size() * 2;
  if (hash_size < 1024) hash_size = 1024;  // Minimum size
  Allocate(hash_size);

  // Upload nodes to device
  GPUNode* d_nodes;
  size_t nodes_bytes = gpu_nodes.size() * sizeof(GPUNode);
  d_nodes = static_cast<GPUNode*>(CudaUtils::AllocateDevice(nodes_bytes));
  CudaUtils::CopyToDevice(d_nodes, gpu_nodes.data(), nodes_bytes);

  // Build hash table on GPU using CUDA kernel
  int threads_per_block = 256;
  int blocks = (gpu_nodes.size() + threads_per_block - 1) / threads_per_block;

  // Call the kernel from gpu_gmat.cu
  build_spatial_hash_kernel<<<blocks, threads_per_block>>>(
      d_nodes,
      gpu_nodes.size(),
      d_keys,
      d_values,
      table_size
  );
  CUDA_CHECK_LAST_ERROR();

  // Synchronize and cleanup
  CUDA_CHECK(cudaDeviceSynchronize());
  CudaUtils::FreeDevice(d_nodes);

  num_entries = nodes.size();
}

// =============================================================================
// GPUGMat Implementation
// =============================================================================

GPUGMat::GPUGMat(int num_nodes, int num_c4)
    : d_nodes(nullptr),
      m_node_count(num_nodes),
      m_num_c4(num_c4),
      m_assembly_time_ms(0.0f) {
  // Pre-allocate storage for conductance updates
  // Estimate: each node connects to ~6 neighbors on average
  m_conductance_updates.reserve(num_nodes * 6);
}

GPUGMat::~GPUGMat() {
  if (d_nodes != nullptr) {
    CudaUtils::FreeDevice(d_nodes);
  }

  // Free device matrices
  m_host_coo.FreeDevice();
  m_device_csr.FreeDevice();
}

void GPUGMat::UploadNodes(const std::vector<Node*>& nodes) {
  if (nodes.empty()) {
    throw std::runtime_error("Cannot upload empty node array");
  }

  InitializeNodeArrayInternal(nodes);
}

void GPUGMat::InitializeNodeArrayInternal(const std::vector<Node*>& nodes) {
  // Convert CPU nodes to GPU format
  std::vector<GPUNode> gpu_nodes;
  gpu_nodes.reserve(nodes.size());

  for (const auto* node : nodes) {
    GPUNode gpu_node;
    NodeLoc loc = node->GetLoc();
    gpu_node.x = loc.first;
    gpu_node.y = loc.second;
    gpu_node.layer = node->GetLayerNum();
    gpu_node.global_idx = node->GetGLoc();
    gpu_node.current = node->GetCurrent();
    gpu_node.voltage = node->GetVoltage();
    gpu_nodes.push_back(gpu_node);
  }

  // Allocate and upload to device
  size_t nodes_bytes = gpu_nodes.size() * sizeof(GPUNode);
  d_nodes = static_cast<GPUNode*>(CudaUtils::AllocateDevice(nodes_bytes));
  CudaUtils::CopyToDevice(d_nodes, gpu_nodes.data(), nodes_bytes);

  m_node_count = gpu_nodes.size();
}

void GPUGMat::DownloadNodes(std::vector<class Node*>& nodes) {
  if (d_nodes == nullptr || m_node_count == 0) {
    throw std::runtime_error("No GPU nodes to download");
  }

  // Download from device
  std::vector<GPUNode> gpu_nodes(m_node_count);
  size_t nodes_bytes = m_node_count * sizeof(GPUNode);
  CudaUtils::CopyToHost(gpu_nodes.data(), d_nodes, nodes_bytes);

  // Update CPU nodes with GPU results
  if (gpu_nodes.size() != nodes.size()) {
    throw std::runtime_error("Node count mismatch between CPU and GPU");
  }

  for (size_t i = 0; i < nodes.size(); ++i) {
    Node* cpu_node = nodes[i];
    const GPUNode& gpu_node = gpu_nodes[i];

    cpu_node->SetVoltage(gpu_node.voltage);
    cpu_node->SetCurrent(gpu_node.current);
  }
}

void GPUGMat::AddConductanceUpdates(const std::vector<ConductanceUpdate>& updates) {
  // Add to host-side buffer
  m_conductance_updates.insert(m_conductance_updates.end(),
                               updates.begin(), updates.end());
}

void GPUGMat::ConvertCOOtoCSR(const COOMatrix& coo, CSRMatrix& csr) {
  // This is a placeholder - in the full implementation, this would use
  // cuSPARSE's conversion routines: cusparseXcoo2csr
  //
  // For now, we'll do a simple CPU-side conversion
  //
  // TODO: Replace with GPU-based conversion using cuSPARSE

  if (coo.nnz == 0) {
    throw std::runtime_error("Cannot convert empty COO matrix");
  }

  // Allocate CSR matrix
  csr.num_rows = coo.num_rows;
  csr.num_cols = coo.num_cols;
  csr.nnz = coo.nnz;
  csr.row_ptr.resize(csr.num_rows + 1, 0);
  csr.col_indices.resize(csr.nnz);
  csr.values.resize(csr.nnz);

  // Count non-zeros per row
  for (int i = 0; i < coo.nnz; ++i) {
    int row = coo.row_indices[i];
    csr.row_ptr[row + 1]++;
  }

  // Convert to row pointers
  for (int i = 0; i < csr.num_rows; ++i) {
    csr.row_ptr[i + 1] += csr.row_ptr[i];
  }

  // Fill in column indices and values
  std::vector<int> row_position = csr.row_ptr;
  for (int i = 0; i < coo.nnz; ++i) {
    int row = coo.row_indices[i];
    int col = coo.col_indices[i];
    double val = coo.values[i];

    int pos = row_position[row];
    csr.col_indices[pos] = col;
    csr.values[pos] = val;
    row_position[row]++;
  }
}

int GPUGMat::CreateSpatialHash(const std::vector<Node*>& nodes) {
  // Build spatial hash for O(1) node lookup
  // Hash table size should be ~2x the number of nodes for good performance
  int hash_size = nodes.size() * 2;
  if (hash_size < 1024) hash_size = 1024;

  SpatialHashTable hash_table;
  hash_table.Build(nodes);

  return hash_size;
}

}  // namespace pdnsim
