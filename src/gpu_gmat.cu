// PDNSim - GPU Accelerated Power Distribution Network Simulator
// CUDA Kernels for Matrix Assembly

#include "gpu_gmat.h"
#include <cuda_runtime.h>

namespace pdnsim {

// =============================================================================
// Spatial Hashing Kernels
// =============================================================================

// Combine x, y, layer into a single hash key
__device__ __host__ int combine_xyz(int x, int y, int layer) {
  // Use bit manipulation for unique keys
  // Format: [layer_bits (8)][x_bits (12)][y_bits (12)]
  constexpr int LAYER_SHIFT = 24;
  constexpr int X_SHIFT = 12;
  return (layer << LAYER_SHIFT) | ((x & 0xFFF) << X_SHIFT) | (y & 0xFFF);
}

// Spatial hash function
__device__ int spatial_hash(int x, int y, int layer, int table_size) {
  int key = combine_xyz(x, y, layer);

  // Multiplicative hash function
  constexpr unsigned int GOLDEN_RATIO_PRIME = 0x9e3779b9;
  unsigned int hash = key * GOLDEN_RATIO_PRIME;
  return hash % table_size;
}

// Build spatial hash table kernel
__global__ void build_spatial_hash_kernel(
    const GPUNode* nodes,
    int num_nodes,
    int* d_keys,
    int* d_values,
    int table_size
) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_nodes) return;

  const GPUNode& node = nodes[idx];
  int hash_val = spatial_hash(node.x, node.y, node.layer, table_size);

  // Linear probing for collision resolution
  int current = hash_val;
  int atomic_key = 0;
  do {
    atomic_key = atomicCAS(&d_keys[current], 0, combine_xyz(node.x, node.y, node.layer));
    if (atomic_key == 0 || atomic_key == combine_xyz(node.x, node.y, node.layer)) {
      d_values[current] = idx;
      break;
    }
    current = (current + 1) % table_size;
  } while (current != hash_val);
}

// =============================================================================
// Matrix Assembly Kernels
// =============================================================================

// Parallel conductance accumulation kernel
// Each thread handles one conductance update
__global__ void accumulate_conductance_coo_kernel(
    const ConductanceUpdate* updates,
    int num_updates,
    int* d_row_indices,
    int* d_col_indices,
    double* d_values
) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_updates) return;

  const ConductanceUpdate& update = updates[idx];

  // Write directly to COO arrays
  d_row_indices[idx] = update.row;
  d_col_indices[idx] = update.col;
  d_values[idx] = update.value;
}

// Symmetric matrix update kernel (for conductance between node pairs)
__global__ void symmetric_conductance_update_kernel(
    const int* node_pairs,      // [N, 2] array of node indices
    const double* conductances, // [N] array of conductance values
    int num_pairs,
    int* d_row_indices,
    int* d_col_indices,
    double* d_values
) {
  int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (pair_idx >= num_pairs) return;

  int node1 = node_pairs[pair_idx * 2];
  int node2 = node_pairs[pair_idx * 2 + 1];
  double cond = conductances[pair_idx];

  // Each connection creates 4 entries in symmetric G matrix:
  // (node1, node1) += G
  // (node1, node2) -= G
  // (node2, node1) -= G
  // (node2, node2) += G

  int base_idx = pair_idx * 4;

  d_row_indices[base_idx + 0] = node1;
  d_col_indices[base_idx + 0] = node1;
  d_values[base_idx + 0] = cond;

  d_row_indices[base_idx + 1] = node1;
  d_col_indices[base_idx + 1] = node2;
  d_values[base_idx + 1] = -cond;

  d_row_indices[base_idx + 2] = node2;
  d_col_indices[base_idx + 2] = node1;
  d_values[base_idx + 2] = -cond;

  d_row_indices[base_idx + 3] = node2;
  d_col_indices[base_idx + 3] = node2;
  d_values[base_idx + 3] = cond;
}

// =============================================================================
// Node Lookup Kernels
// =============================================================================

// Find node index by spatial location
__device__ int find_node_index(
    int x,
    int y,
    int layer,
    const int* d_keys,
    const int* d_values,
    int table_size
) {
  int hash_val = spatial_hash(x, y, layer, table_size);
  int current = hash_val;

  int key = combine_xyz(x, y, layer);
  int num_probes = 0;
  constexpr int MAX_PROBES = 100;

  do {
    int stored_key = d_keys[current];
    if (stored_key == key) {
      return d_values[current];
    }
    if (stored_key == 0) {
      return -1;  // Not found
    }
    current = (current + 1) % table_size;
    num_probes++;
  } while (num_probes < MAX_PROBES);

  return -1;  // Not found after max probes
}

// =============================================================================
// Wire Processing Kernels
// =============================================================================

// Wire segment data structure
struct WireData {
  int x1, y1, layer1;
  int x2, y2, layer2;
  double width;
  double rho;  // Resistivity
};

// Process wire segments and compute conductance
__global__ void process_wires_kernel(
    const WireData* wires,
    int num_wires,
    const int* d_hash_keys,
    const int* d_hash_values,
    int hash_table_size,
    int* d_row_indices,
    int* d_col_indices,
    double* d_values
) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_wires) return;

  const WireData& wire = wires[idx];

  // Find node indices
  int node1_idx = find_node_index(wire.x1, wire.y1, wire.layer1,
                                   d_hash_keys, d_hash_values, hash_table_size);
  int node2_idx = find_node_index(wire.x2, wire.y2, wire.layer2,
                                   d_hash_keys, d_hash_values, hash_table_size);

  if (node1_idx < 0 || node2_idx < 0) {
    // Invalid wire - skip
    return;
  }

  // Calculate conductance: G = width / (rho * length)
  double dx = wire.x2 - wire.x1;
  double dy = wire.y2 - wire.y1;
  double length = sqrt(dx * dx + dy * dy);

  if (length == 0.0) return;  // Skip zero-length wires

  double conductance = wire.width / (wire.rho * length);

  // Write symmetric matrix entries
  int base = idx * 4;

  d_row_indices[base + 0] = node1_idx;
  d_col_indices[base + 0] = node1_idx;
  d_values[base + 0] = conductance;

  d_row_indices[base + 1] = node1_idx;
  d_col_indices[base + 1] = node2_idx;
  d_values[base + 1] = -conductance;

  d_row_indices[base + 2] = node2_idx;
  d_col_indices[base + 2] = node1_idx;
  d_values[base + 2] = -conductance;

  d_row_indices[base + 3] = node2_idx;
  d_col_indices[base + 3] = node2_idx;
  d_values[base + 3] = conductance;
}

// =============================================================================
// Helper Functions (Host-side)
// =============================================================================

// Note: CreateSpatialHash implementation is in gpu_gmat.cpp
// This .cu file contains only CUDA kernels and device-side code

// Parallel conductance update implementation
void GPUGMat::SetConductanceParallel(const std::vector<ConductanceUpdate>& updates) {
  if (updates.empty()) return;

  // Allocate device memory for updates
  ConductanceUpdate* d_updates;
  size_t updates_size = updates.size() * sizeof(ConductanceUpdate);
  CUDA_CHECK(cudaMalloc(&d_updates, updates_size));
  CUDA_CHECK(cudaMemcpy(d_updates, updates.data(), updates_size,
                        cudaMemcpyHostToDevice));

  // Setup COO matrix dimensions for device allocation
  // Updates already contain all matrix entries (extracted from CSC format)
  m_host_coo.num_rows = m_node_count + m_num_c4;
  m_host_coo.num_cols = m_node_count + m_num_c4;
  m_host_coo.nnz = updates.size();
  m_host_coo.row_indices.resize(m_host_coo.nnz);
  m_host_coo.col_indices.resize(m_host_coo.nnz);
  m_host_coo.values.resize(m_host_coo.nnz);

  // Allocate device memory for COO matrix
  m_host_coo.AllocateDevice();

  // Launch kernel to copy updates to COO format
  int threads_per_block = 256;
  int blocks = (updates.size() + threads_per_block - 1) / threads_per_block;

  CudaTimer timer;
  accumulate_conductance_coo_kernel<<<blocks, threads_per_block>>>(
      d_updates,
      updates.size(),
      m_host_coo.d_row_indices,
      m_host_coo.d_col_indices,
      m_host_coo.d_values
  );
  CUDA_CHECK_LAST_ERROR();

  m_assembly_time_ms = timer.Stop();

  // Cleanup
  CUDA_CHECK(cudaFree(d_updates));
}

// Wrapper function for launching build_spatial_hash_kernel
// This is called from gpu_gmat.cpp (C++ code)
extern "C" void pdnsim_build_spatial_hash(
    const GPUNode* nodes,
    int num_nodes,
    int* d_keys,
    int* d_values,
    int table_size
) {
  if (num_nodes == 0) return;

  int threads_per_block = 256;
  int blocks = (num_nodes + threads_per_block - 1) / threads_per_block;

  build_spatial_hash_kernel<<<blocks, threads_per_block>>>(
      nodes,
      num_nodes,
      d_keys,
      d_values,
      table_size
  );
  CUDA_CHECK_LAST_ERROR();
  CUDA_CHECK(cudaDeviceSynchronize());
}

}  // namespace pdnsim
