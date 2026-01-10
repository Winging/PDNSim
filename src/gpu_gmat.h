// PDNSim - GPU Accelerated Power Distribution Network Simulator
// GPU Matrix Structures Header

#ifndef PDNSIM_GPU_GMAT_H_
#define PDNSIM_GPU_GMAT_H_

#include "gpu_utils.h"
#include <vector>
#include <map>

// Forward declaration of global Node class
class Node;

namespace pdnsim {

// Forward declaration (use in .cpp files instead for better compilation)
// class Node;

// GPU-friendly node structure (SOA - Structure of Arrays for better coalescing)
struct GPUNode {
  int x;           // X coordinate
  int y;           // Y coordinate
  int layer;       // Layer number
  int global_idx;  // Global index in G matrix
  double current;  // Current source
  double voltage;  // Voltage solution

  __host__ __device__ GPUNode()
      : x(0), y(0), layer(0), global_idx(-1), current(0.0), voltage(0.0) {}

  __host__ __device__ GPUNode(int x_, int y_, int layer_, int idx_)
      : x(x_), y(y_), layer(layer_), global_idx(idx_), current(0.0), voltage(0.0) {}
};

// Conductance update record (for parallel assembly)
struct ConductanceUpdate {
  int row;      // Row index in G matrix
  int col;      // Column index in G matrix
  double value; // Conductance value

  __host__ __device__ ConductanceUpdate() : row(0), col(0), value(0.0) {}

  __host__ __device__ ConductanceUpdate(int r, int c, double v)
      : row(r), col(c), value(v) {}
};

// COO (Coordinate) format matrix - GPU-friendly for parallel construction
struct COOMatrix {
  int num_rows;
  int num_cols;
  int nnz;                      // Number of non-zero elements
  std::vector<int> row_indices; // Row indices
  std::vector<int> col_indices; // Column indices
  std::vector<double> values;   // Non-zero values

  // Device pointers (allocated on GPU)
  int* d_row_indices;
  int* d_col_indices;
  double* d_values;

  COOMatrix()
      : num_rows(0), num_cols(0), nnz(0),
        d_row_indices(nullptr), d_col_indices(nullptr), d_values(nullptr) {}

  ~COOMatrix() {
    // Device memory should be freed manually via FreeDevice()
  }

  void Reserve(int max_nnz) {
    row_indices.reserve(max_nnz);
    col_indices.reserve(max_nnz);
    values.reserve(max_nnz);
  }

  void AddEntry(int row, int col, double value) {
    row_indices.push_back(row);
    col_indices.push_back(col);
    values.push_back(value);
    nnz++;
  }

  // Allocate device memory
  void AllocateDevice();

  // Copy to device
  void CopyToDevice();

  // Free device memory
  void FreeDevice();

  // Clear host data
  void Clear() {
    row_indices.clear();
    col_indices.clear();
    values.clear();
    nnz = 0;
  }
};

// CSR (Compressed Sparse Row) format matrix - better for GPU SpMV
struct CSRMatrix {
  int num_rows;
  int num_cols;
  int nnz;
  std::vector<int> row_ptr;     // Row pointers
  std::vector<int> col_indices; // Column indices
  std::vector<double> values;   // Non-zero values

  // Device pointers
  int* d_row_ptr;
  int* d_col_indices;
  double* d_values;

  CSRMatrix()
      : num_rows(0), num_cols(0), nnz(0),
        d_row_ptr(nullptr), d_col_indices(nullptr), d_values(nullptr) {}

  ~CSRMatrix() {
    // Device memory should be freed manually via FreeDevice()
  }

  void Allocate(int rows, int cols, int nonzeros) {
    num_rows = rows;
    num_cols = cols;
    nnz = nonzeros;
    row_ptr.resize(rows + 1);
    col_indices.resize(nnz);
    values.resize(nnz);
  }

  // Allocate device memory
  void AllocateDevice();

  // Copy to device
  void CopyToDevice();

  // Free device memory
  void FreeDevice();
};

// GPU Matrix class - manages GPU-side matrix assembly and storage
class GPUGMat {
public:
  GPUGMat(int num_nodes, int num_c4);
  ~GPUGMat();

  // Node management
  void UploadNodes(const std::vector<::Node*>& nodes);
  void DownloadNodes(std::vector<::Node*>& nodes);
  GPUNode* GetDeviceNodes() { return d_nodes; }
  int GetNodeCount() const { return m_node_count; }

  // Matrix assembly (parallel on GPU)
  void SetConductanceParallel(const std::vector<ConductanceUpdate>& updates);
  void AddConductanceUpdates(const std::vector<ConductanceUpdate>& updates);

  // Matrix conversion
  void ConvertCOOtoCSR(const COOMatrix& coo, CSRMatrix& csr);

  // Get device data
  const CSRMatrix& GetDeviceMatrix() const { return m_device_csr; }

  // Statistics
  float GetAssemblyTime() const { return m_assembly_time_ms; }

private:
  // Node data
  GPUNode* d_nodes;              // Device array of nodes
  int m_node_count;              // Number of nodes
  int m_num_c4;                  // Number of C4 bumps

  // Matrix data
  COOMatrix m_host_coo;          // COO matrix on host (for assembly)
  CSRMatrix m_device_csr;        // CSR matrix on device (for solving)

  // Temporary storage for conductance updates
  std::vector<ConductanceUpdate> m_conductance_updates;

  // Timing
  float m_assembly_time_ms;

  // Helper methods
  void InitializeNodeArrayInternal(const std::vector<::Node*>& nodes);
  void CreateSpatialHash(const std::vector<::Node*>& nodes);
};

// Spatial hash table for O(1) node lookup on GPU
struct SpatialHashTable {
  int* d_keys;      // Hash keys (x, y, layer combined)
  int* d_values;    // Node indices
  int table_size;   // Size of hash table
  int num_entries;  // Number of entries

  SpatialHashTable()
      : d_keys(nullptr), d_values(nullptr), table_size(0), num_entries(0) {}

  ~SpatialHashTable() {
    // Device memory should be freed manually
  }

  void Allocate(int size);
  void FreeDevice();
  void Build(const std::vector<::Node*>& nodes);
};

}  // namespace pdnsim

#endif  // PDNSIM_GPU_GMAT_H_
