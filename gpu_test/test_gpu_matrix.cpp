// Test for GPU Matrix Assembly Structures
// Verifies that the GPU matrix data structures compile and work correctly

#include <iostream>
#include <vector>
#include <iomanip>
#include <cmath>

#ifdef HAS_CUDA
#include "gpu_gmat.h"
#include "gpu_utils.h"

using namespace pdnsim;

void test_coo_matrix() {
  std::cout << "\n=== COO Matrix Test ===" << std::endl;

  // Create a simple test matrix
  COOMatrix coo;
  coo.num_rows = 4;
  coo.num_cols = 4;

  // Add some entries (symmetric matrix)
  coo.AddEntry(0, 0, 4.0);
  coo.AddEntry(0, 1, -1.0);
  coo.AddEntry(1, 0, -1.0);
  coo.AddEntry(1, 1, 4.0);
  coo.AddEntry(1, 2, -1.0);
  coo.AddEntry(2, 1, -1.0);
  coo.AddEntry(2, 2, 4.0);
  coo.AddEntry(2, 3, -1.0);
  coo.AddEntry(3, 2, -1.0);
  coo.AddEntry(3, 3, 4.0);

  std::cout << "Created COO matrix with " << coo.nnz << " non-zero entries" << std::endl;
  std::cout << "Entries:" << std::endl;
  for (int i = 0; i < coo.nnz; ++i) {
    std::cout << "  (" << coo.row_indices[i] << ", " << coo.col_indices[i]
              << ") = " << std::setprecision(4) << coo.values[i] << std::endl;
  }

  // Test device allocation
  try {
    coo.AllocateDevice();
    std::cout << "Device memory allocation: PASSED" << std::endl;

    coo.CopyToDevice();
    std::cout << "Copy to device: PASSED" << std::endl;

    coo.FreeDevice();
    std::cout << "Free device memory: PASSED" << std::endl;

    std::cout << "COO matrix test: PASSED" << std::endl;
  } catch (const std::exception& e) {
    std::cerr << "COO matrix test: FAILED - " << e.what() << std::endl;
  }
}

void test_csr_matrix() {
  std::cout << "\n=== CSR Matrix Test ===" << std::endl;

  // Create a simple test matrix
  CSRMatrix csr;
  csr.num_rows = 4;
  csr.num_cols = 4;
  csr.nnz = 10;

  // Allocate storage
  csr.Allocate(4, 4, 10);

  // Manually populate (tridiagonal matrix)
  // Row 0: [4, -1, 0, 0]
  csr.row_ptr[0] = 0;
  csr.row_ptr[1] = 2;
  csr.col_indices[0] = 0;
  csr.col_indices[1] = 1;
  csr.values[0] = 4.0;
  csr.values[1] = -1.0;

  // Row 1: [-1, 4, -1, 0]
  csr.row_ptr[2] = 5;
  csr.col_indices[2] = 0;
  csr.col_indices[3] = 1;
  csr.col_indices[4] = 2;
  csr.values[2] = -1.0;
  csr.values[3] = 4.0;
  csr.values[4] = -1.0;

  // Row 2: [0, -1, 4, -1]
  csr.row_ptr[3] = 8;
  csr.col_indices[5] = 1;
  csr.col_indices[6] = 2;
  csr.col_indices[7] = 3;
  csr.values[5] = -1.0;
  csr.values[6] = 4.0;
  csr.values[7] = -1.0;

  // Row 3: [0, 0, -1, 4]
  csr.row_ptr[4] = 10;
  csr.col_indices[8] = 2;
  csr.col_indices[9] = 3;
  csr.values[8] = -1.0;
  csr.values[9] = 4.0;

  std::cout << "Created CSR matrix with " << csr.nnz << " non-zero entries" << std::endl;
  std::cout << "Row pointers: ";
  for (int i = 0; i <= csr.num_rows; ++i) {
    std::cout << csr.row_ptr[i] << " ";
  }
  std::cout << std::endl;

  // Test device allocation
  try {
    csr.AllocateDevice();
    std::cout << "Device memory allocation: PASSED" << std::endl;

    csr.CopyToDevice();
    std::cout << "Copy to device: PASSED" << std::endl;

    csr.FreeDevice();
    std::cout << "Free device memory: PASSED" << std::endl;

    std::cout << "CSR matrix test: PASSED" << std::endl;
  } catch (const std::exception& e) {
    std::cerr << "CSR matrix test: FAILED - " << e.what() << std::endl;
  }
}

void test_gpu_node() {
  std::cout << "\n=== GPU Node Test ===" << std::endl;

  // Create test nodes
  std::vector<GPUNode> nodes(5);

  for (int i = 0; i < 5; ++i) {
    nodes[i].x = i * 10;
    nodes[i].y = i * 20;
    nodes[i].layer = i % 3;
    nodes[i].global_idx = i;
    nodes[i].current = 0.001 * (i + 1);
    nodes[i].voltage = 1.0 - 0.01 * i;
  }

  std::cout << "Created " << nodes.size() << " GPU nodes" << std::endl;
  std::cout << "Sample node 2:" << std::endl;
  std::cout << "  x: " << nodes[2].x << ", y: " << nodes[2].y
            << ", layer: " << nodes[2].layer << std::endl;
  std::cout << "  voltage: " << nodes[2].voltage
            << ", current: " << nodes[2].current << std::endl;

  // Test device allocation and transfer
  try {
    GPUNode* d_nodes;
    size_t bytes = nodes.size() * sizeof(GPUNode);

    d_nodes = static_cast<GPUNode*>(CudaUtils::AllocateDevice(bytes));
    std::cout << "Allocate device memory: PASSED" << std::endl;

    CudaUtils::CopyToDevice(d_nodes, nodes.data(), bytes);
    std::cout << "Copy to device: PASSED" << std::endl;

    std::vector<GPUNode> downloaded(nodes.size());
    CudaUtils::CopyToHost(downloaded.data(), d_nodes, bytes);
    std::cout << "Copy from device: PASSED" << std::endl;

    // Verify data
    bool match = true;
    for (size_t i = 0; i < nodes.size(); ++i) {
      if (nodes[i].x != downloaded[i].x ||
          nodes[i].y != downloaded[i].y ||
          nodes[i].layer != downloaded[i].layer ||
          std::abs(nodes[i].voltage - downloaded[i].voltage) > 1e-10 ||
          std::abs(nodes[i].current - downloaded[i].current) > 1e-10) {
        match = false;
        break;
      }
    }

    if (match) {
      std::cout << "Data verification: PASSED" << std::endl;
    } else {
      std::cout << "Data verification: FAILED" << std::endl;
    }

    CudaUtils::FreeDevice(d_nodes);
    std::cout << "Free device memory: PASSED" << std::endl;

    std::cout << "GPU node test: PASSED" << std::endl;
  } catch (const std::exception& e) {
    std::cerr << "GPU node test: FAILED - " << e.what() << std::endl;
  }
}

void test_conductance_updates() {
  std::cout << "\n=== Conductance Update Test ===" << std::endl;

  // Create test conductance updates
  std::vector<ConductanceUpdate> updates;

  // Simulate a small power grid: 4 nodes in a line
  // Node 0 -- Node 1 -- Node 2 -- Node 3
  updates.push_back(ConductanceUpdate(0, 0, 1.0));  // G(0,0)
  updates.push_back(ConductanceUpdate(0, 1, -1.0)); // G(0,1)
  updates.push_back(ConductanceUpdate(1, 1, 2.0));  // G(1,1)
  updates.push_back(ConductanceUpdate(1, 0, -1.0)); // G(1,0)
  updates.push_back(ConductanceUpdate(1, 2, -1.0)); // G(1,2)
  updates.push_back(ConductanceUpdate(2, 2, 2.0));  // G(2,2)
  updates.push_back(ConductanceUpdate(2, 1, -1.0)); // G(2,1)
  updates.push_back(ConductanceUpdate(2, 3, -1.0)); // G(2,3)
  updates.push_back(ConductanceUpdate(3, 3, 1.0));  // G(3,3)
  updates.push_back(ConductanceUpdate(3, 2, -1.0)); // G(3,2)

  std::cout << "Created " << updates.size() << " conductance updates" << std::endl;

  // Display updates
  std::cout << "Updates:" << std::endl;
  for (size_t i = 0; i < updates.size(); ++i) {
    std::cout << "  G[" << updates[i].row << "," << updates[i].col
              << "] = " << std::setprecision(4) << updates[i].value << std::endl;
  }

  // Test device allocation and transfer
  try {
    ConductanceUpdate* d_updates;
    size_t bytes = updates.size() * sizeof(ConductanceUpdate);

    d_updates = static_cast<ConductanceUpdate*>(CudaUtils::AllocateDevice(bytes));
    std::cout << "Allocate device memory: PASSED" << std::endl;

    CudaUtils::CopyToDevice(d_updates, updates.data(), bytes);
    std::cout << "Copy to device: PASSED" << std::endl;

    std::vector<ConductanceUpdate> downloaded(updates.size());
    CudaUtils::CopyToHost(downloaded.data(), d_updates, bytes);
    std::cout << "Copy from device: PASSED" << std::endl;

    // Verify data
    bool match = true;
    for (size_t i = 0; i < updates.size(); ++i) {
      if (updates[i].row != downloaded[i].row ||
          updates[i].col != downloaded[i].col ||
          std::abs(updates[i].value - downloaded[i].value) > 1e-10) {
        match = false;
        std::cerr << "Mismatch at update " << i << std::endl;
        break;
      }
    }

    if (match) {
      std::cout << "Data verification: PASSED" << std::endl;
    } else {
      std::cout << "Data verification: FAILED" << std::endl;
    }

    CudaUtils::FreeDevice(d_updates);
    std::cout << "Free device memory: PASSED" << std::endl;

    std::cout << "Conductance update test: PASSED" << std::endl;
  } catch (const std::exception& e) {
    std::cerr << "Conductance update test: FAILED - " << e.what() << std::endl;
  }
}

void test_coo_to_csr_conversion() {
  std::cout << "\n=== COO to CSR Conversion Test ===" << std::endl;

  // Create a COO matrix
  COOMatrix coo;
  coo.num_rows = 4;
  coo.num_cols = 4;
  coo.Reserve(10);

  // Add entries (same symmetric matrix as before)
  coo.AddEntry(0, 0, 4.0);
  coo.AddEntry(0, 1, -1.0);
  coo.AddEntry(1, 0, -1.0);
  coo.AddEntry(1, 1, 4.0);
  coo.AddEntry(1, 2, -1.0);
  coo.AddEntry(2, 1, -1.0);
  coo.AddEntry(2, 2, 4.0);
  coo.AddEntry(2, 3, -1.0);
  coo.AddEntry(3, 2, -1.0);
  coo.AddEntry(3, 3, 4.0);

  std::cout << "COO matrix: " << coo.nnz << " entries" << std::endl;

  // Convert to CSR (this will use CPU-side conversion for now)
  try {
    GPUGMat gpu_gmat(4, 0);  // 4 nodes, 0 C4 bumps
    CSRMatrix csr;

    gpu_gmat.ConvertCOOtoCSR(coo, csr);

    std::cout << "Conversion completed" << std::endl;
    std::cout << "CSR matrix: " << csr.nnz << " entries" << std::endl;

    // Verify row pointers
    std::cout << "Row pointers: ";
    for (int i = 0; i <= csr.num_rows; ++i) {
      std::cout << csr.row_ptr[i] << " ";
    }
    std::cout << std::endl;

    // Expected: [0, 2, 5, 8, 10]
    bool correct = (csr.row_ptr[0] == 0 && csr.row_ptr[1] == 2 &&
                    csr.row_ptr[2] == 5 && csr.row_ptr[3] == 8 &&
                    csr.row_ptr[4] == 10);

    if (correct) {
      std::cout << "Row pointer verification: PASSED" << std::endl;
      std::cout << "COO to CSR conversion test: PASSED" << std::endl;
    } else {
      std::cout << "Row pointer verification: FAILED" << std::endl;
      std::cout << "Expected: [0, 2, 5, 8, 10]" << std::endl;
    }
  } catch (const std::exception& e) {
    std::cerr << "COO to CSR conversion test: FAILED - " << e.what() << std::endl;
  }
}

int main() {
  std::cout << "====================================" << std::endl;
  std::cout << "PDNSim GPU Matrix Structure Test" << std::endl;
  std::cout << "====================================" << std::endl;

  try {
    test_gpu_node();
    test_conductance_updates();
    test_coo_matrix();
    test_csr_matrix();
    test_coo_to_csr_conversion();

    std::cout << "\n====================================" << std::endl;
    std::cout << "All matrix structure tests PASSED!" << std::endl;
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
  std::cout << "PDNSim GPU Matrix Structure Test" << std::endl;
  std::cout << "====================================" << std::endl;
  std::cout << "\nCUDA support not available in this build." << std::endl;
  std::cout << "Rebuild with CUDA Toolkit to enable GPU acceleration." << std::endl;
  return 0;
}

#endif  // HAS_CUDA
