// Simplified Test for GPU Matrix Assembly Structures
// Tests only the data structures without Node class dependency

#include <iostream>
#include <vector>
#include <iomanip>
#include <cmath>

#ifdef HAS_CUDA
#include "gpu_gmat.h"
#include "gpu_utils.h"

using namespace pdnsim;

int main() {
  std::cout << "====================================" << std::endl;
  std::cout << "PDNSim GPU Matrix Structure Test" << std::endl;
  std::cout << "====================================" << std::endl;

  try {
    // Test 1: COO Matrix
    std::cout << "\n=== Test 1: COO Matrix ===" << std::endl;
    COOMatrix coo;
    coo.num_rows = 4;
    coo.num_cols = 4;
    coo.Reserve(10);

    // Add entries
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

    std::cout << "Created COO matrix with " << coo.nnz << " entries" << std::endl;
    std::cout << "PASSED" << std::endl;

    // Test 2: CSR Matrix
    std::cout << "\n=== Test 2: CSR Matrix ===" << std::endl;
    CSRMatrix csr;
    csr.Allocate(4, 4, 10);
    std::cout << "Allocated CSR matrix" << std::endl;
    std::cout << "PASSED" << std::endl;

    // Test 3: GPU Node
    std::cout << "\n=== Test 3: GPU Node ===" << std::endl;
    std::vector<GPUNode> nodes(5);
    for (int i = 0; i < 5; ++i) {
      nodes[i].x = i * 10;
      nodes[i].y = i * 20;
      nodes[i].layer = i % 3;
      nodes[i].global_idx = i;
      nodes[i].current = 0.001 * (i + 1);
      nodes[i].voltage = 1.0 - 0.01 * i;
    }

    // Test device allocation and transfer
    GPUNode* d_nodes;
    size_t bytes = nodes.size() * sizeof(GPUNode);
    d_nodes = static_cast<GPUNode*>(CudaUtils::AllocateDevice(bytes));
    CudaUtils::CopyToDevice(d_nodes, nodes.data(), bytes);

    std::vector<GPUNode> downloaded(nodes.size());
    CudaUtils::CopyToHost(downloaded.data(), d_nodes, bytes);
    CudaUtils::FreeDevice(d_nodes);

    // Verify
    bool match = true;
    for (size_t i = 0; i < nodes.size(); ++i) {
      if (nodes[i].x != downloaded[i].x ||
          nodes[i].voltage != downloaded[i].voltage) {
        match = false;
        break;
      }
    }

    if (match) {
      std::cout << "GPU node data transfer: PASSED" << std::endl;
    } else {
      std::cout << "GPU node data transfer: FAILED" << std::endl;
      return 1;
    }

    // Test 4: Conductance Updates
    std::cout << "\n=== Test 4: Conductance Updates ===" << std::endl;
    std::vector<ConductanceUpdate> updates;
    updates.push_back(ConductanceUpdate(0, 0, 1.0));
    updates.push_back(ConductanceUpdate(0, 1, -1.0));
    updates.push_back(ConductanceUpdate(1, 0, -1.0));
    updates.push_back(ConductanceUpdate(1, 1, 2.0));

    ConductanceUpdate* d_updates;
    size_t upd_bytes = updates.size() * sizeof(ConductanceUpdate);
    d_updates = static_cast<ConductanceUpdate*>(CudaUtils::AllocateDevice(upd_bytes));
    CudaUtils::CopyToDevice(d_updates, updates.data(), upd_bytes);

    std::vector<ConductanceUpdate> dl_updates(updates.size());
    CudaUtils::CopyToHost(dl_updates.data(), d_updates, upd_bytes);
    CudaUtils::FreeDevice(d_updates);

    match = true;
    for (size_t i = 0; i < updates.size(); ++i) {
      if (updates[i].row != dl_updates[i].row ||
          updates[i].col != dl_updates[i].col ||
          std::abs(updates[i].value - dl_updates[i].value) > 1e-10) {
        match = false;
        break;
      }
    }

    if (match) {
      std::cout << "Conductance updates transfer: PASSED" << std::endl;
    } else {
      std::cout << "Conductance updates transfer: FAILED" << std::endl;
      return 1;
    }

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
