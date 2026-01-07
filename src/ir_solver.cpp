// GPU Assembly Implementation for IRSolver
// This file contains the GPU-accelerated matrix assembly code

#ifdef HAS_CUDA

#include "ir_solver.h"
#include "gpu_utils.h"
#include "gpu_config.h"
#include <iostream>
#include <vector>

using namespace pdnsim;

// =============================================================================
// GPU Assembly Implementation
// =============================================================================

//! Function to convert CPU GMat to GPU format
void IRSolver::ConvertGMatToGPU()
{
  if (m_Gmat == nullptr) {
    std::cerr << "ERROR: CPU GMat is null" << std::endl;
    return;
  }

  std::cout << "INFO: Converting GMat to GPU format..." << std::endl;

  try {
    // Get all nodes from CPU GMat
    std::vector<Node*> nodes = m_Gmat->GetAllNodes();
    int num_nodes = nodes.size();
    int num_c4 = m_C4Nodes.size();

    std::cout << "INFO: Nodes: " << num_nodes << ", C4 bumps: " << num_c4 << std::endl;

    // Create GPU matrix
    if (m_gpu_gmat != nullptr) {
      delete m_gpu_gmat;
    }
    m_gpu_gmat = new GPUGMat(num_nodes, num_c4);

    // Upload nodes to GPU
    m_gpu_gmat->UploadNodes(nodes);
    std::cout << "INFO: Uploaded " << num_nodes << " nodes to GPU" << std::endl;

    // Collect conductance entries from CPU DOK matrix
    std::vector<ConductanceUpdate> updates;
    CscMatrix* csc_matrix = m_Gmat->GetGMat();

    if (csc_matrix != nullptr && csc_matrix->nnz > 0) {
      std::cout << "INFO: Collecting " << csc_matrix->nnz
                << " conductance entries from CPU matrix" << std::endl;

      // Convert CSC to conductance updates
      // CSC format: row_idx[], col_ptr[], values[]
      for (int col = 0; col < csc_matrix->num_cols; ++col) {
        int row_start = csc_matrix->col_ptr[col];
        int row_end = csc_matrix->col_ptr[col + 1];

        for (int idx = row_start; idx < row_end; ++idx) {
          int row = csc_matrix->row_idx[idx];
          double val = csc_matrix->values[idx];

          // Only add significant conductances
          if (std::abs(val) > 1e-15) {
            updates.push_back(ConductanceUpdate(row, col, val));
          }
        }
      }

      std::cout << "INFO: Collected " << updates.size()
                << " conductance updates" << std::endl;
    }

    // Perform parallel assembly on GPU
    if (!updates.empty()) {
      m_gpu_gmat->SetConductanceParallel(updates);
      std::cout << "INFO: GPU assembly completed in "
                << m_gpu_gmat->GetAssemblyTime() << " ms" << std::endl;
    }

  } catch (const std::exception& e) {
    std::cerr << "ERROR: GPU conversion failed: " << e.what() << std::endl;
    // Fall back to CPU
    m_use_gpu_assembly = false;
  }
}

//! Function to create G matrix on GPU (alternative path)
void IRSolver::CreateGmatGPU()
{
  std::cout << "INFO: Creating G matrix on GPU..." << std::endl;

  // For now, we still use CPU to create the node structure
  // because it requires complex geometric calculations
  // The GPU is used for the actual matrix assembly

  // TODO: Future enhancement - move node creation to GPU as well
  // This would require:
  // 1. GPU-friendly wire/via data structures
  // 2. Spatial hashing for node lookup
  // 3. Parallel node creation kernel

  std::cout << "WARNING: Full GPU node creation not yet implemented" << std::endl;
  std::cout << "         Falling back to hybrid CPU/GPU approach" << std::endl;

  // Use CPU for node creation, then convert to GPU
  CreateGmat();

  // Convert to GPU format
  ConvertGMatToGPU();
}

#endif  // HAS_CUDA

// GPU Assembly Implementation for IRSolver
// This file contains the GPU-accelerated matrix assembly code

#ifdef HAS_CUDA

#include "gpu_utils.h"
#include "gpu_config.h"
#include <iostream>
#include <vector>

using namespace pdnsim;

//! Function to convert CPU GMat to GPU format
void IRSolver::ConvertGMatToGPU()
{
  if (m_Gmat == nullptr) {
    std::cerr << "ERROR: CPU GMat is null" << std::endl;
    return;
  }

  std::cout << "INFO: Converting GMat to GPU format..." << std::endl;

  try {
    // Get all nodes from CPU GMat
    std::vector<Node*> nodes = m_Gmat->GetAllNodes();
    int num_nodes = nodes.size();
    int num_c4 = m_C4Nodes.size();

    std::cout << "INFO: Nodes: " << num_nodes << ", C4 bumps: " << num_c4 << std::endl;

    // Create GPU matrix
    if (m_gpu_gmat != nullptr) {
      delete m_gpu_gmat;
    }
    m_gpu_gmat = new GPUGMat(num_nodes, num_c4);

    // Upload nodes to GPU
    m_gpu_gmat->UploadNodes(nodes);
    std::cout << "INFO: Uploaded " << num_nodes << " nodes to GPU" << std::endl;

    // Collect conductance entries from CPU DOK matrix
    std::vector<pdnsim::ConductanceUpdate> updates;
    CscMatrix* csc_matrix = m_Gmat->GetGMat();

    if (csc_matrix != nullptr && csc_matrix->nnz > 0) {
      std::cout << "INFO: Collecting " << csc_matrix->nnz
                << " conductance entries from CPU matrix" << std::endl;

      // Convert CSC to conductance updates
      // CSC format: row_idx[], col_ptr[], values[]
      for (int col = 0; col < csc_matrix->num_cols; ++col) {
        int row_start = csc_matrix->col_ptr[col];
        int row_end = csc_matrix->col_ptr[col + 1];

        for (int idx = row_start; idx < row_end; ++idx) {
          int row = csc_matrix->row_idx[idx];
          double val = csc_matrix->values[idx];

          // Only add significant conductances
          if (std::abs(val) > 1e-15) {
            updates.push_back(pdnsim::ConductanceUpdate(row, col, val));
          }
        }
      }

      std::cout << "INFO: Collected " << updates.size()
                << " conductance updates" << std::endl;
    }

    // Perform parallel assembly on GPU
    if (!updates.empty()) {
      m_gpu_gmat->SetConductanceParallel(updates);
      std::cout << "INFO: GPU assembly completed in "
                << m_gpu_gmat->GetAssemblyTime() << " ms" << std::endl;
    }

  } catch (const std::exception& e) {
    std::cerr << "ERROR: GPU conversion failed: " << e.what() << std::endl;
    // Fall back to CPU
    m_use_gpu_assembly = false;
  }
}

//! Function to create G matrix on GPU (alternative path)
void IRSolver::CreateGmatGPU()
{
  std::cout << "INFO: Creating G matrix on GPU..." << std::endl;

  // For now, we still use CPU to create the node structure
  // because it requires complex geometric calculations
  // The GPU is used for the actual matrix assembly

  // TODO: Future enhancement - move node creation to GPU as well
  // This would require:
  // 1. GPU-friendly wire/via data structures
  // 2. Spatial hashing for node lookup
  // 3. Parallel node creation kernel

  std::cout << "WARNING: Full GPU node creation not yet implemented" << std::endl;
  std::cout << "         Falling back to hybrid CPU/GPU approach" << std::endl;

  // Use CPU for node creation, then convert to GPU
  CreateGmat();

  // Convert to GPU format
  ConvertGMatToGPU();
}

#endif  // HAS_CUDA
