/*
BSD 3-Clause License

Copyright (c) 2020, The Regents of the University of Minnesota

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#include <vector>
#include <iostream>
#include "gmat.h"
#include "node.h"

using namespace std;

//! Function to return a pointer to the node with a index
/*!
     \param t_node Node index number
     \return Pointer to the node in the matrix
*/
Node* GMat::GetNode(NodeIdx t_node)
{
  if (0 <= t_node && m_n_nodes > t_node) {
    return m_G_mat_nodes[t_node];
  } else {
    return nullptr;
  }
}


//! Function to return a pointer to the node with a index
/*!
     \param t_x x location coordinate
     \param t_y y location coordinate
     \param t_l layer number
     \return Pointer to the node in the matrix
*/
Node* GMat::GetNode(int t_x, int t_y, int t_l, bool t_nearest /*=false*/)
{
  NodeMap& layer_map = m_layer_maps[t_l];
  if (t_l != 1 && t_nearest == false ) {
    NodeMap::iterator x_itr = layer_map.find(t_x);
    if (x_itr != layer_map.end()) {
      map<int, Node*>::iterator y_itr = x_itr->second.find(t_y);
      if (y_itr != x_itr->second.end()) {
        return y_itr->second;
      } else {
        cout << "ERROR: Node location lookup error for y"<<endl;
        return nullptr;
      }
    } else {
      cout << "ERROR: Node location lookup error for x"<<endl;
      return nullptr;
    }
  } else {
    NodeMap::iterator        x_itr = layer_map.lower_bound(t_x);
    vector<pair<int, Node*>> node_dist_vector;

    // Handle empty map case
    if (layer_map.empty()) {
      cout << "ERROR: No nodes found on layer " << t_l << endl;
      return nullptr;
    }

    if (layer_map.size() == 1 || x_itr == layer_map.end()
        || x_itr == layer_map.begin()) {
      if (layer_map.size() == 1) {
        x_itr = layer_map.begin();
      } else if (x_itr == layer_map.end()) {
        x_itr = prev(x_itr);
      } else {  // do nothing as x_itr has the correct value
      }
      return NearestYNode(x_itr, t_y);

    } else {
      NodeMap::iterator x_prev;
      x_prev            = prev(x_itr);
      Node*   node1     = NearestYNode(x_itr, t_y);
      Node*   node2     = NearestYNode(x_prev, t_y);
      NodeLoc node1_loc = node1->GetLoc();
      NodeLoc node2_loc = node2->GetLoc();
      int     dist1 = abs(node1_loc.first - t_x) + abs(node1_loc.second - t_y);
      int     dist2 = abs(node2_loc.first - t_x) + abs(node2_loc.second - t_y);
      if (dist1 < dist2) {
        return node1;
      } else {
        return node2;
      }
    }
  }
}


//! Function to add a node to the matrix
/*!
 * Directly updates the G matrix 
     \param t_node Node index
     \param t_node Node pointer
     \param t_l layer number
     \return nothing
*/
void GMat::SetNode(NodeIdx t_node_loc, Node* t_node)
{
  if (0 <= t_node_loc && m_n_nodes > t_node_loc) {
    t_node->SetGLoc(t_node_loc);
    m_G_mat_nodes[t_node_loc] = t_node;
  }
}


//! Function to add a node to the matrix
/*!
 * Directly updates the G node vector 
     \param t_node Location to insert the node
     \return nothing
*/
void GMat::InsertNode(Node* t_node)
{
  t_node->SetGLoc(m_n_nodes);
  int      layer                           = t_node->GetLayerNum();
  NodeLoc  nodeLoc                         = t_node->GetLoc();
  NodeMap& layer_map                       = m_layer_maps[layer];
  layer_map[nodeLoc.first][nodeLoc.second] = t_node;
  m_G_mat_nodes.push_back(t_node);
  m_n_nodes++;
}



//! Function to create a node
/*!
     \param t_x Node index
     \param t_y Node pointer
     \param t_l layer number
     \param t_bBox layer number
     \return Pointer to the created node
*/
Node* GMat::SetNode(int t_x, int t_y, int t_layer, BBox t_bBox)
{
  NodeMap& layer_map = m_layer_maps[t_layer];
  if (layer_map.empty()) {
    Node* node = new Node();
    node->SetLoc(t_x, t_y, t_layer);
    node->UpdateMaxBbox(t_bBox.first, t_bBox.second);
    InsertNode(node);
    return (node);
  }
  NodeMap::iterator x_itr = layer_map.find(t_x);
  if (x_itr != layer_map.end()) {
    map<int, Node*>::iterator y_itr = x_itr->second.find(t_y);
    if (y_itr != x_itr->second.end()) {
      Node* node = y_itr->second;
      node->UpdateMaxBbox(t_bBox.first, t_bBox.second);
      return (node);
    } else {
      Node* node = new Node();
      node->SetLoc(t_x, t_y, t_layer);
      node->UpdateMaxBbox(t_bBox.first, t_bBox.second);
      InsertNode(node);
      return (node);
    }

  } else {
    Node* node = new Node();
    node->SetLoc(t_x, t_y, t_layer);
    node->UpdateMaxBbox(t_bBox.first, t_bBox.second);
    InsertNode(node);
    return (node);
  }
}



//! Function to print the G matrix
void GMat::Print()
{
  std::cout << "GMat obj, with " << m_n_nodes << " nodes\n";
  for (NodeIdx i = 0; i < m_n_nodes; i++) {
    Node* node_ptr = m_G_mat_nodes[i];
    if (node_ptr != nullptr) {
      node_ptr->Print();
    }
  }
}



//! Function to set conductance values in the G matrix
/*!
 * Directly updates the G matrix 
     \param t_node1 Node pointer 1
     \param t_node2 Node pointer 2
     \param t_cond conductance value to be added between node 1 and 2
     \return nothing
*/
void GMat::SetConductance(Node* t_node1, Node* t_node2, double t_cond)
{
  NodeIdx node1_r = t_node1->GetGLoc();
  NodeIdx node2_r = t_node2->GetGLoc();
  double node11_cond = GetConductance(node1_r, node1_r);
  double node22_cond = GetConductance(node2_r, node2_r);
  double node12_cond = GetConductance(node1_r, node2_r);
  double node21_cond = GetConductance(node2_r, node1_r);
  UpdateConductance(node1_r, node1_r, node11_cond + t_cond);
  UpdateConductance(node2_r, node2_r, node22_cond + t_cond);
  UpdateConductance(node1_r, node2_r, node12_cond - t_cond);
  UpdateConductance(node2_r, node1_r, node21_cond - t_cond);
}


//! Function to initialize the Dictionary of keys (DOK) matrix
/*! Based on the size of the G matrix 
 * initialize the number of rows and columns
*/
void GMat::InitializeGmatDok(int t_numC4)
{
  if (m_n_nodes <= 0) {
    cout << "ERROR: no nodes in object initialization stopped.\n";
    exit(1);
  } else {
    m_G_mat_dok.num_cols = m_n_nodes + t_numC4;
    m_G_mat_dok.num_rows = m_n_nodes + t_numC4;
  }
}


//! Function that returns the number of nodes in the G matrix
NodeIdx GMat::GetNumNodes()
{  // debug
  return m_n_nodes;
}



//! Function to return a pointer to the G matrix in CSC format 
CscMatrix* GMat::GetGMat()
{  // Nodes debug
  return &m_G_mat_csc;
}


//! Function that gets the value of the conductance of the stripe and 
//updates the G matrix
/*!
 * Directly updates the G matrix 
     \param t_l Layer number
     \param layer_dir  Direction of the layer
     \param t_x_min Lower left x location
     \param t_x_max Upper right x location
     \param t_y_min Lower left y location
     \param t_y_max Upper right y location
     \return nothing
*/
void GMat::GenerateStripeConductance(int                        t_l,
                                     odb::dbTechLayerDir::Value layer_dir,
                                     int                        t_x_min,
                                     int                        t_x_max,
                                     int                        t_y_min,
                                     int                        t_y_max,
                                     double                     t_rho)
{
  NodeMap& layer_map = m_layer_maps[t_l];
  if (layer_dir == odb::dbTechLayerDir::Value::HORIZONTAL) {
    NodeMap::iterator x_itr;
    NodeMap::iterator x_prev;
    int               y_loc = (t_y_min + t_y_max) / 2;
    int               i     = 0;
    for (x_itr = layer_map.lower_bound(t_x_min);
         x_itr->first <= t_x_max && x_itr != layer_map.end();
         ++x_itr) {
      if ((x_itr->second).find(y_loc) == (x_itr->second).end()) {
        continue;
      }
      if (i == 0) {
        i = 1;
      } else {
        Node* node1 = (x_itr->second).at(y_loc);
        Node*  node2  = (x_prev->second).at(y_loc);
        int    width  = t_y_max - t_y_min;
        int    length = x_itr->first - x_prev->first;
        double cond   = GetConductivity(width, length, t_rho);
        SetConductance(node1, node2, cond);
      }
      x_prev = x_itr;
    }
  } else {
    int                       x_loc = (t_x_min + t_x_max) / 2;
    map<int, Node*>           y_map = layer_map.at(x_loc);
    map<int, Node*>::iterator y_itr;
    map<int, Node*>::iterator y_prev;
    int                       i = 0;
    for (y_itr = y_map.lower_bound(t_y_min);
         y_itr->first <= t_y_max && y_itr != y_map.end();
         ++y_itr) {
      if (i == 0) {
        i = 1;
      } else {
        Node*  node1  = y_itr->second;
        Node*  node2  = y_prev->second;
        int    width  = t_x_max - t_x_min;
        int    length = y_itr->first - y_prev->first;
        double cond   = GetConductivity(width, length, t_rho);
        SetConductance(node1, node2, cond);
      }
      y_prev = y_itr;
    }
  }
}
//! Function that gets the locations of nodes to connect RDL vias
/*!
 * Directly updates the G matrix 
     \param t_l Layer number
     \param layer_dir  Direction of the layer
     \param t_x_min Lower left x location
     \param t_x_max Upper right x location
     \param t_y_min Lower left y location
     \param t_y_max Upper right y location
     \return std::vector<Node*> 
*/
std::vector<Node*> GMat::GetRDLNodes(int t_l,
              odb::dbTechLayerDir::Value layer_dir,
              int                        t_x_min,
              int                        t_x_max,
              int                        t_y_min,
              int                        t_y_max)
{
  std::vector<Node*> RDLNodes;
  NodeMap& layer_map = m_layer_maps[t_l];
  NodeLoc node_loc;
  Node* node1;
  Node* node2;
  if (layer_dir == odb::dbTechLayerDir::Value::HORIZONTAL) {
    int y_loc = (t_y_min + t_y_max) / 2;
    node1 = GetNode(t_x_min,y_loc,t_l,true);
    node_loc = node1->GetLoc();
    int x1 = node_loc.first;
    node2 = GetNode(t_x_max,y_loc,t_l,true);
    node_loc = node2->GetLoc();
    int x2 = node_loc.first;
    map<int, Node*>           y_map = layer_map.at(x1);
    map<int, Node*>::iterator y_itr;
    for (y_itr = y_map.lower_bound(t_y_min);
         y_itr->first <= t_y_max && y_itr != y_map.end();
         ++y_itr) {
      node1  = y_itr->second;
      //node1->Print();
      RDLNodes.push_back(node1);
    }
    y_map = layer_map.at(x2);
    for (y_itr = y_map.lower_bound(t_y_min);
         y_itr->first <= t_y_max && y_itr != y_map.end();
         ++y_itr) {
      node2  = y_itr->second;
      //node2->Print();
      RDLNodes.push_back(node2);
    }
  } else {
    int x_loc = (t_x_min + t_x_max) / 2;
    node1 = GetNode(x_loc,t_y_min,t_l,true);
    node_loc = node1->GetLoc();
    int y1 = node_loc.second;
    node2 = GetNode(x_loc,t_y_max,t_l,true);
    node_loc = node2->GetLoc();
    int y2 = node_loc.second;
    NodeMap::iterator x_itr;
    for (x_itr = layer_map.lower_bound(t_x_min);
         x_itr->first <= t_x_max && x_itr != layer_map.end();
         ++x_itr) {
      node1 = (x_itr->second).at(y1);
      node2  = (x_itr->second).at(y2);
      RDLNodes.push_back(node1);
      RDLNodes.push_back(node2);
    }
  }
  return RDLNodes;
}

//! Function which add the values in the G matrix for the 
// voltage sources in MNA
/*!
 * Directly updates the G matrix 
     \param t_loc Location of the C4 bump
     \param t_C4Num  C4 bump number
     \return nothing
*/
void GMat::AddC4Bump(int t_loc, int t_C4Num)
{
  UpdateConductance(t_loc, t_C4Num + m_n_nodes, 1);
  UpdateConductance(t_C4Num + m_n_nodes, t_loc, 1);
  // Note: No diagonal entry for C4 nodes - this is correct MNA formulation
  // SuperLU handles this structure properly, even though Eigen struggles with it
}

//! Function to initialize G matrix for pure Nodal Analysis (Schur complement)
/*!
 * This method implements Schur complement to eliminate voltage source constraint rows
 * from the MNA formulation, resulting in a symmetric positive definite (SPD) matrix
 * suitable for PCG solver.
 *
 * MNA System structure:
 *   [G_nn  G_nc][V_n] = [J_n]
 *   [G_cn  0  ][V_c]   [V_c]
 *   Where: V_n = unknown node voltages
 *          V_c = C4 node voltages (will be eliminated)
 *          G_nc = G_cn^T (connections from C4 nodes to grid)
 *          V_c = C4 voltage sources (known)
 *
 * Schur complement:
 *   From second row: G_cn * V_n + 0 * V_c = V_c_source
 *   This implies: This is not the correct formulation.
 *
 * Actually, in MNA with voltage sources:
 *   [G   C^T][V]   = [J]
 *   [C    0  ][I_c4]   [V_c4]
 *   Where C is the incidence matrix for voltage sources
 *         I_c4 is the current through voltage sources
 *
 * After eliminating I_c4 (it's not in the final solution):
 *   We solve: G*V = J where C4 nodes have known voltages
 *
 * The correct approach:
 *   1. Identify C4 nodes (known voltages)
 *   2. Separate matrix into:
 *      - G_uu: unknown-to-unknown conductances
 *      - G_ku: known-to-unknown conductances
 *      - G_kk: known-to-known conductances (diagonal)
 *   3. Apply Schur complement: S = G_uu
 *   4. Modify RHS: J_u' = J_u - G_ku^T * V_k (where V_k are known voltages)
 *
 * \param c4_nodes Vector of (node_idx, voltage) pairs for C4 bumps
 */
void GMat::InitializeGmatNodalAnalysis(const std::vector<std::pair<NodeIdx, double>>& c4_nodes)
{
  m_c4_nodes = c4_nodes;
  m_num_c4_nodes = c4_nodes.size();

  std::cout << "INFO: Schur Complement initialization:" << std::endl;
  std::cout << "  Total nodes: " << m_n_nodes << std::endl;
  std::cout << "  Known voltage nodes (C4): " << c4_nodes.size() << std::endl;

  // Save original matrix before modification
  m_original_G_mat_dok = m_G_mat_dok;

  // Create set of known voltage nodes for fast lookup
  std::set<NodeIdx> known_nodes;
  for (const auto& c4_pair : c4_nodes) {
    known_nodes.insert(c4_pair.first);
  }

  // Create node mappings
  m_node_remap.clear();
  m_node_remap.resize(m_n_nodes, -1);
  m_inv_node_remap.clear();

  NodeIdx unknown_count = 0;
  for (NodeIdx i = 0; i < m_n_nodes; ++i) {
    if (known_nodes.find(i) == known_nodes.end()) {
      m_node_remap[i] = unknown_count;
      m_inv_node_remap.push_back(i);
      unknown_count++;
    }
  }

  std::cout << "  Unknown nodes: " << unknown_count << std::endl;

  // Build reduced conductance matrix (Schur complement)
  // S = G_uu (unknown-to-unknown conductances)
  // But we need to adjust diagonals for nodes connected to C4
  DokMatrix reduced_mat;
  reduced_mat.num_cols = unknown_count;
  reduced_mat.num_rows = unknown_count;

  // Debug: Print C4 connections
  std::cout << "  C4 node connections:" << std::endl;
  for (const auto& c4_pair : m_c4_nodes) {
    NodeIdx c4_idx = c4_pair.first;
    std::cout << "    C4 node " << c4_idx << " connects to: ";
    // Find all connections to this C4 node
    for (const auto& entry : m_original_G_mat_dok.values) {
      NodeIdx col = entry.first.first;
      NodeIdx row = entry.first.second;
      if ((col == c4_idx || row == c4_idx) && col != row) {
        NodeIdx other = (col == c4_idx) ? row : col;
        std::cout << other << " ";
      }
    }
    std::cout << std::endl;
  }

  // Copy unknown-to-unknown conductances
  for (const auto& entry : m_G_mat_dok.values) {
    NodeIdx orig_col = entry.first.first;
    NodeIdx orig_row = entry.first.second;
    double value = entry.second;

    int new_col = m_node_remap[orig_col];
    int new_row = m_node_remap[orig_row];

    // Only include unknown-to-unknown entries
    if (new_col >= 0 && new_row >= 0) {
      GMatLoc new_key = std::make_pair(new_col, new_row);
      reduced_mat.values[new_key] = value;
    }
  }

  // Replace the DOK matrix with reduced one
  m_G_mat_dok = reduced_mat;

  std::cout << "  Reduced matrix size: " << unknown_count << " x " << unknown_count << std::endl;
  std::cout << "  Reduced matrix NNZ: " << reduced_mat.values.size() << std::endl;

  // Debug: Print some matrix values
  std::cout << "  Sample reduced matrix values:" << std::endl;
  int count = 0;
  for (const auto& entry : reduced_mat.values) {
    if (count++ < 10) {
      std::cout << "    (" << entry.first.first << "," << entry.first.second
                << ") = " << entry.first.second << std::endl;
    }
  }

  std::cout << "  Matrix is now SPD (Schur complement applied)" << std::endl;
}

//! Function to add Norton equivalent conductance
/*!
 * Adds conductance from a node to ground using Norton equivalent formulation.
 * This is used for GPU solver to make the matrix symmetric positive definite (SPD).
 *
 * \param t_loc Node location (row/column index in the matrix)
 * \param t_conductance Conductance value to add to diagonal
 */
void GMat::AddNortonConductance(int t_loc, double t_conductance)
{
  UpdateConductance(t_loc, t_loc, t_conductance);
}


//! Function which converts the DOK matrix into CSC format in a sparse method
/*!
*/
void GMat::GenerateCSCMatrix()
{
  m_G_mat_csc.num_cols = m_G_mat_dok.num_cols;
  m_G_mat_csc.num_rows = m_G_mat_dok.num_rows;
  m_G_mat_csc.nnz      = 0;

  for (NodeIdx col = 0; col < m_G_mat_csc.num_cols; ++col) {
    m_G_mat_csc.col_ptr.push_back(m_G_mat_csc.nnz);
    map<GMatLoc, double>::iterator it;
    map<GMatLoc, double>::iterator it_lower
        = m_G_mat_dok.values.lower_bound(make_pair(col, 0));
    map<GMatLoc, double>::iterator it_upper
        = m_G_mat_dok.values.upper_bound(make_pair(col, m_G_mat_csc.num_rows));
    for (it = it_lower; it != it_upper; ++it) {
      m_G_mat_csc.values.push_back(it->second);           // push back value
      m_G_mat_csc.row_idx.push_back((it->first).second);  // push back row idx
      m_G_mat_csc.nnz++;
    }
  }
  m_G_mat_csc.col_ptr.push_back(m_G_mat_csc.nnz);
}

//! Function to generate adjusted RHS current vector for Schur complement
/*!
 * For Schur complement, we need to adjust the RHS vector to account for
 * known voltage nodes. The adjusted RHS is:
 *   J_u' = J_u - G_uk * V_k
 * where:
 *   J_u = current at unknown nodes
 *   G_uk = conductance from unknown to known nodes (off-diagonal entries, negative in matrix)
 *   V_k = known voltages at C4 nodes
 *
 * In the matrix, off-diagonal entry G_uk[i,k] = -conductance
 * So: J_u'[i] = J_u[i] - sum(G_uk[i,k] * V_k) for all known k
 *                = J_u[i] - sum((-conductance_ik) * V_k)
 *                = J_u[i] + sum(conductance_ik * V_k)
 *
 * \param original_J Original current source vector
 * \return Adjusted RHS vector for reduced system
 */
std::vector<double> GMat::GenerateRHSNodalAnalysis(const std::vector<double>& original_J) const
{
  std::vector<double> rhs;
  rhs.reserve(m_inv_node_remap.size());

  // Create mapping from new indices to original indices
  for (size_t new_idx = 0; new_idx < m_inv_node_remap.size(); ++new_idx) {
    NodeIdx orig_idx = m_inv_node_remap[new_idx];
    double current = (orig_idx < original_J.size()) ? original_J[orig_idx] : 0.0;

    // Add contribution from connections to known voltage nodes
    // J_u'[i] = J_u[i] + sum(G_uk_actual * V_k)
    // where G_uk_actual = -matrix_value for off-diagonal entries
    for (const auto& c4_pair : m_c4_nodes) {
      NodeIdx known_idx = c4_pair.first;
      double known_voltage = c4_pair.second;

      // Look up matrix entry (orig_idx, known_idx) - column=known, row=unknown
      // This is G_uk in the matrix
      GMatLoc key = std::make_pair(known_idx, orig_idx);
      auto it = m_original_G_mat_dok.values.find(key);
      if (it != m_original_G_mat_dok.values.end()) {
        double matrix_value = it->second;
        // For off-diagonal: matrix_value = -conductance
        // So conductance = -matrix_value
        double conductance = (orig_idx != known_idx) ? -matrix_value : matrix_value;
        current += conductance * known_voltage;
      }
    }

    rhs.push_back(current);
  }

  // Debug: Print some RHS values
  std::cout << "  Adjusted RHS vector (first 10):" << std::endl;
  for (size_t i = 0; i < std::min(size_t(10), rhs.size()); ++i) {
    std::cout << "    rhs[" << i << "] = " << rhs[i] << std::endl;
  }

  return rhs;
}

//! Function to reconstruct full solution from reduced solution
/*!
 * After solving the reduced system (unknown nodes only), we need to
 * reconstruct the full solution by inserting the known C4 node voltages.
 *
 * \param reduced_solution Solution vector for unknown nodes
 * \return Full solution vector including known C4 voltages
 */
std::vector<double> GMat::ReconstructFullSolution(const std::vector<double>& reduced_solution) const
{
  std::vector<double> full_solution(m_n_nodes, 0.0);

  // Fill in unknown node voltages from solution
  for (size_t new_idx = 0; new_idx < m_inv_node_remap.size(); ++new_idx) {
    NodeIdx orig_idx = m_inv_node_remap[new_idx];
    if (new_idx < reduced_solution.size()) {
      full_solution[orig_idx] = reduced_solution[new_idx];
    }
  }

  // Fill in known (C4) node voltages
  for (const auto& c4_pair : m_c4_nodes) {
    full_solution[c4_pair.first] = c4_pair.second;
  }

  return full_solution;
}

//! Function which returns the value of the conductance row and column in G
//matrix
/*!
 * Directly updates the G matrix 
     \param t_row Row index
     \param t_col Column index
     \return Conductance value
*/
double GMat::GetConductance(NodeIdx t_row, NodeIdx t_col)
{
  if (m_G_mat_dok.num_cols <= t_col || m_G_mat_dok.num_rows <= t_row) {
    cout << "ERROR: Index out of bound for getting G matrix conductance. "
            "Ensure object is initialized to the correct size first.\n";
    exit(1);
  }
  GMatLoc                        key = make_pair(t_col, t_row);
  map<GMatLoc, double>::iterator it  = m_G_mat_dok.values.find(key);
  if (it != m_G_mat_dok.values.end()) {
    return it->second;
  } else {
    return 0;
  }
}


//! Function which modifies the values the values in the G matrix for the 
// voltage sources in MNA
/*!
 * Directly updates the G matrix 
     \param t_row Row index
     \param t_col  Column index
     \param t_cond  New conductance value
     \return nothing
*/

void GMat::UpdateConductance(NodeIdx t_row, NodeIdx t_col, double t_cond)
{
  if (m_G_mat_dok.num_cols <= t_col || m_G_mat_dok.num_rows <= t_row) {
    cout << "ERROR: Index out of bound for setting G matrix conductance. "
            "Ensure object is initialized to the correct size first.\n";
    exit(1);
  }
  GMatLoc key             = make_pair(t_col, t_row);
  m_G_mat_dok.values[key] = t_cond;
}


//! Function to find the nearest node to a given location in Y direction 
/*!
 * Directly updates the G matrix 
     \param t_row Row index
     \param t_col  Column index
     \param t_cond  New conductance value
     \return Pointer to the node
*/
Node* GMat::NearestYNode(NodeMap::iterator x_itr, int t_y)
{
  map<int, Node*>&          y_map = x_itr->second;
  map<int, Node*>::iterator y_itr = y_map.lower_bound(t_y);
  if (y_map.size() == 1 || y_itr == y_map.end() || y_itr == y_map.begin()) {
    if (y_map.size() == 1) {
      y_itr = y_map.begin();
    } else if (y_itr == y_map.end()) {
      y_itr = prev(y_itr);
    } else {
    }
    return y_itr->second;
  } else {
    map<int, Node*>::iterator y_prev;
    y_prev    = prev(y_itr);
    int dist1 = abs(y_prev->first - t_y);
    int dist2 = abs(y_itr->first - t_y);
    if (dist1 < dist2) {
      return y_prev->second;
    } else {
      return y_itr->second;
    }
  }
}



//! Function to get conductivity using formula R = rho*l/A 
/*!
 * Directly updates the G matrix 
     \param width Width of the wire
     \param length Length of the wire
     \param rho  Resistivity of the material of the wire
     \return Conductance
*/
double GMat::GetConductivity(double width, double length, double rho)
{
  if (0 >= length || 0 >= width || 0 >= rho) {
    return 0.0;
  } else {
    return width/(rho*length);
  }
}



//! Function to return a vector which contains pointers to all nodes
std::vector<Node*> GMat::GetAllNodes()
{
  return m_G_mat_nodes;
}
