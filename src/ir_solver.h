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
#ifndef __IRSOLVER_IRSOLVER_
#define __IRSOLVER_IRSOLVER_

#include "gmat.h"
#include "db.h"

// GPU support (if available)
#ifdef HAS_CUDA
#include "gpu_config.h"
#include "gpu_gmat.h"
#include "gpu_solver.h"
#endif
//! Class for IR solver
/* 
 * Builds the equations GV=J and uses SuperLU 
 * to solve the matrix equations
 */
class IRSolver
{
 public:
  //! Constructor for IRSolver class
  /*
   * This constructor creates an instance of the class using
   * the given inputs.
   */
  IRSolver(odb::dbDatabase*         t_db,
           std::string              verilog_stor,
           std::string              top_module,
           std::string              sdc_file,
           std::vector<std::string> lib_stor,
           std::string              vsrc_loc,
           std::string              def_res_val)
  {
    m_db           = t_db;
    m_verilog_stor = verilog_stor;
    m_sdc_file     = sdc_file;
    m_lib_stor     = lib_stor;
    m_top_module   = top_module;
    m_vsrc_file    = vsrc_loc;
    m_def_res      = def_res_val;
    m_power_net    = "VDD";  // Default to VDD for IR drop analysis
#ifdef HAS_CUDA
    m_gpu_gmat          = nullptr;
    m_use_gpu_assembly  = pdnsim::GpuConfig::GetInstance().use_gpu();
    m_gpu_solver        = nullptr;
    m_gpu_direct_solver = nullptr;
#endif
    ReadC4Data();
    ReadResData();
    CreateGmat();
    CreateJ();

    if (m_use_pure_nodal_analysis) {
      // Pure Nodal Analysis: convert voltage sources to Norton equivalents
      // This makes the matrix SPD, enabling PCG solver on GPU
      std::cout << "INFO: Using Pure Nodal Analysis (SPD matrix for PCG)" << std::endl;
      // Initialize matrix WITHOUT C4 constraint rows
      m_Gmat->InitializeGmatDok(0);  // 0 C4 constraint rows
      m_Gmat->InitializeGmatNodalAnalysis(m_C4Nodes);
      m_Gmat->GenerateCSCMatrix();
      // Adjust RHS to account for Norton current sources
      m_J = m_Gmat->GenerateRHSNodalAnalysis(m_J);
    } else {
      // MNA formulation: add voltage source constraint rows
      // Works with SuperLU but creates indefinite matrix
      std::cout << "INFO: Using MNA formulation (indefinite matrix for SuperLU)" << std::endl;
      m_Gmat->InitializeGmatDok(m_C4Nodes.size());
      AddC4Bump();
      m_Gmat->GenerateCSCMatrix();
    }
#ifdef HAS_CUDA
    // Optionally convert to GPU format for accelerated solving
    if (m_use_gpu_assembly) {
      ConvertGMatToGPU();
    }
#endif
  }
  //! IRSolver destructor
  ~IRSolver() {
    delete m_Gmat;
#ifdef HAS_CUDA
    if (m_gpu_gmat != nullptr) {
      delete m_gpu_gmat;
    }
    if (m_gpu_solver != nullptr) {
      delete m_gpu_solver;
    }
    if (m_gpu_direct_solver != nullptr) {
      delete m_gpu_direct_solver;
    }
#endif
  }
  //! Worst case voltage at the lowest layer nodes
  double                                      wc_voltage;
  //! Voltage supply
  double                                      vdd;
  //! Average voltage at lowest layer nodes  
  double                                      avg_voltage;
  //! Vector of worstcase voltages in the lowest layers
  std::vector<double>                         wc_volt_layer;
  //! Returns the created G matrix for the design
  GMat*                                       GetGMat();
  //! Returns current map represented as a 1D vector
  std::vector<double>                         GetJ();
  //! Function to solve for IR drop 
  void                                        SolveIR();
  //! Function to get the power value from OpenSTA
  std::vector<std::pair<std::string, double>> GetPower();
 
 private:
  //! Pointer to the Db
  odb::dbDatabase*         m_db;
  //! Verilog file
  std::string              m_verilog_stor;
  //! Liberty files
  std::vector<std::string> m_lib_stor;
  //! SDC file
  std::string              m_sdc_file;
  //! Top module name
  std::string              m_top_module;
  //! Voltage source file
  std::string              m_vsrc_file;
  std::string              m_def_res;
  std::string              m_spice_out_file;
  std::string              m_out_file;
  std::string              m_power_net;
  //! Power wires
  std::vector<odb::dbSBox*> m_power_wires;
  //! Power nets
  std::vector<odb::dbNet*> m_power_nets;
  //! G matrix for voltage
  GMat*                    m_Gmat;
  //! Connection only flag
  bool                     m_connection_only{false};
  //! Connection result
  bool                     m_connection{true};  // Initialize to true - CheckConnectivity stub returns true
  //! Build result
  bool                     m_result{false};

#ifdef HAS_CUDA
  //! GPU matrix (if GPU assembly enabled)
  pdnsim::GPUGMat*          m_gpu_gmat;
  //! Flag to enable GPU assembly
  bool                      m_use_gpu_assembly;
  //! GPU iterative solver
  pdnsim::GPUSparseSolver*  m_gpu_solver;
  //! GPU direct solver (cuSOLVER)
  pdnsim::GPUDirectSolver*  m_gpu_direct_solver;
  //! Flag to use GPU direct solver instead of iterative
  bool                      m_use_gpu_direct_solver{true};  // Default to direct solver (works with MNA)
#endif
  //! Node density in the lower most layer to append the current sources
  int m_node_density{5400};  // TODO get from somewhere - original value
  //! Routing Level of the top layer
  int m_top_layer{0};
  //! Direction of the top layer
  odb::dbTechLayerDir::Value m_top_layer_dir;
  //! Routing Level of the bottom layer
  int m_bottom_layer{1};  // Initialize to 1 (metal 1) - the lowest actual routing layer
  //! Direction of the bottom layer
  odb::dbTechLayerDir::Value m_bottom_layer_dir;
  //! Current vector 1D
  std::vector<double>                            m_J;
  //! C4 bump locations and values
  std::vector<std::tuple<int, int, int, double>> m_C4Bumps;
  //! Per unit R and via R for each routing layer
  std::vector<std::tuple<int, double, double>> m_layer_res;
  //! Locations of the C4 bumps in the G matrix
  std::vector<std::pair<NodeIdx,double>>         m_C4Nodes;
  //! Flag to use pure Nodal Analysis (SPD matrix) instead of MNA (indefinite matrix)
  bool                                           m_use_pure_nodal_analysis{false};  // Use MNA for GPU direct solver
  //! Function to add C4 bumps to the G matrix (MNA formulation with voltage source constraints)
  bool                                           AddC4Bump();
  //! Function to add C4 bumps using Norton equivalents (current sources with parallel resistance)
  // This makes the matrix SPD for CG solver
  bool                                           AddC4BumpNorton();
  //! Norton equivalent resistance (ohms) - converts voltage sources to current sources
  // Should be much smaller than grid resistances (~100 ohms) but large enough for numerical stability
  double                                         m_norton_resistance{0.1};  // 0.1 ohms << ~100 ohm grid resistance
  //! Function that parses the Vsrc file
  void                                           ReadC4Data();
  void                                           ReadResData();
  bool                                           GetPowerNets();
  void                                           GetPowerNetWires();
  void                                           FindTopBottomPDNLayer();
  void                                           CreateNodes();
  bool                                           CreateConnections();
  //! Function to create a J vector from the current map
  bool                                           CreateJ();
  //! Function to create a G matrix using the nodes
  void                                           CreateGmat();
  //! Function to create stripe nodes
  void                                           CreateStripeNodes(odb::dbSBox* wire);
  //! Function to create RDL nodes
  void                                           CreateRDLNodes();
  void                                           CreateViaNodes(odb::dbSBox* via);
  void                                           CreateViaEnclosureNode(odb::dbTechLayer* layer, int x, int y,
                                                                    std::map<std::string, int> via_params_map,
                                                                    int via_layer_num);
  //! Function to create stripe connections
  bool                                           CreateStripeConnections(odb::dbSBox* wire);
  Node*                                          GetViaNode(odb::dbTechLayer* via_layer, int x, int y);
  //! Function to create via connections
  bool                                           CreateViaConnections(odb::dbSBox* curWire);
  //! Function to get layer resistivity
  double                                         GetLayerRho(odb::dbTechLayer* layer);
  //! Function to create via enclosure connections
  bool                                           CreateViaEnclosureConnections(odb::dbTechLayer* via_layer, int x, int y,
                                                                     std::map<std::string, int> via_params_map,
                                                                     int via_layer_num);
  //! Function to check connectivity
  bool                                           CheckConnectivity();
  //! Function to get connection test status
  int                                            GetConnectionTest();
  //! Function to get result status
  bool                                           GetResult();
  //! Function to print Spice netlist
  int                                            PrintSpice();
  //! Function to build power grid
  bool                                           Build();
  //! Function to build connections
  bool                                           BuildConnection();
  //! Function to solve using native SuperLU (fallback when Eigen fails)
  bool                                           SolveIRSuperLU(std::vector<double>& V);
#ifdef HAS_CUDA
  //! Function to create G matrix on GPU
  void                                           CreateGmatGPU();
  //! Function to convert CPU GMat to GPU format
  void                                           ConvertGMatToGPU();
#endif
};
#endif
