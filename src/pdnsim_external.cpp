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
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include "pdnsim_external.h"
#include "db.h"
#include "lefin.h"
#include "defin.h"
#include "gmat.h"
#include "ir_solver.h"
#include "node.h"

// GPU support (if available)
#ifdef HAS_CUDA
#include "gpu_config.h"
#include "gpu_utils.h"
#endif

using odb::dbDatabase;
using namespace std;
using std::vector;

PDNSim::PDNSim() : db_id(INT_MAX){};

PDNSim::~PDNSim(){};

void PDNSim::help()
{
  cout << endl;
  cout << "=== Populate the DB commands ===" << endl;
  cout << "import_lef [file_name]" << endl;
  cout << "    *.lef location " << endl;
  cout << "    (Multiple lef files supported. " << endl;
  cout << "    Technology LEF must be ahead of other LEFs.) " << endl;
  cout << endl;
  cout << "import_def [file_name]" << endl;
  cout << "    *.def location " << endl;
  cout << "    (Required due to FloorPlan information)" << endl;
  cout << endl;
  cout << "import_db [file_name]" << endl;
  cout << "     Input DB file location" << endl;
  cout << endl;
  cout << "==== Get power commands ====" << endl;
  cout << "import_lib [file_name]" << endl;
  cout << "    *.lib location " << endl;
  cout << "    (Multiple lib files supported. Required for OpenSTA)" << endl;
  cout << endl;
  cout << "import_sdc [file_name]" << endl;
  cout << "    *.sdc location (Required for OpenSTA). " << endl;
  cout << "    SDC: Synopsys Design Constraint (SDC)" << endl;
  cout << endl;
  cout << "import_verilog [file_name]" << endl;
  cout << "    *.v location (Required for OpenSTA)" << endl;
  cout << endl;
  cout << "==== Analysis command  ==== " << endl;
  cout << "read_voltage_src" << endl;
  cout << "   Voltage source location file" << endl;
  cout << "read_default_resistance" << endl;
  cout << "   Read the default resistance file if per-unit R not in DB" << endl;
  cout << "analyze_power_grid" << endl;
  cout << "   Solver for IR drop on VSS net and layer 1" << endl;
  cout << endl;
#ifdef HAS_CUDA
  cout << "==== GPU Configuration Commands ====" << endl;
  cout << "set_gpu_enabled [0|1]" << endl;
  cout << "   Enable or disable GPU acceleration (default: 0)" << endl;
  cout << endl;
  cout << "set_solver_type [cpu|gpu|auto]" << endl;
  cout << "   Set solver type: cpu (SuperLU), gpu (cuSPARSE), auto (auto-select)" << endl;
  cout << "   Default: auto" << endl;
  cout << endl;
  cout << "set_gpu_device [device_id]" << endl;
  cout << "   Set GPU device ID (default: 0)" << endl;
  cout << endl;
  cout << "set_tolerance [value]" << endl;
  cout << "   Set convergence tolerance for iterative solver (default: 1e-6)" << endl;
  cout << endl;
  cout << "set_max_iterations [count]" << endl;
  cout << "   Set maximum iterations for iterative solver (default: 500)" << endl;
  cout << endl;
  cout << "set_mixed_precision [0|1]" << endl;
  cout << "   Enable mixed precision (FP32) for faster solving (default: 1)" << endl;
  cout << endl;
  cout << "set_enable_validation [0|1]" << endl;
  cout << "   Enable validation against CPU solver (default: 1)" << endl;
  cout << endl;
  cout << "print_gpu_config" << endl;
  cout << "   Print current GPU configuration" << endl;
  cout << endl;
#endif
}

void PDNSim::import_lef(const char* lef)
{
  if (db_id == INT_MAX) {
    db    = odb::dbDatabase::create();
    db_id = db->getId();
  } else {
    db = odb::dbDatabase::getDatabase(db_id);
  }

  odb::lefin lefReader(db, false);

  // Extract library name from LEF file path (using basename)
  std::string lef_path(lef);
  size_t last_slash = lef_path.find_last_of("/\\");
  std::string lib_name = (last_slash != std::string::npos) ?
                         lef_path.substr(last_slash + 1) : lef_path;

  odb::dbLib* lib = nullptr;

  // Use the same pattern as odb_read_lef from OpenDB helpers
  if (!db->getTech()) {
    // No tech exists, create both tech and lib
    lib = lefReader.createTechAndLib(lib_name.c_str(), lef);
  } else {
    // Tech already exists, just create lib
    lib = lefReader.createLib(lib_name.c_str(), lef);
  }

  if (!lib) {
    std::cerr << "ERROR: Failed to import LEF file " << lef << std::endl;
  }
}

void PDNSim::import_def(const char* def)
{
  if (db_id == INT_MAX) {
    db    = odb::dbDatabase::create();
    db_id = db->getId();
  } else {
    db = odb::dbDatabase::getDatabase(db_id);
  }
  odb::defin defReader(db);

  std::vector<odb::dbLib*>         search_libs;
  odb::dbSet<odb::dbLib>           libs = db->getLibs();
  odb::dbSet<odb::dbLib>::iterator itr;
  for (itr = libs.begin(); itr != libs.end(); ++itr) {
    search_libs.push_back(*itr);
  }
  odb::dbChip* chip = defReader.createChip(search_libs, def);
}

void PDNSim::import_sdc(const char* sdc)
{
  sdc_file = sdc;
  cout << "INFO: Reading SDC file " << sdc_file << endl;
}

void PDNSim::set_top_module(const char* topCellName)
{
  top_cell_name = topCellName;
  cout << "INFO: Top module set " << top_cell_name << endl;
}

void PDNSim::import_verilog(const char* verilog)
{
  cout << "INFO: Reading Verilog file " << verilog_stor << endl;
  verilog_stor = verilog;  //.push_back(verilog);
  cout << "INFO: Reading Verilog file " << verilog_stor << endl;
}

void PDNSim::import_lib(const char* lib)
{
  lib_stor.push_back(lib);
}

void PDNSim::read_voltage_src(const char* vsrc)
{
  vsrc_loc = vsrc;
  cout << "INFO: Reading Voltage source file " << vsrc_loc << endl;
}

void PDNSim::read_default_resistance(const char* def_res)
{
  def_res_val = def_res;
  cout << "INFO: Reading default resistance values " << def_res << endl;
}

void PDNSim::import_db(const char* dbLoc)
{
  if (db_id == INT_MAX) {
    db       = odb::dbDatabase::create();
    db_id    = db->getId();
    FILE* fp = fopen(dbLoc, "rb");
    if (fp == NULL) {
      std::cout << "ERROR: Can't open " << dbLoc << endl;
      exit(1);
    }
    db->read(fp);
    fclose(fp);
  } else {
    db = odb::dbDatabase::getDatabase(db_id);
  }
}

void PDNSim::analyze_power_grid()
{
  GMat*     gmat_obj;

  IRSolver* irsolve_h = new IRSolver(
      db, verilog_stor, top_cell_name, sdc_file, lib_stor, vsrc_loc, def_res_val);
  gmat_obj = irsolve_h->GetGMat();
  irsolve_h->SolveIR();
  std::vector<Node*> nodes       = gmat_obj->GetAllNodes();

  odb::dbTech* tech = db->getTech();
  if (!tech) {
    std::cerr << "ERROR: Cannot get technology for unit conversion" << std::endl;
    return;
  }

  int unit_micron = tech->getDbUnitsPerMicron();
  ofstream current_file;
  ofstream voltage_file;
  current_file.open("J.csv");
  voltage_file.open("V.csv");
  int      vsize;
  vsize = nodes.size();
  for (int n = 0; n < vsize; n++) {
    Node* node = nodes[n];
    if (node->GetLayerNum() != 1)
      continue;
    NodeLoc loc = node->GetLoc();
    current_file << double(loc.first) / unit_micron << ","
                 << double(loc.second) / unit_micron << ","
                 << std::setprecision(10) << node->GetCurrent() << "\n";
    voltage_file << double(loc.first) / unit_micron << ","
                 << double(loc.second) / unit_micron << ","
                 << std::setprecision(10) << node->GetVoltage() << "\n";
  }
  cout << "\n" << endl;
  cout << "######################################" << endl;
  cout << "Worstcase Voltage: " << std::setprecision(5) << irsolve_h->wc_voltage << endl;
  cout << "Average IR drop  : " << std::setprecision(5) << irsolve_h->vdd - irsolve_h->avg_voltage
       << endl;
  cout << "Worstcase IR drop: " << std::setprecision(5) << irsolve_h->vdd - irsolve_h->wc_voltage
       << endl;
  cout << "######################################" << endl;
  current_file.close();
  voltage_file.close();
}

// GPU configuration method implementations
#ifdef HAS_CUDA

void PDNSim::set_gpu_enabled(bool enable)
{
  auto& config = pdnsim::GpuConfig::GetInstance();
  if (enable && !config.IsGpuAvailable()) {
    std::cerr << "WARNING: GPU requested but no CUDA device available." << std::endl;
  }
  config.set_use_gpu(enable);
}

void PDNSim::set_solver_type(const char* type)
{
  auto& config = pdnsim::GpuConfig::GetInstance();
  pdnsim::SolverType solver_type = config.StringToSolverType(type);
  config.set_solver_type(solver_type);
}

void PDNSim::set_gpu_device(int device_id)
{
  auto& config = pdnsim::GpuConfig::GetInstance();
  int device_count = pdnsim::CudaUtils::GetDeviceCount();

  if (device_id < 0 || device_id >= device_count) {
    std::cerr << "WARNING: Invalid GPU device ID " << device_id
              << ". Valid range: 0 to " << (device_count - 1) << std::endl;
    return;
  }

  config.set_gpu_device_id(device_id);
  pdnsim::CudaUtils::InitializeDevice(device_id);
}

void PDNSim::set_tolerance(float tol)
{
  auto& config = pdnsim::GpuConfig::GetInstance();
  if (tol <= 0.0f) {
    std::cerr << "WARNING: Invalid tolerance " << tol
              << ". Must be positive." << std::endl;
    return;
  }
  config.set_tolerance(tol);
}

void PDNSim::set_max_iterations(int iters)
{
  auto& config = pdnsim::GpuConfig::GetInstance();
  if (iters <= 0) {
    std::cerr << "WARNING: Invalid max iterations " << iters
              << ". Must be positive." << std::endl;
    return;
  }
  config.set_max_iterations(iters);
}

void PDNSim::set_mixed_precision(bool enable)
{
  auto& config = pdnsim::GpuConfig::GetInstance();
  config.set_mixed_precision(enable);
}

void PDNSim::set_enable_validation(bool enable)
{
  auto& config = pdnsim::GpuConfig::GetInstance();
  config.set_enable_validation(enable);
}

void PDNSim::print_gpu_config()
{
#ifdef HAS_CUDA
  auto& config = pdnsim::GpuConfig::GetInstance();
  config.PrintConfig();
#else
  std::cout << "GPU support not available in this build." << std::endl;
#endif
}

#else  // HAS_CUDA not defined

// Stub implementations when CUDA is not available
void PDNSim::set_gpu_enabled(bool enable)
{
  if (enable) {
    std::cerr << "WARNING: GPU support not available. "
              << "Rebuild with CUDA Toolkit to enable GPU acceleration." << std::endl;
  }
}

void PDNSim::set_solver_type(const char* type)
{
  if (strcmp(type, "gpu") == 0 || strcmp(type, "auto") == 0) {
    std::cerr << "WARNING: GPU solver not available. "
              << "Using CPU solver instead." << std::endl;
  }
}

void PDNSim::set_gpu_device(int device_id)
{
  std::cerr << "WARNING: GPU support not available in this build." << std::endl;
}

void PDNSim::set_tolerance(float tol)
{
  std::cerr << "WARNING: GPU solver not available. Setting tolerance has no effect." << std::endl;
}

void PDNSim::set_max_iterations(int iters)
{
  std::cerr << "WARNING: GPU solver not available. Setting max iterations has no effect." << std::endl;
}

void PDNSim::set_mixed_precision(bool enable)
{
  std::cerr << "WARNING: GPU solver not available. Setting mixed precision has no effect." << std::endl;
}

void PDNSim::set_enable_validation(bool enable)
{
  std::cerr << "WARNING: GPU solver not available. Setting validation has no effect." << std::endl;
}

void PDNSim::print_gpu_config()
{
  std::cout << "GPU support not available in this build." << std::endl;
  std::cout << "Rebuild with CUDA Toolkit to enable GPU acceleration." << std::endl;
}

#endif  // HAS_CUDA
