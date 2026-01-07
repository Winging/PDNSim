# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PDNSim is a Power Distribution Network (PDN) static IR drop analysis tool developed by the University of Minnesota as part of the OpenROAD project. It analyzes integrated circuit power grids by solving linear equations (GV=J) where G is the conductance matrix, V is node voltages, and J is current sources.

**Key inputs:** LEF/DEF files, gate-level netlists, Liberty libraries, SDC constraints, voltage source locations
**Key outputs:** Static IR drop reports, worst-case IR drop plots

## Build System

This project uses CMake with three git submodule dependencies:

```bash
# Clone with submodules (required)
git clone --recursive https://github.com/The-OpenROAD-Project/PDNSim.git

# Build
mkdir build && cd build
cmake ..
make
```

**Build outputs:**
- `build/pdnsim` - TCL interpreter executable
- `build/libpdnsim.so` - Shared library for integration

**Dependencies (all in modules/):**
- OpenDB - Database for LEF/DEF parsing
- OpenSTA - Static timing analysis for power estimation
- SuperLU - Sparse matrix solver

## Running Tests

The test suite uses regression scripts that compare outputs against golden files (.ok files):

```bash
# Run all tests from repository root
bash test/regression.sh
```

**Test structure:**
- Each test has a TCL script (e.g., `test/gcd/gcd_test.tcl`)
- Tests run the pdnsim executable with TCL commands
- Output compared against corresponding `.ok` file
- Two main test cases: GCD and AES benchmarks

**Running individual tests:**
```bash
./build/pdnsim test/gcd/gcd_test.tcl | tee test/gcd/gcd_test.check
diff test/gcd/gcd_test.check test/gcd/gcd_test.ok
```

## Architecture

### Core Components

**PDNSim Class (`src/pdnsim_external.h/cpp`)**
- Main wrapper and entry point for all operations
- Manages OpenDB database instance
- Provides TCL command interface for importing files and running analysis
- Orchestrates the entire IR analysis flow

**IRSolver Class (`src/ir_solver.h/cpp`)**
- Core analysis engine that builds and solves the power grid
- Constructs G matrix (conductance) and J vector (current sources)
- Calls SuperLU to solve the linear system
- Handles voltage sources and C4 bump modeling
- Generates IR drop reports and visualizations

**GMat Class (`src/gmat.h/cpp`)**
- Manages the global conductance matrix structure
- Represents power grid as nodes connected by conductances
- Multi-layer routing grid support (different metal layers)
- Calculates resistances based on layer properties and geometry
- Uses sparse matrix representation (Dictionary of Keys format)

**Node Class (`src/node.h/cpp`)**
- Represents individual nodes in the power grid
- Each node has: location (x, y), metal layer, voltage, current
- Manages connections to adjacent nodes
- Central unit for power grid discretization

**GetPower Class (`src/get_power.h/cpp`)**
- Integrates with OpenSTA for power estimation
- Takes netlist + Liberty + SDC as inputs
- Generates per-instance power consumption data
- Converts power to current sources for IR analysis

### Data Flow

1. **Import stage:** Read LEF/DEF into OpenDB database, import Verilog/Liberty/SDC
2. **Power analysis:** OpenSTA calculates power per instance (`get_power`)
3. **Grid construction:** Parse power grid from DEF, create nodes and connections (`gmat`)
4. **Matrix assembly:** Build G matrix from conductances, J vector from power sources (`ir_solver`)
5. **Solution:** Solve GV=J using SuperLU sparse solver
6. **Reporting:** Calculate IR drops (voltage deviations), generate reports and plots

### Key Design Patterns

**Multi-layer power grid:** The power grid spans multiple metal layers (M1, M2, etc.). Nodes are organized by layer and coordinates. Vias between layers create vertical connections with their own resistance.

**Sparse matrix representation:** The G matrix is extremely sparse (each node connects to only 4-6 neighbors). Stored as Dictionary of Keys, converted to Compressed Sparse Column for SuperLU.

**OpenDB integration:** All design data stored in OpenDB database. LEF/DEF imported via OpenDB API, not custom parsers.

**TCL interface:** SWIG generates TCL bindings from `src/ir_solver.i`. All user-facing commands are TCL commands that call C++ methods.

## Common Development Tasks

**Adding a new TCL command:**
1. Add method declaration to `src/pdnsim_external.h`
2. Implement in `src/pdnsim_external.cpp`
3. Register command in `src/ir_solver.i` SWIG interface file
4. Rebuild (SWIG regenerates wrapper automatically)

**Modifying power grid analysis:**
- Core logic in `src/ir_solver.cpp` - matrix assembly and solving
- Node/edge management in `src/gmat.cpp` - conductance calculations
- Power-to-current conversion in `src/get_power.cpp`

**Adding test cases:**
1. Create new directory in `test/` (e.g., `test/mydesign/`)
2. Add LEF, DEF, Verilog, Liberty, SDC, Vsrc.loc files
3. Create TCL test script (see `test/gcd/gcd_test.tcl` as template)
4. Run test and capture output to `.ok` file
5. Add test to `test/regression.sh`

## Important File Locations

- `src/main.cpp` - TCL interpreter entry point
- `src/pdnsim_external.h/cpp` - Main PDNSim class with TCL commands
- `src/ir_solver.h/cpp` - Core IR drop analysis engine
- `src/gmat.h/cpp` - Conductance matrix management
- `src/node.h/cpp` - Grid node representation
- `src/get_power.h/cpp` - OpenSTA power analysis integration
- `src/ir_solver.i` - SWIG interface file for TCL bindings
- `test/regression.sh` - Main test runner
- `CMakeLists.txt` - Build configuration

## Configuration Notes

**C++11 standard** - Project uses C++11, not C++17 (despite badge in README)

**Code style:** Follows Google C++ style guide (`.clang-format` in repository)

**Platform:** Linux development environment; Dockerfile uses CentOS 7

**License:** BSD 3-Clause - University of Minnesota
