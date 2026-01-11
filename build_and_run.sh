#!/bin/bash
###############################################################################
# PDNSim Build and Run Script
# University of Minnesota
#
# This script automates the build process and runs regression tests
# for PDNSim with GPU acceleration support.
#
# Usage:
#   ./build_and_run.sh              # Full clean build and test
#   ./build_and_run.sh --quick      # Quick build (no clean) and test
#   ./build_and_run.sh --gpu        # Build and run GPU tests
#   ./build_and_run.sh --help       # Show this help message
###############################################################################

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Configuration
BUILD_DIR="build"
CUDA_ARCH="${CUDA_ARCH:-86}"  # Default to sm_86 (RTX 30xx)
BUILD_TYPE="${BUILD_TYPE:-Release}"

###############################################################################
# Helper Functions
###############################################################################

print_header() {
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}========================================${NC}"
}

print_step() {
    echo -e "${GREEN}>>> $1${NC}"
}

print_info() {
    echo -e "${YELLOW}INFO: $1${NC}"
}

print_error() {
    echo -e "${RED}ERROR: $1${NC}" >&2
}

print_success() {
    echo -e "${GREEN}SUCCESS: $1${NC}"
}

show_help() {
    cat << EOF
Usage: $0 [OPTIONS]

Options:
  --quick       Skip clean build (faster compilation)
  --gpu         Run GPU-accelerated tests
  --cpu         Run CPU-only tests (default)
  --gcd         Run only GCD test
  --aes         Run only AES test
  --no-test     Skip running tests
  --help        Show this help message

Environment Variables:
  CUDA_ARCH     CUDA architecture (default: 86)
  BUILD_TYPE    Build configuration (Release/Debug, default: Release)
  PDNSIM_USE_GPU Enable GPU (1) or CPU (0/default)

Examples:
  $0                      # Full build and all tests
  $0 --quick              # Quick rebuild and tests
  $0 --gpu                # Build and run GPU tests
  CUDA_ARCH=86 $0 --gpu   # Build for sm_86 and run GPU tests

EOF
    exit 0
}

###############################################################################
# Build Functions
###############################################################################

check_dependencies() {
    print_step "Checking dependencies..."

    # Check for cmake
    if ! command -v cmake &> /dev/null; then
        print_error "cmake not found. Please install cmake."
        exit 1
    fi

    # Check for CUDA (optional)
    if command -v nvcc &> /dev/null; then
        NVCC_VERSION=$(nvcc --version | grep "release" | sed 's/.*release //' | sed 's/,.*//')
        print_info "CUDA found: nvcc version $NVCC_VERSION"

        # Check GPU
        if command -v nvidia-smi &> /dev/null; then
            GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
            GPU_CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
            print_info "GPU detected: $GPU_NAME (Compute Capability $GPU_CC)"
        fi
    else
        print_info "CUDA not found. GPU acceleration will be disabled."
    fi

    print_success "Dependencies check complete"
}

clean_build() {
    if [ "$SKIP_CLEAN" = "true" ]; then
        print_info "Skipping clean build (--quick mode)"
        return
    fi

    print_step "Cleaning previous build..."
    rm -rf "$BUILD_DIR"
    mkdir -p "$BUILD_DIR"
}

configure_cmake() {
    print_step "Configuring CMake..."
    cd "$BUILD_DIR"

    CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH"

    if [ "$BUILD_TYPE" = "Debug" ]; then
        CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_BUILD_TYPE=Debug"
    else
        CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_BUILD_TYPE=Release"
    fi

    cmake $CMAKE_ARGS .. || {
        print_error "CMake configuration failed"
        exit 1
    }

    print_success "CMake configured successfully"
    cd "$SCRIPT_DIR"
}

build_project() {
    print_step "Building PDNSim..."
    cd "$BUILD_DIR"

    # Use all available cores
    NPROC=$(nproc)
    make -j"$NPROC" || {
        print_error "Build failed"
        exit 1
    }

    print_success "Build completed successfully"
    cd "$SCRIPT_DIR"
}

###############################################################################
# Test Functions
###############################################################################

run_test() {
    local test_name=$1
    local test_file=$2
    local use_gpu=${3:-0}

    print_step "Running $test_name test..."

    if [ "$use_gpu" = "1" ]; then
        print_info "Using GPU acceleration"
        export CUDA_CACHE_DISABLE=1
        export PDNSIM_USE_GPU=1
        ./build/pdnsim "$test_file" 2>&1 | tee "${test_file%.tcl}_output.log"
    else
        print_info "Using CPU solver"
        unset PDNSIM_USE_GPU
        ./build/pdnsim "$test_file" 2>&1 | tee "${test_file%.tcl}_output.log"
    fi

    # Extract results
    local worstcase=$(grep "Worstcase Voltage:" "${test_file%.tcl}_output.log" | awk '{print $3}')
    local avg_drop=$(grep "Average IR drop" "${test_file%.tcl}_output.log" | awk '{print $4}')

    print_success "$test_name test completed"
    print_info "  Worstcase Voltage: $worstcase"
    print_info "  Average IR Drop: $avg_drop"
}

run_regression_tests() {
    print_step "Running regression tests..."

    # Change to parent directory for correct paths
    cd "$(dirname "$SCRIPT_DIR")"

    # Run regression script
    bash PDNSim/test/regression.sh || {
        print_error "Regression tests failed"
        cd "$SCRIPT_DIR"
        exit 1
    }

    print_success "All regression tests passed!"
    cd "$SCRIPT_DIR"
}

###############################################################################
# Main Execution
###############################################################################

main() {
    print_header "PDNSim Build and Run Script"

    # Parse arguments
    SKIP_CLEAN="false"
    RUN_TESTS="true"
    TEST_MODE="all"
    SOLVER_MODE="cpu"

    while [[ $# -gt 0 ]]; do
        case $1 in
            --quick)
                SKIP_CLEAN="true"
                shift
                ;;
            --gpu)
                SOLVER_MODE="gpu"
                shift
                ;;
            --cpu)
                SOLVER_MODE="cpu"
                shift
                ;;
            --gcd)
                TEST_MODE="gcd"
                shift
                ;;
            --aes)
                TEST_MODE="aes"
                shift
                ;;
            --no-test)
                RUN_TESTS="false"
                shift
                ;;
            --help|-h)
                show_help
                ;;
            *)
                print_error "Unknown option: $1"
                show_help
                ;;
        esac
    done

    # Build steps
    check_dependencies
    clean_build
    configure_cmake
    build_project

    # Test steps
    if [ "$RUN_TESTS" = "true" ]; then
        print_header "Running Tests"

        if [ "$TEST_MODE" = "all" ]; then
            if [ "$SOLVER_MODE" = "gpu" ]; then
                print_info "Running GPU-accelerated regression tests..."
                run_regression_tests
            else
                print_info "Running CPU regression tests..."
                run_regression_tests
            fi
        elif [ "$TEST_MODE" = "gcd" ]; then
            run_test "GCD" "PDNSim/test/gcd/gcd_test.tcl" \
                $([ "$SOLVER_MODE" = "gpu" ] && echo "1" || echo "0")
        elif [ "$TEST_MODE" = "aes" ]; then
            run_test "AES" "PDNSim/test/aes/aes_test.tcl" \
                $([ "$SOLVER_MODE" = "gpu" ] && echo "1" || echo "0")
        fi
    fi

    print_header "Build and Test Complete!"
    print_success "All operations completed successfully."

    if [ "$SOLVER_MODE" = "cpu" ]; then
        print_info "To run with GPU acceleration:"
        echo "  ./build_and_run.sh --gpu"
    fi
}

# Run main function
main "$@"
