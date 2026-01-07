cmake_minimum_required(VERSION 3.9)

project(PDNSIM_GPU_TEST)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread")

# Find CUDA
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.17")
  find_package(CUDAToolkit QUIET)
  if(CUDAToolkit_FOUND)
    set(CUDA_FOUND TRUE)
    set(CUDA_INCLUDE_DIRS ${CUDAToolkit_INCLUDE_DIRS})
  endif()
else()
  find_package(CUDA QUIET)
endif()

if(CUDA_FOUND)
  message(STATUS "Found CUDA Toolkit: ${CUDA_VERSION}")
  message(STATUS "CUDA Include Directories: ${CUDA_INCLUDE_DIRS}")
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 11)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)

  # Define HAS_CUDA for conditional compilation
  add_definitions(-DHAS_CUDA)

  # Add CUDA include directory
  include_directories(${CUDA_INCLUDE_DIRS})

  # Create simple test executable
  add_executable(test_gpu_matrix_simple
    test_gpu_matrix_simple.cpp
    gpu_config.cpp
    gpu_utils.cpp
    gpu_utils.cu
  )

  # Integration summary test
  add_executable(test_integration_summary
    test_integration_summary.cpp
    gpu_config.cpp
    gpu_utils.cpp
    gpu_utils.cu
  )

  # Link CUDA libraries
  if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.17")
    target_link_libraries(test_gpu_matrix_simple CUDA::cuda_driver CUDA::cuda_runtime)
    target_link_libraries(test_integration_summary CUDA::cuda_driver CUDA::cuda_runtime)
  else()
    target_link_libraries(test_gpu_matrix_simple ${CUDA_LIBRARIES})
    target_link_libraries(test_integration_summary ${CUDA_LIBRARIES})
  endif()

else()
  message(WARNING "CUDA not found - building stub test")
  add_executable(test_gpu_matrix_simple test_gpu_matrix_simple.cpp)
  add_executable(test_integration_summary test_integration_summary.cpp)
endif()
