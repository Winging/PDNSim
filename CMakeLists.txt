cmake_minimum_required(VERSION 3.9)

project(PDNSIM VERSION 0.1.0)

set(CMAKE_VERBOSE_MAKEFILE ON)
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Disable compiler specific extensions like gnu++11.
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}  -pthread -O3")


set(CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)

set(PDNSIM_HOME ${PROJECT_SOURCE_DIR} )

set(OPENDB_HOME
    ${PROJECT_SOURCE_DIR}/modules/OpenDB
  )
set(OPENSTA_HOME
${PROJECT_SOURCE_DIR}/modules/OpenSTA
)
set(SUPERLU_HOME
${PROJECT_SOURCE_DIR}/modules/superlu
)


set(BUILD_PYTHON OFF)
set(BUILD_TCL ON)

add_subdirectory(${OPENDB_HOME} ${CMAKE_CURRENT_BINARY_DIR}/module/OpenDB)
add_subdirectory(${OPENSTA_HOME})
add_subdirectory(${SUPERLU_HOME})

set(ENV{TYPE_CALL} library)


## configure settings
find_package(TCL REQUIRED)

find_package(ZLIB REQUIRED)
find_package(SWIG REQUIRED)

# Find CUDA for GPU acceleration
# Try CUDAToolkit first (CMake 3.17+), fallback to CUDA (older CMake)
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.17")
  find_package(CUDAToolkit QUIET)
  if(CUDAToolkit_FOUND)
    set(CUDA_FOUND TRUE)
    set(CUDA_INCLUDE_DIRS ${CUDAToolkit_INCLUDE_DIRS})
    set(CUDA_LIBRARIES ${CUDAToolkit_LIBRARIES})
    message(STATUS "Found CUDA Toolkit: ${CUDA_VERSION}")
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
  set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

  # Aggressive CUDA optimization flags
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -lineinfo")
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --use_fast_math")
  set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O3")

  # Set CUDA architecture (can be overridden with -DCMAKE_CUDA_ARCHITECTURES)
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "75;80;86")  # Turing, Ampere, Ampere refresh
  endif()
else()
  message(WARNING "CUDA Toolkit not found. GPU acceleration will be disabled.")
endif()


# for cimg
#if( USE_CIMG_LIB )
#  find_package(X11 REQUIRED)
#  find_package(JPEG REQUIRED)
#  set (CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} ${X11_LIBRARIES} ${JPEG_LIBRARIES}")
#else()
#  find_package(X11)
#  find_package(JPEG)
#endif()


set (PDNSIM_SRC
  src/pdnsim_external.cpp
  src/node.cpp
  src/gmat.cpp
  src/ir_solver.cpp
  src/get_power.cpp
  src/main.cpp
  src/pdnsim_wrap.cpp
  )

# GPU source files (if CUDA is available)
if(CUDA_FOUND)
  set(PDNSIM_CUDA_SRC
    src/gpu_utils.cu
    src/gpu_gmat.cu
  )

  set(PDNSIM_CUDA_CPP
    src/gpu_config.cpp
    src/gpu_utils.cpp
    src/gpu_gmat.cpp
  )

  set(PDNSIM_CUDA_HEADER
    src/gpu_config.h
    src/gpu_utils.h
    src/gpu_gmat.h
  )
else()
  set(PDNSIM_CUDA_SRC "")
  set(PDNSIM_CUDA_CPP "")
  set(PDNSIM_CUDA_HEADER "")
endif()


set (PDNSIM_HEADER
  src/ir_solver.h
  src/node.h
  src/gmat.h
  src/pdnsim_external.h
  src/get_power.h
  ${PDNSIM_CUDA_HEADER}
)

set (PDNSIM_SWIG_FILES 
  ${PDNSIM_HOME}/src/ir_solver.i
)

  
############################################################
# Create a library
############################################################
add_library( pdnsimlib  SHARED
        ${PDNSIM_SRC}
        ${PDNSIM_CUDA_CPP}
        ${PDNSIM_CUDA_SRC}
)

set_target_properties( pdnsimlib 
  PROPERTIES OUTPUT_NAME "pdnsim"
)

############################################################
# Create an executable
############################################################
add_custom_command(OUTPUT ${PDNSIM_HOME}/src/pdnsim_wrap.cpp
        COMMAND ${SWIG_EXECUTABLE} -tcl8 -c++ -o
        ${PDNSIM_HOME}/src/pdnsim_wrap.cpp  ${PDNSIM_HOME}/src/ir_solver.i 
  WORKING_DIRECTORY ${PDNSIM_HOME}
  DEPENDS ${PDNSIM_SWIG_FILES}
)



add_executable( pdnsim
  ${PDNSIM_SRC}
  ${PDNSIM_CUDA_CPP}
  ${PDNSIM_CUDA_SRC}
)  

add_dependencies( pdnsim opendb )
add_dependencies( pdnsim superlu )
add_dependencies( pdnsim sta )


############################################################
# include directories 
############################################################
target_include_directories( pdnsim
  PUBLIC
  ${OPENDB_HOME}/include/opendb
  ${SUPERLU_HOME}/SRC
  ${SUPERLU_HOME}/CBLAS

  ${OPENSTA_HOME}/app
  ${OPENSTA_HOME}/dcalc
  ${OPENSTA_HOME}/graph
  ${OPENSTA_HOME}/liberty
  ${OPENSTA_HOME}/network
  ${OPENSTA_HOME}/parasitics
  ${OPENSTA_HOME}/sdc
  ${OPENSTA_HOME}/sdf
  ${OPENSTA_HOME}/search
  ${OPENSTA_HOME}/tcl
  ${OPENSTA_HOME}/util
  ${OPENSTA_HOME}/verilog
)

# Add CUDA include directories if available
if(CUDA_FOUND)
  target_include_directories( pdnsim PUBLIC ${CUDA_INCLUDE_DIRS} )
  target_compile_definitions( pdnsim PUBLIC HAS_CUDA )
endif()

target_include_directories( pdnsimlib
  PUBLIC
  ${OPENDB_HOME}/include/opendb
  ${SUPERLU_HOME}/SRC
  ${SUPERLU_HOME}/CBLAS

  ${OPENSTA_HOME}/app
  ${OPENSTA_HOME}/dcalc
  ${OPENSTA_HOME}/graph
  ${OPENSTA_HOME}/liberty
  ${OPENSTA_HOME}/network
  ${OPENSTA_HOME}/parasitics
  ${OPENSTA_HOME}/sdc
  ${OPENSTA_HOME}/sdf
  ${OPENSTA_HOME}/search
  ${OPENSTA_HOME}/tcl
  ${OPENSTA_HOME}/util
  ${OPENSTA_HOME}/verilog
)

# Add CUDA include directories if available
if(CUDA_FOUND)
  target_include_directories( pdnsimlib PUBLIC ${CUDA_INCLUDE_DIRS} )
  target_compile_definitions( pdnsimlib PUBLIC HAS_CUDA )
endif()

target_link_libraries(pdnsim
  PUBLIC
  ${TCL_LIBRARY}
  OpenSTA
  ${ZLIB_LIBRARIES}
  superlu
  opendb
)

# Link CUDA libraries if available
if(CUDA_FOUND)
  if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.17")
    target_link_libraries(pdnsim PUBLIC CUDA::cuda_driver CUDA::cuda_runtime CUDA::cusparse)
  else()
    target_link_libraries(pdnsim PUBLIC ${CUDA_LIBRARIES} ${CUDA_CUBLAS_LIBRARIES})
  endif()
endif()

############################################################
# Install  
############################################################

install(FILES ${PDNSIM_HEADER} DESTINATION include)
install(TARGETS pdnsim DESTINATION bin)
install(TARGETS pdnsimlib DESTINATION lib)

