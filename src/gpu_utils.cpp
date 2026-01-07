// PDNSim - GPU Accelerated Power Distribution Network Simulator
// GPU Utility Functions Implementation

#include "gpu_utils.h"
#include <cstring>

namespace pdnsim {

// Device initialization
bool CudaUtils::InitializeDevice(int device_id) {
  int device_count = 0;
  cudaError_t err = cudaGetDeviceCount(&device_count);
  if (err != cudaSuccess || device_count == 0) {
    return false;
  }

  if (device_id >= device_count) {
    std::cerr << "WARNING: Requested GPU device " << device_id
              << " but only " << device_count << " devices available."
              << std::endl;
    device_id = 0;
  }

  err = cudaSetDevice(device_id);
  if (err != cudaSuccess) {
    std::cerr << "ERROR: Failed to set CUDA device to " << device_id
              << ": " << cudaGetErrorString(err) << std::endl;
    return false;
  }

  return true;
}

bool CudaUtils::IsDeviceAvailable() {
  int device_count = 0;
  cudaError_t err = cudaGetDeviceCount(&device_count);
  return (err == cudaSuccess && device_count > 0);
}

int CudaUtils::GetDeviceCount() {
  int device_count = 0;
  cudaGetDeviceCount(&device_count);
  return device_count;
}

void CudaUtils::PrintDeviceInfo(int device_id) {
  cudaDeviceProp prop;
  cudaError_t err = cudaGetDeviceProperties(&prop, device_id);

  if (err == cudaSuccess) {
    std::cout << "Device Name: " << prop.name << std::endl;
    std::cout << "Compute Capability: " << prop.major << "." << prop.minor << std::endl;
    std::cout << "Multiprocessors: " << prop.multiProcessorCount << std::endl;
    std::cout << "Max Threads per Multiprocessor: " << prop.maxThreadsPerMultiProcessor << std::endl;
    std::cout << "Clock Rate: " << (prop.clockRate / 1000) << " MHz" << std::endl;
    std::cout << "Total Global Memory: " << (prop.totalGlobalMem / (1024 * 1024)) << " MB" << std::endl;
    std::cout << "Shared Memory per Block: " << (prop.sharedMemPerBlock / 1024) << " KB" << std::endl;
    std::cout << "Max Threads per Block: " << prop.maxThreadsPerBlock << std::endl;
    std::cout << "Warp Size: " << prop.warpSize << std::endl;
  } else {
    std::cerr << "ERROR: Failed to get device properties for device " << device_id
              << ": " << cudaGetErrorString(err) << std::endl;
  }
}

size_t CudaUtils::GetFreeMemory() {
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  cudaMemGetInfo(&free_bytes, &total_bytes);
  return free_bytes;
}

size_t CudaUtils::GetTotalMemory() {
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  cudaMemGetInfo(&free_bytes, &total_bytes);
  return total_bytes;
}

// Memory management
void* CudaUtils::AllocateDevice(size_t bytes) {
  void* ptr = nullptr;
  cudaError_t err = cudaMalloc(&ptr, bytes);
  CheckError(err, __FILE__, __LINE__);
  return ptr;
}

void CudaUtils::FreeDevice(void* ptr) {
  if (ptr != nullptr) {
    cudaError_t err = cudaFree(ptr);
    CheckError(err, __FILE__, __LINE__);
  }
}

void* CudaUtils::AllocatePinnedHost(size_t bytes) {
  void* ptr = nullptr;
  cudaError_t err = cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault);
  CheckError(err, __FILE__, __LINE__);
  return ptr;
}

void CudaUtils::FreePinnedHost(void* ptr) {
  if (ptr != nullptr) {
    cudaError_t err = cudaFreeHost(ptr);
    CheckError(err, __FILE__, __LINE__);
  }
}

// Memory transfer
void CudaUtils::CopyToDevice(void* dst, const void* src, size_t bytes) {
  cudaError_t err = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
  CheckError(err, __FILE__, __LINE__);
}

void CudaUtils::CopyToHost(void* dst, const void* src, size_t bytes) {
  cudaError_t err = cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
  CheckError(err, __FILE__, __LINE__);
}

void CudaUtils::CopyDeviceToDevice(void* dst, const void* src, size_t bytes) {
  cudaError_t err = cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice);
  CheckError(err, __FILE__, __LINE__);
}

// Async memory transfer with streams
void CudaUtils::CopyToDeviceAsync(void* dst, const void* src, size_t bytes,
                                   cudaStream_t stream) {
  cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
  CheckError(err, __FILE__, __LINE__);
}

void CudaUtils::CopyToHostAsync(void* dst, const void* src, size_t bytes,
                                 cudaStream_t stream) {
  cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream);
  CheckError(err, __FILE__, __LINE__);
}

// Stream management
cudaStream_t CudaUtils::CreateStream() {
  cudaStream_t stream = nullptr;
  cudaError_t err = cudaStreamCreate(&stream);
  CheckError(err, __FILE__, __LINE__);
  return stream;
}

void CudaUtils::DestroyStream(cudaStream_t stream) {
  if (stream != nullptr) {
    cudaError_t err = cudaStreamDestroy(stream);
    CheckError(err, __FILE__, __LINE__);
  }
}

void CudaUtils::SynchronizeStream(cudaStream_t stream) {
  cudaError_t err = cudaStreamSynchronize(stream);
  CheckError(err, __FILE__, __LINE__);
}

void CudaUtils::SynchronizeDevice() {
  cudaError_t err = cudaDeviceSynchronize();
  CheckError(err, __FILE__, __LINE__);
}

// Event management (for timing)
cudaEvent_t CudaUtils::CreateEvent() {
  cudaEvent_t event = nullptr;
  cudaError_t err = cudaEventCreate(&event);
  CheckError(err, __FILE__, __LINE__);
  return event;
}

void CudaUtils::DestroyEvent(cudaEvent_t event) {
  if (event != nullptr) {
    cudaError_t err = cudaEventDestroy(event);
    CheckError(err, __FILE__, __LINE__);
  }
}

void CudaUtils::RecordEvent(cudaEvent_t event, cudaStream_t stream) {
  cudaError_t err = cudaEventRecord(event, stream);
  CheckError(err, __FILE__, __LINE__);
}

float CudaUtils::EventElapsedTime(cudaEvent_t start, cudaEvent_t end) {
  float ms = 0.0f;
  cudaError_t err = cudaEventElapsedTime(&ms, start, end);
  CheckError(err, __FILE__, __LINE__);
  return ms;
}

// Error handling
void CudaUtils::CheckError(cudaError_t error, const char* file, int line) {
  if (error != cudaSuccess) {
    std::cerr << "CUDA Error at " << file << ":" << line
              << ": " << GetErrorString(error) << std::endl;
    std::cerr << "Error code: " << error << std::endl;

    // Print additional diagnostic information
    const char* error_name = cudaGetErrorName(error);
    if (error_name != nullptr) {
      std::cerr << "Error name: " << error_name << std::endl;
    }

    // Throw exception to halt execution
    throw std::runtime_error(GetErrorString(error));
  }
}

const char* CudaUtils::GetErrorString(cudaError_t error) {
  return cudaGetErrorString(error);
}

// Device reset (for testing)
void CudaUtils::ResetDevice() {
  cudaError_t err = cudaDeviceReset();
  CheckError(err, __FILE__, __LINE__);
}

}  // namespace pdnsim
