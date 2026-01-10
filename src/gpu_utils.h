// PDNSim - GPU Accelerated Power Distribution Network Simulator
// GPU Utility Functions Header

#ifndef PDNSIM_GPU_UTILS_H_
#define PDNSIM_GPU_UTILS_H_

#include <cuda_runtime.h>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace pdnsim {

// CUDA error checking macro
#define CUDA_CHECK(call) \
  ::pdnsim::CudaUtils::CheckError((call), __FILE__, __LINE__)

#define CUDA_CHECK_LAST_ERROR() \
  CUDA_CHECK(cudaPeekAtLastError())

// GPU utility class for memory management and error handling
class CudaUtils {
public:
  // Device initialization
  static bool InitializeDevice(int device_id = 0);
  static bool IsDeviceAvailable();
  static int GetDeviceCount();
  static void PrintDeviceInfo(int device_id = 0);
  static size_t GetFreeMemory();
  static size_t GetTotalMemory();

  // Memory management
  static void* AllocateDevice(size_t bytes);
  static void FreeDevice(void* ptr);
  static void* AllocatePinnedHost(size_t bytes);  // Page-locked for faster transfers
  static void FreePinnedHost(void* ptr);

  // Memory transfer
  static void CopyToDevice(void* dst, const void* src, size_t bytes);
  static void CopyToHost(void* dst, const void* src, size_t bytes);
  static void CopyDeviceToDevice(void* dst, const void* src, size_t bytes);

  // Memory operations
  static void MemsetZero(void* d_ptr, size_t bytes);

  // Async memory transfer with streams
  static void CopyToDeviceAsync(void* dst, const void* src, size_t bytes,
                                 cudaStream_t stream);
  static void CopyToHostAsync(void* dst, const void* src, size_t bytes,
                               cudaStream_t stream);

  // Stream management
  static cudaStream_t CreateStream();
  static void DestroyStream(cudaStream_t stream);
  static void SynchronizeStream(cudaStream_t stream);
  static void SynchronizeDevice();

  // Event management (for timing)
  static cudaEvent_t CreateEvent();
  static void DestroyEvent(cudaEvent_t event);
  static void RecordEvent(cudaEvent_t event, cudaStream_t stream = 0);
  static float EventElapsedTime(cudaEvent_t start, cudaEvent_t end);

  // Error handling
  static void CheckError(cudaError_t error, const char* file, int line);
  static const char* GetErrorString(cudaError_t error);

  // Device reset (for testing)
  static void ResetDevice();

private:
  // Private constructor - static class
  CudaUtils() = delete;
  ~CudaUtils() = delete;
};

// RAII wrapper for CUDA device memory
class CudaDevicePointer {
public:
  explicit CudaDevicePointer(size_t bytes)
      : ptr_(nullptr), bytes_(bytes) {
    ptr_ = CudaUtils::AllocateDevice(bytes);
  }

  ~CudaDevicePointer() {
    if (ptr_ != nullptr) {
      CudaUtils::FreeDevice(ptr_);
    }
  }

  // Disable copy
  CudaDevicePointer(const CudaDevicePointer&) = delete;
  CudaDevicePointer& operator=(const CudaDevicePointer&) = delete;

  // Enable move
  CudaDevicePointer(CudaDevicePointer&& other) noexcept
      : ptr_(other.ptr_), bytes_(other.bytes_) {
    other.ptr_ = nullptr;
    other.bytes_ = 0;
  }

  CudaDevicePointer& operator=(CudaDevicePointer&& other) noexcept {
    if (this != &other) {
      if (ptr_ != nullptr) {
        CudaUtils::FreeDevice(ptr_);
      }
      ptr_ = other.ptr_;
      bytes_ = other.bytes_;
      other.ptr_ = nullptr;
      other.bytes_ = 0;
    }
    return *this;
  }

  void* get() const { return ptr_; }
  size_t size() const { return bytes_; }

  // Copy data to/from device
  void CopyFromHost(const void* src) {
    CudaUtils::CopyToDevice(ptr_, src, bytes_);
  }

  void CopyToHost(void* dst) const {
    CudaUtils::CopyToHost(dst, ptr_, bytes_);
  }

private:
  void* ptr_;
  size_t bytes_;
};

// RAII wrapper for CUDA stream
class CudaStream {
public:
  CudaStream() : stream_(CudaUtils::CreateStream()) {}

  ~CudaStream() {
    if (stream_ != nullptr) {
      CudaUtils::DestroyStream(stream_);
    }
  }

  // Disable copy
  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;

  cudaStream_t get() const { return stream_; }

  void Synchronize() const {
    CudaUtils::SynchronizeStream(stream_);
  }

private:
  cudaStream_t stream_;
};

// RAII wrapper for CUDA event
class CudaEvent {
public:
  CudaEvent() : event_(CudaUtils::CreateEvent()) {}

  ~CudaEvent() {
    if (event_ != nullptr) {
      CudaUtils::DestroyEvent(event_);
    }
  }

  // Disable copy
  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;

  cudaEvent_t get() const { return event_; }

  void Record(cudaStream_t stream = 0) const {
    CudaUtils::RecordEvent(event_, stream);
  }

private:
  cudaEvent_t event_;
};

// Scoped timer for CUDA operations
class CudaTimer {
public:
  explicit CudaTimer(cudaStream_t stream = 0)
      : stream_(stream), elapsed_ms_(0.0f) {
    start_event_ = CudaUtils::CreateEvent();
    stop_event_ = CudaUtils::CreateEvent();
    CudaUtils::RecordEvent(start_event_, stream_);
  }

  ~CudaTimer() {
    if (start_event_ != nullptr) {
      CudaUtils::DestroyEvent(start_event_);
    }
    if (stop_event_ != nullptr) {
      CudaUtils::DestroyEvent(stop_event_);
    }
  }

  // Disable copy and move
  CudaTimer(const CudaTimer&) = delete;
  CudaTimer& operator=(const CudaTimer&) = delete;
  CudaTimer(CudaTimer&&) = delete;
  CudaTimer& operator=(CudaTimer&&) = delete;

  float Stop() {
    CudaUtils::RecordEvent(stop_event_, stream_);
    CudaUtils::SynchronizeStream(stream_);
    elapsed_ms_ = CudaUtils::EventElapsedTime(start_event_, stop_event_);
    return elapsed_ms_;
  }

  float GetElapsedTime() const { return elapsed_ms_; }

private:
  cudaStream_t stream_;
  cudaEvent_t start_event_;
  cudaEvent_t stop_event_;
  float elapsed_ms_;
};

}  // namespace pdnsim

#endif  // PDNSIM_GPU_UTILS_H_
