// smkov GPU OpenCL dynamic loader (zero build-time GPU SDK required).
//
// Loads the platform's OpenCL runtime library at first use (OpenCL.dll on
// Windows, libOpenCL.so.1 / libOpenCL.so on Linux, OpenCL.framework on macOS).
// When no OpenCL runtime is installed, api().ok stays false and callers fall
// back to the CPU engine without error. No OpenCL headers are needed.

#ifndef SMKOV_GPU_OPENCL_LOADER_H
#define SMKOV_GPU_OPENCL_LOADER_H

#include <smkov/module/shared_library.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace smkov {
namespace gpu {
namespace cl {

using cl_int = std::int32_t;
using cl_uint = std::uint32_t;
using cl_ulong = std::uint64_t;
using cl_bool = cl_uint;
using cl_handle = void*;

// Status codes
constexpr cl_int kSuccess = 0;

// Device types
constexpr cl_ulong kDeviceTypeCpu = 1ULL << 1;
constexpr cl_ulong kDeviceTypeGpu = 1ULL << 2;
constexpr cl_ulong kDeviceTypeAccelerator = 1ULL << 3;
constexpr cl_ulong kDeviceTypeAll = 0xFFFFFFFFULL;

// Platform info queries
constexpr cl_uint kPlatformProfile = 0x0900;
constexpr cl_uint kPlatformVersion = 0x0901;
constexpr cl_uint kPlatformName = 0x0902;
constexpr cl_uint kPlatformVendor = 0x0903;

// Device info queries
constexpr cl_uint kDeviceType = 0x1000;
constexpr cl_uint kDeviceVendorId = 0x1001;
constexpr cl_uint kDeviceMaxComputeUnits = 0x1002;
constexpr cl_uint kDeviceMaxWorkGroupSize = 0x1004;
constexpr cl_uint kDevicePreferredVectorWidthDouble = 0x100B;
constexpr cl_uint kDeviceMaxClockFrequency = 0x100C;
constexpr cl_uint kDeviceMaxMemAllocSize = 0x1010;
constexpr cl_uint kDeviceGlobalMemSize = 0x101F;
constexpr cl_uint kDeviceLocalMemSize = 0x1023;
constexpr cl_uint kDeviceAvailable = 0x1027;
constexpr cl_uint kDeviceCompilerAvailable = 0x1028;
constexpr cl_uint kDeviceName = 0x102B;
constexpr cl_uint kDeviceVendor = 0x102C;
constexpr cl_uint kDriverVersion = 0x102D;
constexpr cl_uint kDeviceVersion = 0x102F;
constexpr cl_uint kDeviceExtensions = 0x1030;
constexpr cl_uint kDeviceDoubleFpConfig = 0x1032;

// Double FP config flags (IEEE-754)
constexpr cl_ulong kFpDenorm = 1ULL << 0;
constexpr cl_ulong kFpInfNan = 1ULL << 1;
constexpr cl_ulong kFpRoundToNearest = 1ULL << 2;
constexpr cl_ulong kFpFma = 1ULL << 5;
constexpr cl_ulong kFpSoftFloat = 1ULL << 6;

// Memory flags
constexpr cl_ulong kMemReadWrite = 1ULL << 0;
constexpr cl_ulong kMemWriteOnly = 1ULL << 1;
constexpr cl_ulong kMemReadOnly = 1ULL << 2;
constexpr cl_ulong kMemAllocHostPtr = 1ULL << 4;
constexpr cl_ulong kMemCopyHostPtr = 1ULL << 5;

// Map flags
constexpr cl_ulong kMapRead = 1ULL << 0;
constexpr cl_ulong kMapWrite = 1ULL << 1;

// Program info & build info
constexpr cl_uint kProgramBinarySizes = 0x1165;
constexpr cl_uint kProgramBinaries = 0x1166;
constexpr cl_uint kProgramBuildLog = 0x1183;

// Kernel work-group info
constexpr cl_uint kKernelWorkGroupSize = 0x11B0;
constexpr cl_uint kKernelLocalMemSize = 0x11B2;
constexpr cl_uint kKernelPreferredWorkGroupSizeMultiple = 0x11B3;
constexpr cl_uint kKernelPrivateMemSize = 0x11B4;

struct Api {
  cl_int (*GetPlatformIDs)(cl_uint, cl_handle*, cl_uint*) = nullptr;
  cl_int (*GetPlatformInfo)(cl_handle, cl_uint, std::size_t, void*, std::size_t*) = nullptr;
  cl_int (*GetDeviceIDs)(cl_handle, cl_ulong, cl_uint, cl_handle*, cl_uint*) = nullptr;
  cl_int (*GetDeviceInfo)(cl_handle, cl_uint, std::size_t, void*, std::size_t*) = nullptr;
  cl_handle (*CreateContext)(const std::intptr_t*, cl_uint, const cl_handle*, void*, void*,
                             cl_int*) = nullptr;
  cl_handle (*CreateCommandQueue)(cl_handle, cl_handle, cl_ulong, cl_int*) = nullptr;
  cl_handle (*CreateProgramWithSource)(cl_handle, cl_uint, const char**, const std::size_t*,
                                       cl_int*) = nullptr;
  cl_handle (*CreateProgramWithBinary)(cl_handle, cl_uint, const cl_handle*, const std::size_t*,
                                       const unsigned char**, cl_int*, cl_int*) = nullptr;
  cl_int (*GetProgramInfo)(cl_handle, cl_uint, std::size_t, void*, std::size_t*) = nullptr;
  cl_int (*BuildProgram)(cl_handle, cl_uint, const cl_handle*, const char*, void*, void*) = nullptr;
  cl_int (*GetProgramBuildInfo)(cl_handle, cl_handle, cl_uint, std::size_t, void*,
                                std::size_t*) = nullptr;
  cl_handle (*CreateKernel)(cl_handle, const char*, cl_int*) = nullptr;
  cl_int (*GetKernelWorkGroupInfo)(cl_handle, cl_handle, cl_uint, std::size_t, void*,
                                   std::size_t*) = nullptr;
  cl_handle (*CreateBuffer)(cl_handle, cl_ulong, std::size_t, void*, cl_int*) = nullptr;
  cl_int (*SetKernelArg)(cl_handle, cl_uint, std::size_t, const void*) = nullptr;
  cl_int (*EnqueueNDRangeKernel)(cl_handle, cl_handle, cl_uint, const std::size_t*,
                                 const std::size_t*, const std::size_t*, cl_uint, const void*,
                                 void*) = nullptr;
  cl_int (*EnqueueReadBuffer)(cl_handle, cl_handle, cl_bool, std::size_t, std::size_t, void*,
                              cl_uint, const void*, void*) = nullptr;
  cl_int (*EnqueueWriteBuffer)(cl_handle, cl_handle, cl_bool, std::size_t, std::size_t, const void*,
                               cl_uint, const void*, void*) = nullptr;
  void* (*EnqueueMapBuffer)(cl_handle, cl_handle, cl_bool, cl_ulong, std::size_t, std::size_t,
                            cl_uint, const void*, void*, cl_int*) = nullptr;
  cl_int (*EnqueueUnmapMemObject)(cl_handle, cl_handle, void*, cl_uint, const void*,
                                  void*) = nullptr;
  cl_int (*Flush)(cl_handle) = nullptr;
  cl_int (*Finish)(cl_handle) = nullptr;
  cl_int (*WaitForEvents)(cl_uint, const cl_handle*) = nullptr;
  cl_int (*ReleaseEvent)(cl_handle) = nullptr;
  cl_int (*ReleaseMemObject)(cl_handle) = nullptr;
  cl_int (*ReleaseKernel)(cl_handle) = nullptr;
  cl_int (*ReleaseProgram)(cl_handle) = nullptr;
  cl_int (*ReleaseCommandQueue)(cl_handle) = nullptr;
  cl_int (*ReleaseContext)(cl_handle) = nullptr;
  bool ok = false;
  std::string load_error;
};

inline Api load_api() {
  Api a;
#ifdef _WIN32
  smkov::detail::SharedLibrary lib(L"OpenCL.dll");
#elif defined(__APPLE__)
  smkov::detail::SharedLibrary lib("/System/Library/Frameworks/OpenCL.framework/OpenCL");
#else
  smkov::detail::SharedLibrary lib("libOpenCL.so.1");
  lib.open("libOpenCL.so");
#endif
  if (!lib) {
    a.load_error = "OpenCL runtime library not found";
    return a;
  }
  bool all = true;
#define SMKOV_LOAD_CL(field)                              \
  do {                                                    \
    a.field = lib.symbol<decltype(a.field)>("cl" #field); \
    if (a.field == nullptr) {                             \
      all = false;                                        \
      if (a.load_error.empty())                           \
        a.load_error = "missing symbol cl" #field;        \
    }                                                     \
  } while (0)

  SMKOV_LOAD_CL(GetPlatformIDs);
  SMKOV_LOAD_CL(GetPlatformInfo);
  SMKOV_LOAD_CL(GetDeviceIDs);
  SMKOV_LOAD_CL(GetDeviceInfo);
  SMKOV_LOAD_CL(CreateContext);
  SMKOV_LOAD_CL(CreateCommandQueue);
  SMKOV_LOAD_CL(CreateProgramWithSource);
  SMKOV_LOAD_CL(BuildProgram);
  SMKOV_LOAD_CL(GetProgramBuildInfo);
  SMKOV_LOAD_CL(CreateKernel);
  SMKOV_LOAD_CL(GetKernelWorkGroupInfo);
  SMKOV_LOAD_CL(CreateBuffer);
  SMKOV_LOAD_CL(SetKernelArg);
  SMKOV_LOAD_CL(EnqueueNDRangeKernel);
  SMKOV_LOAD_CL(EnqueueReadBuffer);
  SMKOV_LOAD_CL(EnqueueWriteBuffer);
  SMKOV_LOAD_CL(Finish);
  SMKOV_LOAD_CL(ReleaseMemObject);
  SMKOV_LOAD_CL(ReleaseKernel);
  SMKOV_LOAD_CL(ReleaseProgram);
  SMKOV_LOAD_CL(ReleaseCommandQueue);
  SMKOV_LOAD_CL(ReleaseContext);
#undef SMKOV_LOAD_CL
  if (!all) {
    Api unavailable;
    unavailable.load_error = std::move(a.load_error);
    return unavailable;
  }
  // Optional binary-caching and async-event symbols (do not fail OpenCL discovery if absent).
  a.CreateProgramWithBinary =
      lib.symbol<decltype(a.CreateProgramWithBinary)>("clCreateProgramWithBinary");
  a.GetProgramInfo = lib.symbol<decltype(a.GetProgramInfo)>("clGetProgramInfo");
  a.Flush = lib.symbol<decltype(a.Flush)>("clFlush");
  a.WaitForEvents = lib.symbol<decltype(a.WaitForEvents)>("clWaitForEvents");
  a.ReleaseEvent = lib.symbol<decltype(a.ReleaseEvent)>("clReleaseEvent");
  a.EnqueueMapBuffer = lib.symbol<decltype(a.EnqueueMapBuffer)>("clEnqueueMapBuffer");
  a.EnqueueUnmapMemObject =
      lib.symbol<decltype(a.EnqueueUnmapMemObject)>("clEnqueueUnmapMemObject");
  a.ok = true;
  lib.keep_for_process();
  return a;
}

// Thread-safe lazy singleton for the OpenCL runtime API.
inline const Api& api() {
  static const Api instance = load_api();
  return instance;
}

inline std::string query_string(cl_int (*getter)(cl_handle, cl_uint, std::size_t, void*,
                                                 std::size_t*),
                                cl_handle h, cl_uint param) {
  std::size_t len = 0;
  if (getter(h, param, 0, nullptr, &len) != kSuccess || len == 0)
    return "";
  std::vector<char> buf(len + 1, '\0');
  if (getter(h, param, len, buf.data(), nullptr) != kSuccess)
    return "";
  std::string s(buf.data());
  while (!s.empty() &&
         (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
    s.pop_back();
  return s;
}

// RAII wrapper for OpenCL objects.
template <cl_int (*Api::*ReleaseFn)(cl_handle)>
class ScopedHandle {
 public:
  ScopedHandle() = default;
  explicit ScopedHandle(cl_handle h) : h_(h) {}
  ~ScopedHandle() {
    reset();
  }
  ScopedHandle(const ScopedHandle&) = delete;
  ScopedHandle& operator=(const ScopedHandle&) = delete;
  ScopedHandle(ScopedHandle&& other) noexcept : h_(other.h_) {
    other.h_ = nullptr;
  }
  ScopedHandle& operator=(ScopedHandle&& other) noexcept {
    if (this != &other) {
      reset();
      h_ = other.h_;
      other.h_ = nullptr;
    }
    return *this;
  }
  void reset(cl_handle next = nullptr) {
    if (h_ != nullptr && api().ok)
      (api().*ReleaseFn)(h_);
    h_ = next;
  }
  cl_handle get() const {
    return h_;
  }
  explicit operator bool() const {
    return h_ != nullptr;
  }

 private:
  cl_handle h_ = nullptr;
};

using ScopedContext = ScopedHandle<&Api::ReleaseContext>;
using ScopedQueue = ScopedHandle<&Api::ReleaseCommandQueue>;
using ScopedProgram = ScopedHandle<&Api::ReleaseProgram>;
using ScopedKernel = ScopedHandle<&Api::ReleaseKernel>;
using ScopedBuffer = ScopedHandle<&Api::ReleaseMemObject>;
using ScopedEvent = ScopedHandle<&Api::ReleaseEvent>;

inline std::string program_build_log(cl_handle program, cl_handle device_id,
                                     std::size_t max_chars = 0) {
  const Api& a = api();
  if (!a.ok || program == nullptr || device_id == nullptr)
    return "";
  std::size_t log_len = 0;
  a.GetProgramBuildInfo(program, device_id, kProgramBuildLog, 0, nullptr, &log_len);
  if (log_len == 0)
    return "";
  std::string log(log_len + 1, '\0');
  a.GetProgramBuildInfo(program, device_id, kProgramBuildLog, log_len, log.data(), nullptr);
  log.resize(std::strlen(log.c_str()));
  if (max_chars > 0 && log.size() > max_chars)
    log.resize(max_chars);
  return log;
}

inline ScopedProgram build_program_from_source(cl_handle context, cl_handle device_id,
                                               std::string_view source, std::string& err,
                                               const char* label = "OpenCL",
                                               std::size_t log_limit = 0) {
  const Api& a = api();
  const char* text = source.data();
  const std::size_t length = source.size();
  cl_int status = kSuccess;
  ScopedProgram program(a.CreateProgramWithSource(context, 1, &text, &length, &status));
  if (!program || status != kSuccess) {
    err = "clCreateProgramWithSource failed (" + std::to_string(status) + ")";
    return {};
  }
  // The host and the OpenCL kernels share strict IEEE-754 semantics.
  status = a.BuildProgram(program.get(), 1, &device_id, "", nullptr, nullptr);
  if (status != kSuccess) {
    err = std::string(label) + " build failed (" + std::to_string(status) +
          "): " + program_build_log(program.get(), device_id, log_limit);
    return {};
  }
  return program;
}

inline bool create_context_and_queue(cl_handle device_id, ScopedContext& ctx, ScopedQueue& queue,
                                     std::string& err) {
  const Api& a = api();
  if (!a.ok) {
    err = a.load_error.empty() ? "OpenCL runtime not loaded" : a.load_error;
    return false;
  }
  cl_int st = kSuccess;
  ctx.reset(a.CreateContext(nullptr, 1, &device_id, nullptr, nullptr, &st));
  if (!ctx || st != kSuccess) {
    err = "clCreateContext failed (" + std::to_string(st) + ")";
    return false;
  }
  queue.reset(a.CreateCommandQueue(ctx.get(), device_id, 0, &st));
  if (!queue || st != kSuccess) {
    ctx.reset();
    err = "clCreateCommandQueue failed (" + std::to_string(st) + ")";
    return false;
  }
  return true;
}

template <class T>
inline bool set_kernel_arg(cl_handle kernel, cl_uint index, const T& value) {
  return api().SetKernelArg(kernel, index, sizeof(T), &value) == kSuccess;
}

}  // namespace cl
}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_OPENCL_LOADER_H
