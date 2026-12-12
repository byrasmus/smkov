// smkov GPU device discovery and hardware classification.
//
// Enumerates OpenCL devices across all installed vendors (NVIDIA, AMD, Intel,
// Apple, and other OpenCL runtimes) and derives hardware properties needed by
// the automatic planner: strict IEEE-754 FP64 capability, estimated FP64
// throughput tier, compute units, memory ceilings, and native warp/wavefront/
// sub-group width.

#ifndef SMKOV_GPU_DEVICE_H
#define SMKOV_GPU_DEVICE_H

#include <smkov/gpu/kernel_types.h>
#include <smkov/gpu/opencl_loader.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace smkov {
namespace gpu {

enum class Vendor { Nvidia, Amd, Intel, Apple, Other };

enum class Fp64Tier {
  None,            // no IEEE-754 FP64 support
  EmulatedOrSlow,  // software-emulated or very low FP64 rate (<= 1:64)
  Consumer,        // consumer GPU FP64 rate (~1:32 of FP32, e.g. GeForce/Radeon RX)
  Datacenter       // full- or half-rate FP64 (1:2 to 1:1, e.g. A100/H100/MI250/MI300/Max)
};

struct DeviceInfo {
  int index = -1;
  cl::cl_handle platform_id = nullptr;
  cl::cl_handle device_id = nullptr;

  std::string platform;
  std::string name;
  std::string vendor_name;
  std::string driver_version;
  std::string device_version;
  std::string extensions;
  std::string unavailable_reason;
  std::string fp32_unavailable_reason;

  Vendor vendor = Vendor::Other;
  std::uint64_t device_type = 0;
  std::uint32_t vendor_id = 0;
  std::uint32_t compute_units = 0;
  std::uint32_t max_clock_mhz = 0;
  std::uint32_t preferred_double_width = 1;
  std::size_t max_work_group_size = 64;
  std::uint64_t local_mem_bytes = 0;
  std::uint64_t global_mem_bytes = 0;
  std::uint64_t max_mem_alloc_bytes = 0;
  std::uint64_t fp64_config = 0;
  bool available = false;
  bool compiler_available = false;

  // Derived hardware characteristics (refined by clGetKernelWorkGroupInfo after build).
  std::uint32_t subgroup_width = 32;
  Fp64Tier fp64_tier = Fp64Tier::None;
  double est_fp64_gflops = 0.0;
  double est_fp32_gflops = 0.0;

  bool is_gpu() const {
    return (device_type & cl::kDeviceTypeGpu) != 0;
  }
  bool is_cpu() const {
    return (device_type & cl::kDeviceTypeCpu) != 0;
  }
  bool is_accelerator() const {
    return (device_type & cl::kDeviceTypeAccelerator) != 0;
  }

  // Strict IEEE-754 FP64 check: requires cl_khr_fp64 extension, non-zero
  // double_fp_config with round-to-nearest and Inf/NaN, and available compiler.
  bool supports_fp64() const {
    return available && compiler_available && fp64_tier != Fp64Tier::None &&
           unavailable_reason.empty();
  }

  // IEEE-754 FP32 check: OpenCL 1.2 mandates single-precision float on all
  // available devices with a compiler (including Apple Silicon & no-FP64 GPUs).
  bool supports_fp32() const {
    return available && compiler_available && fp32_unavailable_reason.empty();
  }

  bool supports(Precision p) const {
    return (p == Precision::Float32) ? supports_fp32() : supports_fp64();
  }

  double est_gflops(Precision p) const {
    if (p == Precision::Float32)
      return est_fp32_gflops > 0.0 ? est_fp32_gflops : est_fp64_gflops * 2.0;
    return est_fp64_gflops;
  }

  std::string fingerprint() const {
    return vendor_name + "|" + name + "|" + driver_version + "|" + std::to_string(compute_units);
  }
};

namespace detail {

inline std::string to_lower(std::string s) {
  for (char& c : s)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

inline bool contains_ci(const std::string& haystack, const char* needle) {
  return to_lower(haystack).find(to_lower(needle)) != std::string::npos;
}

inline Vendor classify_vendor(std::uint32_t vendor_id, const std::string& vendor_name,
                              const std::string& platform) {
  if (vendor_id == 0x10DE || contains_ci(vendor_name, "nvidia") ||
      contains_ci(platform, "nvidia")) {
    return Vendor::Nvidia;
  }
  if (vendor_id == 0x1002 || contains_ci(vendor_name, "amd") ||
      contains_ci(vendor_name, "advanced micro") || contains_ci(platform, "rocm") ||
      contains_ci(platform, "amd")) {
    return Vendor::Amd;
  }
  if (vendor_id == 0x8086 || contains_ci(vendor_name, "intel") || contains_ci(platform, "intel")) {
    return Vendor::Intel;
  }
  if (vendor_id == 0x1027F00 || contains_ci(vendor_name, "apple") ||
      contains_ci(platform, "apple")) {
    return Vendor::Apple;
  }
  return Vendor::Other;
}

inline std::uint32_t infer_subgroup_width(Vendor vendor, const std::string& name,
                                          std::uint64_t device_type) {
  if ((device_type & cl::kDeviceTypeCpu) != 0)
    return 16;
  switch (vendor) {
    case Vendor::Nvidia:
      return 32;  // warp size
    case Vendor::Amd: {
      // RDNA consumer GPUs (RX 5000/6000/7000/9000, gfx10xx/11xx/12xx) support wave32;
      // CDNA/GCN datacenter GPUs (Instinct MI, Vega, gfx9xx) run wave64.
      if (contains_ci(name, "gfx10") || contains_ci(name, "gfx11") || contains_ci(name, "gfx12") ||
          contains_ci(name, "rx 5") || contains_ci(name, "rx 6") || contains_ci(name, "rx 7") ||
          contains_ci(name, "rx 9")) {
        return 32;
      }
      return 64;  // wavefront size
    }
    case Vendor::Intel:
      return 16;  // Xe/Gen EU SIMD width
    case Vendor::Apple:
      return 32;
    default:
      return 32;
  }
}

// Whether `low` names the model `tag`. A digit after the tag makes another model: "a100"
// is in "a100-sxm4" and in "rtx a1000", a laptop GPU.
inline bool names_model(const std::string& low, const std::string& tag) {
  for (std::size_t at = low.find(tag); at != std::string::npos; at = low.find(tag, at + 1)) {
    const std::size_t end = at + tag.size();
    if (end == low.size() || std::isdigit(static_cast<unsigned char>(low[end])) == 0)
      return true;
  }
  return false;
}

inline bool is_datacenter_fp64_gpu(Vendor vendor, const std::string& name) {
  const std::string low = to_lower(name);
  if (vendor == Vendor::Nvidia) {
    for (const char* tag : {"tesla", "gv100", "v100", "p100", "a100", "a30", "h100", "h200", "b100",
                            "b200", "b300", "gb200", "gb300", "gh200", "titan v", "k80", "k40"}) {
      if (names_model(low, tag))
        return true;
    }
    return false;
  }
  if (vendor == Vendor::Amd) {
    for (const char* tag :
         {"instinct", "mi50", "mi60", "mi100", "mi210", "mi250", "mi300", "mi325", "mi350", "mi355",
          "radeon vii", "gfx90a", "gfx942", "gfx908", "gfx906"}) {
      if (names_model(low, tag))
        return true;
    }
    return false;
  }
  if (vendor == Vendor::Intel) {
    for (const char* tag : {"data center gpu max", "ponte vecchio", "max 1100", "max 1550"}) {
      if (names_model(low, tag))
        return true;
    }
    return false;
  }
  return false;
}

inline void classify_fp64(DeviceInfo& d) {
  const double clock_ghz = d.max_clock_mhz > 0 ? static_cast<double>(d.max_clock_mhz) * 1e-3 : 1.2;
  const double cus = static_cast<double>(std::max<std::uint32_t>(1, d.compute_units));

  if (!d.available) {
    d.fp64_tier = Fp64Tier::None;
    d.unavailable_reason = "device marked unavailable by driver";
    d.fp32_unavailable_reason = d.unavailable_reason;
    return;
  }
  if (!d.compiler_available) {
    d.fp64_tier = Fp64Tier::None;
    d.unavailable_reason = "OpenCL compiler unavailable on device";
    d.fp32_unavailable_reason = d.unavailable_reason;
    return;
  }

  // Estimate FP32 throughput independently of FP64 (consumer GPUs and Apple Silicon
  // deliver full FP32 rate even when FP64 is 1:32 or absent).
  if (d.is_cpu()) {
    const double vw = static_cast<double>(std::max<std::uint32_t>(4, d.preferred_double_width * 2));
    d.est_fp32_gflops = cus * vw * 2.0 * clock_ghz;
  } else if (d.vendor == Vendor::Nvidia || d.vendor == Vendor::Amd || d.vendor == Vendor::Apple) {
    // Modern NVIDIA SM / AMD CU / Apple GPU core: ~128 FP32 FLOPs/cycle/CU.
    d.est_fp32_gflops = cus * 128.0 * clock_ghz;
  } else {
    // Intel Xe/Gen EU and generic GPUs: ~64 FP32 FLOPs/cycle/CU.
    d.est_fp32_gflops = cus * 64.0 * clock_ghz;
  }

  const bool has_ext = d.extensions.find("cl_khr_fp64") != std::string::npos;
  const std::uint64_t ieee_req = cl::kFpRoundToNearest | cl::kFpInfNan;
  if (!has_ext || d.fp64_config == 0 || (d.fp64_config & ieee_req) != ieee_req) {
    d.fp64_tier = Fp64Tier::None;
    d.unavailable_reason = "no IEEE-754 float64 (cl_khr_fp64)";
    return;
  }

  if ((d.fp64_config & cl::kFpSoftFloat) != 0) {
    d.fp64_tier = Fp64Tier::EmulatedOrSlow;
    d.est_fp64_gflops = cus * 1.0 * clock_ghz;
    return;
  }
  if (d.is_cpu()) {
    d.fp64_tier = Fp64Tier::Consumer;
    const double vw = static_cast<double>(std::max<std::uint32_t>(2, d.preferred_double_width));
    d.est_fp64_gflops = cus * vw * 2.0 * clock_ghz;
    return;
  }
  if (is_datacenter_fp64_gpu(d.vendor, d.name)) {
    d.fp64_tier = Fp64Tier::Datacenter;
    // Hopper/Blackwell and CDNA3 execute 128 vector FP64 FLOPs/cycle/CU;
    // earlier Volta/Ampere/CDNA1-2/Ponte Vecchio execute ~64 FLOPs/cycle/CU.
    const std::string low = to_lower(d.name);
    bool wide_dc = false;
    for (const char* tag : {"h100", "h200", "gh200", "b100", "b200", "b300", "gb200", "gb300",
                            "mi300", "mi325", "mi350", "mi355", "gfx942"}) {
      if (low.find(tag) != std::string::npos) {
        wide_dc = true;
        break;
      }
    }
    const double flops_per_cu_cycle = wide_dc ? 128.0 : 64.0;
    d.est_fp64_gflops = cus * flops_per_cu_cycle * clock_ghz;
    return;
  }
  // Consumer GPUs typically run FP64 at 1:32 or 1:64 of FP32 (~2-4 FP64 FLOPs/cycle/CU).
  d.fp64_tier = Fp64Tier::Consumer;
  const double flops_per_cu_cycle = (d.vendor == Vendor::Nvidia) ? 4.0 : 4.0;
  d.est_fp64_gflops = cus * flops_per_cu_cycle * clock_ghz;
}

}  // namespace detail

inline const char* vendor_label(Vendor v) {
  switch (v) {
    case Vendor::Nvidia:
      return "NVIDIA";
    case Vendor::Amd:
      return "AMD";
    case Vendor::Intel:
      return "Intel";
    case Vendor::Apple:
      return "Apple";
    default:
      return "Other";
  }
}

inline const char* fp64_tier_label(Fp64Tier t) {
  switch (t) {
    case Fp64Tier::Datacenter:
      return "datacenter-fp64";
    case Fp64Tier::Consumer:
      return "consumer-fp64";
    case Fp64Tier::EmulatedOrSlow:
      return "emulated-fp64";
    default:
      return "no-fp64";
  }
}

// Enumerate all OpenCL devices visible to the runtime. Never throws.
inline std::vector<DeviceInfo> list_devices() {
  std::vector<DeviceInfo> out;
  const cl::Api& a = cl::api();
  if (!a.ok)
    return out;

  cl::cl_uint n_platforms = 0;
  if (a.GetPlatformIDs(0, nullptr, &n_platforms) != cl::kSuccess || n_platforms == 0)
    return out;
  std::vector<cl::cl_handle> platforms(n_platforms);
  if (a.GetPlatformIDs(n_platforms, platforms.data(), nullptr) != cl::kSuccess)
    return out;

  int idx = 0;
  for (cl::cl_handle plat : platforms) {
    const std::string plat_name = cl::query_string(a.GetPlatformInfo, plat, cl::kPlatformName);
    cl::cl_uint n_devices = 0;
    if (a.GetDeviceIDs(plat, cl::kDeviceTypeAll, 0, nullptr, &n_devices) != cl::kSuccess ||
        n_devices == 0)
      continue;
    std::vector<cl::cl_handle> dev_ids(n_devices);
    if (a.GetDeviceIDs(plat, cl::kDeviceTypeAll, n_devices, dev_ids.data(), nullptr) !=
        cl::kSuccess)
      continue;

    for (cl::cl_handle dev : dev_ids) {
      DeviceInfo d;
      d.index = idx++;
      d.platform_id = plat;
      d.device_id = dev;
      d.platform = plat_name;
      d.name = cl::query_string(a.GetDeviceInfo, dev, cl::kDeviceName);
      d.vendor_name = cl::query_string(a.GetDeviceInfo, dev, cl::kDeviceVendor);
      d.driver_version = cl::query_string(a.GetDeviceInfo, dev, cl::kDriverVersion);
      d.device_version = cl::query_string(a.GetDeviceInfo, dev, cl::kDeviceVersion);
      d.extensions = cl::query_string(a.GetDeviceInfo, dev, cl::kDeviceExtensions);

      a.GetDeviceInfo(dev, cl::kDeviceType, sizeof(d.device_type), &d.device_type, nullptr);
      a.GetDeviceInfo(dev, cl::kDeviceVendorId, sizeof(d.vendor_id), &d.vendor_id, nullptr);
      a.GetDeviceInfo(dev, cl::kDeviceMaxComputeUnits, sizeof(d.compute_units), &d.compute_units,
                      nullptr);
      a.GetDeviceInfo(dev, cl::kDeviceMaxClockFrequency, sizeof(d.max_clock_mhz), &d.max_clock_mhz,
                      nullptr);
      a.GetDeviceInfo(dev, cl::kDevicePreferredVectorWidthDouble, sizeof(d.preferred_double_width),
                      &d.preferred_double_width, nullptr);
      a.GetDeviceInfo(dev, cl::kDeviceMaxWorkGroupSize, sizeof(d.max_work_group_size),
                      &d.max_work_group_size, nullptr);
      a.GetDeviceInfo(dev, cl::kDeviceLocalMemSize, sizeof(d.local_mem_bytes), &d.local_mem_bytes,
                      nullptr);
      a.GetDeviceInfo(dev, cl::kDeviceGlobalMemSize, sizeof(d.global_mem_bytes),
                      &d.global_mem_bytes, nullptr);
      a.GetDeviceInfo(dev, cl::kDeviceMaxMemAllocSize, sizeof(d.max_mem_alloc_bytes),
                      &d.max_mem_alloc_bytes, nullptr);
      a.GetDeviceInfo(dev, cl::kDeviceDoubleFpConfig, sizeof(d.fp64_config), &d.fp64_config,
                      nullptr);

      cl::cl_bool avail = 0;
      cl::cl_bool comp = 0;
      a.GetDeviceInfo(dev, cl::kDeviceAvailable, sizeof(avail), &avail, nullptr);
      a.GetDeviceInfo(dev, cl::kDeviceCompilerAvailable, sizeof(comp), &comp, nullptr);
      d.available = avail != 0;
      d.compiler_available = comp != 0;

      if (d.max_mem_alloc_bytes == 0 || d.max_mem_alloc_bytes > d.global_mem_bytes) {
        d.max_mem_alloc_bytes = d.global_mem_bytes / 2;
      }
      if (d.max_work_group_size == 0)
        d.max_work_group_size = 64;

      d.vendor = detail::classify_vendor(d.vendor_id, d.vendor_name, d.platform);
      d.subgroup_width = detail::infer_subgroup_width(d.vendor, d.name, d.device_type);
      detail::classify_fp64(d);
      out.push_back(std::move(d));
    }
  }
  return out;
}

// Pick the strongest GPU supporting `prec` (or an explicit device index when >= 0).
// Returns -1 when no suitable GPU is available.
inline int pick_best_gpu(const std::vector<DeviceInfo>& devices, int preferred_index = -1,
                         Precision prec = Precision::Float64) {
  if (preferred_index >= 0) {
    const auto index = static_cast<std::size_t>(preferred_index);
    if (index < devices.size() && devices[index].is_gpu() && devices[index].supports(prec)) {
      return preferred_index;
    }
    return -1;
  }
  int best = -1;
  double best_score = -1.0;
  for (int i = 0; i < static_cast<int>(devices.size()); ++i) {
    const DeviceInfo& d = devices[i];
    if (!d.is_gpu() || !d.supports(prec))
      continue;
    const double vram_gb = static_cast<double>(d.global_mem_bytes) / (1024.0 * 1024.0 * 1024.0);
    double score = 0.0;
    if (prec == Precision::Float32) {
      score = d.est_gflops(Precision::Float32) + vram_gb;
    } else {
      const double tier_bonus = (d.fp64_tier == Fp64Tier::Datacenter) ? 10.0 : 1.0;
      score = d.est_fp64_gflops * tier_bonus + vram_gb;
    }
    if (score > best_score) {
      best_score = score;
      best = i;
    }
  }
  return best;
}

namespace detail {

struct DeviceRegistry {
  std::mutex mu;
  bool initialized = false;
  std::vector<DeviceInfo> raw;
  std::unordered_map<std::string, std::string> blocked;

  const std::vector<DeviceInfo>& raw_devices_locked() {
    if (!initialized) {
      raw = list_devices();
      initialized = true;
    }
    return raw;
  }

  std::vector<DeviceInfo> snapshot(std::vector<DeviceInfo>* original = nullptr) {
    std::lock_guard<std::mutex> lock(mu);
    std::vector<DeviceInfo> out = raw_devices_locked();
    if (original != nullptr) {
      *original = out;
    }
    for (auto& d : out) {
      const auto it = blocked.find(d.fingerprint());
      if (it != blocked.end()) {
        d.available = false;
        d.unavailable_reason = it->second;
        d.fp32_unavailable_reason = it->second;
      }
    }
    return out;
  }

  void mark_blocked(const std::string& fingerprint, const std::string& reason) {
    std::lock_guard<std::mutex> lock(mu);
    blocked[fingerprint] = reason.empty() ? "driver safety probe failed" : reason;
  }

  void clear_blocked() {
    std::lock_guard<std::mutex> lock(mu);
    blocked.clear();
  }
};

inline DeviceRegistry& device_registry() {
  static DeviceRegistry reg;
  return reg;
}

}  // namespace detail

// Cached OpenCL device list reflecting any globally blocked drivers.
inline std::vector<DeviceInfo> available_devices() {
  return detail::device_registry().snapshot();
}

}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_DEVICE_H
