// Optional OpenCL 1.2+ FP64 GPU backend for smkov::glm.
//
// Public facade over gpu/detail/glm_opencl_source.h (OpenCL C kernels) and
// gpu/detail/glm_opencl_runner.h (device cache, chunked packing, IRLS loop).
// Zero build-time GPU SDK required; falls back transparently to CPU when no
// FP64 GPU is available or on any OpenCL runtime/driver failure.

#ifndef SMKOV_GPU_GLM_OPENCL_H
#define SMKOV_GPU_GLM_OPENCL_H

#include <cstddef>
#include <string>

#include "detail/glm_opencl_runner.h"

namespace smkov {
namespace gpu {

enum class GlmDeviceMode : int { kAuto = 0, kCpu = 1, kGpu = 2 };

struct GlmGpuOptions {
  GlmDeviceMode mode = GlmDeviceMode::kAuto;
  int device_index = -1;  // -1 = strongest FP64 GPU
  bool allow_cpu_fallback = true;
  std::string binary_cache_dir;  // empty uses shared_binary_cache_dir()
};

struct GlmGpuReport {
  bool used_gpu = false;
  bool fell_back_to_cpu = false;
  std::string device_name = "CPU";
  std::string reason;
  int chunks = 1;
};

// Hardware-adaptive GLM fit: runs on OpenCL FP64 GPU when requested or chosen by
// auto crossover, with transparent CPU fallback (or error when fallback disabled).
inline glm::FitResult fit_glm_device(const glm::DesignMatrix& dm, const double* y,
                                     const double* prior_weights, const double* offset,
                                     const glm::FamilySpec& spec, const glm::FitOptions& opt,
                                     const GlmGpuOptions& gpu_opt, GlmGpuReport* report = nullptr) {
  GlmGpuReport rep;
  if (gpu_opt.mode == GlmDeviceMode::kCpu) {
    rep.reason = "cpu requested";
    if (report)
      *report = rep;
    return glm::fit_glm(dm, y, prior_weights, offset, spec, opt);
  }

  DeviceInfo dev;
  std::string why;
  const bool have_gpu = detail::pick_glm_gpu_device(gpu_opt.device_index, dev, why);
  if (!have_gpu) {
    if (gpu_opt.mode == GlmDeviceMode::kGpu && !gpu_opt.allow_cpu_fallback) {
      smkov::fail("The GPU cannot fit this GLM: %s.", why.c_str());
    }
    rep.fell_back_to_cpu = (gpu_opt.mode == GlmDeviceMode::kGpu);
    rep.reason = why;
    if (report)
      *report = rep;
    return glm::fit_glm(dm, y, prior_weights, offset, spec, opt);
  }

  if (gpu_opt.mode == GlmDeviceMode::kAuto && !detail::should_use_gpu_auto(dev, dm)) {
    rep.reason = "CPU faster than GPU for this problem size/structure";
    if (report)
      *report = rep;
    return glm::fit_glm(dm, y, prior_weights, offset, spec, opt);
  }

  // NegBin with estimated theta alternates IRLS + theta MLE; use CPU for outer theta loop
  // when small or dispatch fixed-theta fits cleanly.
  if (spec.family == glm::FamilyKind::kNegBinomial && spec.estimate_theta) {
    rep.fell_back_to_cpu = (gpu_opt.mode == GlmDeviceMode::kGpu);
    rep.reason = "NegBin profile-MLE theta loop runs on CPU";
    if (report)
      *report = rep;
    return glm::fit_glm(dm, y, prior_weights, offset, spec, opt);
  }

  glm::detail::OwnedDesignData comp_data;
  const auto rows =
      glm::detail::prepare_fit_rows({dm, y, prior_weights, offset}, spec, opt, comp_data);

  detail::GlmClState* st = detail::glm_cl_cache().get_or_init(dev, gpu_opt.binary_cache_dir);
  if (!st || !st->ok) {
    const std::string err_msg = st ? st->err : "OpenCL init failed";
    if (gpu_opt.mode == GlmDeviceMode::kGpu && !gpu_opt.allow_cpu_fallback) {
      smkov::fail("The GPU cannot fit this GLM: %s.", err_msg.c_str());
    }
    rep.fell_back_to_cpu = true;
    rep.reason = err_msg;
    if (report)
      *report = rep;
    return glm::fit_glm(dm, y, prior_weights, offset, spec, opt);
  }

  glm::FitResult gpu_res;
  int chunks = 1;
  std::string fail_msg;
  if (detail::run_glm_opencl(st, rows, spec, opt, gpu_res, chunks, fail_msg)) {
    rep.used_gpu = true;
    rep.device_name = dev.name;
    rep.chunks = chunks;
    rep.reason = "OpenCL FP64 GPU";
    if (report)
      *report = rep;
    return gpu_res;
  }

  if (gpu_opt.mode == GlmDeviceMode::kGpu && !gpu_opt.allow_cpu_fallback) {
    smkov::fail("The GPU cannot fit this GLM: %s.", fail_msg.c_str());
  }
  rep.fell_back_to_cpu = true;
  rep.reason = fail_msg;
  if (report)
    *report = rep;
  return glm::fit_glm(dm, y, prior_weights, offset, spec, opt);
}

}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_GLM_OPENCL_H
