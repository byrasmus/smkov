// Verify an OpenCL device by compiling and running a probe.

#ifndef SMKOV_GPU_DETAIL_RUNNER_PROBE_DEVICE_H
#define SMKOV_GPU_DETAIL_RUNNER_PROBE_DEVICE_H

#include <smkov/gpu/runner_state.h>

namespace smkov {
namespace gpu {

inline bool Runner::probe_device(int device_index, std::string& reason, Precision prec) {
  if (device_index < 0 || static_cast<std::size_t>(device_index) >= raw_devices_.size()) {
    reason = "invalid GPU device index";
    return false;
  }
  const DeviceInfo& dev = raw_devices_[static_cast<std::size_t>(device_index)];
  if (!dev.supports(prec)) {
    const std::string& why =
        (prec == Precision::Float32) ? dev.fp32_unavailable_reason : dev.unavailable_reason;
    reason = why.empty() ? "device lacks required floating-point support" : why;
    return false;
  }
  cl::ScopedContext ctx;
  cl::ScopedQueue q;
  if (!cl::create_context_and_queue(dev.device_id, ctx, q, reason)) {
    return false;
  }
  const cl::Api& a = cl::api();
  cl::cl_int st = cl::kSuccess;
  const char* probe_src = (prec == Precision::Float32)
                              ? "__kernel void smkov_probe(__global float* out) {\n"
                                "  if (get_global_id(0) == 0) out[0] = 1.5f + 2.5f;\n"
                                "}\n"
                              : "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
                                "__kernel void smkov_probe(__global double* out) {\n"
                                "  if (get_global_id(0) == 0) out[0] = 1.5 + 2.5;\n"
                                "}\n";
  const auto prog = cl::build_program_from_source(ctx.get(), dev.device_id, probe_src, reason,
                                                  "OpenCL probe", 300);
  if (!prog) {
    return false;
  }
  cl::ScopedKernel kern(a.CreateKernel(prog.get(), "smkov_probe", &st));
  if (!kern || st != cl::kSuccess) {
    reason = "clCreateKernel(smkov_probe) failed (" + std::to_string(st) + ")";
    return false;
  }
  const std::size_t elem_sz = (prec == Precision::Float32) ? sizeof(float) : sizeof(double);
  cl::ScopedBuffer buf(a.CreateBuffer(ctx.get(), cl::kMemWriteOnly, elem_sz, nullptr, &st));
  if (!buf || st != cl::kSuccess) {
    reason = "clCreateBuffer(probe) failed (" + std::to_string(st) + ")";
    return false;
  }
  cl::cl_handle bh = buf.get();
  st = a.SetKernelArg(kern.get(), 0, sizeof(cl::cl_handle), &bh);
  if (st != cl::kSuccess) {
    reason = "clSetKernelArg(probe) failed (" + std::to_string(st) + ")";
    return false;
  }
  const std::size_t gsz = 1;
  const std::size_t lsz = 1;
  st = a.EnqueueNDRangeKernel(q.get(), kern.get(), 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
  if (st != cl::kSuccess) {
    reason = "clEnqueueNDRangeKernel(probe) failed (" + std::to_string(st) + ")";
    return false;
  }
  st = a.Finish(q.get());
  if (st != cl::kSuccess) {
    reason = "clFinish(probe) failed (" + std::to_string(st) + ")";
    return false;
  }
  double val = 0.0;
  if (prec == Precision::Float32) {
    float fval = 0.0f;
    st = a.EnqueueReadBuffer(q.get(), buf.get(), 1, 0, sizeof(float), &fval, 0, nullptr, nullptr);
    val = static_cast<double>(fval);
  } else {
    st = a.EnqueueReadBuffer(q.get(), buf.get(), 1, 0, sizeof(double), &val, 0, nullptr, nullptr);
  }
  if (st != cl::kSuccess) {
    reason = "clEnqueueReadBuffer(probe) failed (" + std::to_string(st) + ")";
    return false;
  }
  if (val != 4.0) {
    reason = "OpenCL probe returned wrong value";
    return false;
  }
  reason.clear();
  return true;
}

}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_DETAIL_RUNNER_PROBE_DEVICE_H
