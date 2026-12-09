// Shared device selection, CPU fallback, and calibration.

#ifndef SMKOV_GPU_DETAIL_RUNNER_SOLVE_H
#define SMKOV_GPU_DETAIL_RUNNER_SOLVE_H

#include <algorithm>
#include <utility>

#include <smkov/gpu/runner_execute.h>

namespace smkov {
namespace gpu {
namespace detail {

template <class RunCpu>
inline SolveReport run_on_cpu(SolveReport report, int threads, RunCpu&& run_cpu) {
  report.executed_mode = LaunchMode::Cpu;
  report.precision = Precision::Float64;
  report.device_name = "CPU (" + std::to_string(threads) + " threads)";
  report.total_ms = run_cpu(threads);
  return report;
}

inline void report_unavailable_device(SolveReport& report, const SolveOptions& opt,
                                      const std::string& reason) {
  if (opt.preference != DevicePreference::Gpu) {
    return;
  }
  if (!opt.allow_cpu_fallback) {
    smkov::fail("GPU execution unavailable: %s", reason.c_str());
  }
  report.fell_back_to_cpu = true;
  report.fallback_reason = reason;
}

inline const char* simulated_execution_error(const SolveOptions& opt) {
  switch (opt.sim_failure) {
    case SimulatedFailure::BuildError:
      return "OpenCL driver compiler error (simulated build failure)";
    case SimulatedFailure::Oom:
      return "clCreateBuffer failed: CL_MEM_OBJECT_ALLOCATION_FAILURE (simulated OOM)";
    case SimulatedFailure::LostDevice:
      return "clFinish failed: CL_DEVICE_NOT_AVAILABLE (simulated lost device)";
    case SimulatedFailure::ExecutionError:
      return "simulated GPU execution failure";
    case SimulatedFailure::NoFp64:
    case SimulatedFailure::None:
      return opt.simulate_gpu_failure ? "simulated GPU execution failure" : nullptr;
  }
  return nullptr;
}

}  // namespace detail

inline const DeviceInfo* Runner::selected_device(const SolveOptions& opt) const {
  if (opt.simulate_unavailable || opt.sim_failure == SimulatedFailure::NoFp64) {
    return nullptr;
  }
  const int index = pick_best_gpu(devices_, opt.device_index, opt.precision);
  return index < 0 ? nullptr : &devices_[static_cast<std::size_t>(index)];
}

inline std::string Runner::unavailable_reason(const SolveOptions& opt) const {
  if (opt.sim_failure == SimulatedFailure::NoFp64) {
    return "GPU does not support IEEE-754 float64 (simulated no_fp64)";
  }
  if (opt.device_index >= 0 && !opt.simulate_unavailable) {
    return "OpenCL device index " + std::to_string(opt.device_index) +
           " must identify an available GPU supporting the requested precision";
  }
  const auto gpu = std::find_if(devices_.begin(), devices_.end(),
                                [](const DeviceInfo& device) { return device.is_gpu(); });
  const bool needs_fp64 = (opt.precision != Precision::Float32);
  if (gpu != devices_.end()) {
    const auto& reason = needs_fp64 ? gpu->unavailable_reason : gpu->fp32_unavailable_reason;
    if (!reason.empty()) {
      return reason;
    }
  }
  return needs_fp64 ? "no IEEE-754 float64 GPU available" : "no OpenCL GPU available";
}

inline ExecutionPlan Runner::plan(const smkov::Solver& s, const SolveOptions& opt) const {
  const DeviceInfo* device = selected_device(opt);
  ExecutionPlan plan = choose_plan(probe_host(opt.cpu_threads), device, inspect_workload(s),
                                   opt.preference, opt.force_1d, opt.force_2d, opt.max_chunk_B,
                                   &global_plan_cache(), opt.precision, opt.force_cohort);
  if (device == nullptr && opt.preference != DevicePreference::Cpu) {
    plan.reason = "cpu: " + unavailable_reason(opt);
  }
  return plan;
}

inline SolveReport Runner::solve(smkov::Solver& s, const SolveOptions& opt) {
  const auto start = std::chrono::steady_clock::now();
  SolveOptions bounded = opt;
  bounded.cpu_threads = probe_host(opt.cpu_threads).cpu_threads;
  return solve(s, bounded, [&](int threads) {
    smkov::solve_whole(s, threads, nullptr, [] {});
    return detail::elapsed_ms(start);
  });
}

template <class RunCpu>
SolveReport Runner::solve(smkov::Solver& s, const SolveOptions& opt, RunCpu&& run_cpu) {
  return solve(s, opt, std::forward<RunCpu>(run_cpu), [] {});
}

template <class RunCpu, class Interrupt>
SolveReport Runner::solve(smkov::Solver& s, const SolveOptions& opt, RunCpu&& run_cpu,
                          Interrupt&& interrupt) {
  const auto start = std::chrono::steady_clock::now();
  const HostInfo host = probe_host(opt.cpu_threads);
  const int threads = opt.cpu_threads > 0 ? opt.cpu_threads : host.cpu_threads;
  SolveReport report;
  const DeviceInfo* device = selected_device(opt);
  if (device == nullptr && opt.preference != DevicePreference::Cpu) {
    const std::string reason = unavailable_reason(opt);
    report.plan_reason = "cpu: " + reason;
    detail::report_unavailable_device(report, opt, reason);
    return detail::run_on_cpu(std::move(report), threads, run_cpu);
  }

  detail::KernelFactorData tables;
  const IrRegistry* functions = opt.functions != nullptr ? opt.functions : &global_ir_registry();
  const WorkloadShape shape = detail::inspect_workload(s, functions, tables);
  const ExecutionPlan plan =
      choose_plan(host, device, shape, opt.preference, opt.force_1d, opt.force_2d, opt.max_chunk_B,
                  &global_plan_cache(), opt.precision, opt.force_cohort);
  report.precision = plan.precision;
  report.plan_reason = plan.reason;
  const auto calibration_key = [&] {
    return PlanCache::make_key(device->fingerprint(), shape.structure_hash, shape.B, shape.N,
                               shape.Kr, plan.precision, host.cpu_threads);
  };
  if (plan.mode == LaunchMode::Cpu) {
    detail::report_unavailable_device(report, opt, plan.reason);
    report = detail::run_on_cpu(std::move(report), threads, run_cpu);
    if (opt.record_calibration && device != nullptr && shape.gpu_eligible) {
      global_plan_cache().record_cpu(calibration_key(),
                                     PlanCache::normalize_ms(report.total_ms, shape.B, shape.N));
    }
    return report;
  }

  std::string error;
  bool executed = false;
  if (const char* simulated = detail::simulated_execution_error(opt)) {
    error = simulated;
  } else {
    try {
      std::function<void()> interrupt_fn = interrupt;
      executed = execute_on_gpu(s, *device, plan, tables, report, error, interrupt_fn);
    } catch (const smkov::error& failure) {
      error = failure.what();
    } catch (const std::bad_alloc&) {
      error = "host memory allocation failed during GPU staging";
    }
  }
  if (executed) {
    report.total_ms = detail::elapsed_ms(start);
    if (opt.record_calibration) {
      const double warm_ms = report.h2d_ms + report.kernel_ms + report.d2h_ms;
      const double measured = warm_ms > 0.0 ? warm_ms : report.total_ms;
      global_plan_cache().record_gpu(calibration_key(), report.executed_mode,
                                     PlanCache::normalize_ms(measured, shape.B, shape.N));
    }
    return report;
  }

  if (!opt.allow_cpu_fallback) {
    smkov::fail("GPU execution failed on '%s': %s", device->name.c_str(), error.c_str());
  }
  // The driver may have written only part of the caller's buffers.
  detail::reset_solver_outputs(s);
  report.fell_back_to_cpu = true;
  report.fallback_reason = std::move(error);
  return detail::run_on_cpu(std::move(report), threads, run_cpu);
}

// Process-wide GPU runner instance shared by language bindings.
inline Runner& global_runner() {
  static Runner instance;
  return instance;
}

namespace detail {

// O(1) scan checking whether any transition, payment, or weight expression uses
// a non-table factor (e.g. compiled IR, neural net, or XGBoost forest).
inline bool has_non_table_expression(const smkov::Solver& s) noexcept {
  for (const auto& x : s.exits) {
    if (!smkov::detail::is_table_expression(x.grid) || !smkov::detail::is_table_expression(x.point))
      return true;
  }
  for (const auto& tk : s.tasks) {
    if (!smkov::detail::is_table_expression(tk.grid) ||
        !smkov::detail::is_table_expression(tk.point) ||
        !smkov::detail::is_table_expression(tk.inflow) ||
        !smkov::detail::is_table_expression(tk.chain) ||
        !smkov::detail::is_table_expression(tk.value)) {
      return true;
    }
  }
  for (const auto& at : s.atts) {
    if (!smkov::detail::is_table_expression(at.weight))
      return true;
  }
  for (const auto& vw : s.views) {
    if (!smkov::detail::is_table_expression(vw.w_mid) ||
        !smkov::detail::is_table_expression(vw.w_left)) {
      return true;
    }
  }
  return false;
}

}  // namespace detail

// Small pure-table solves finish faster on CPU than OpenCL inspection takes.
// Models with IR/MLP/XGBoost expressions bypass this gate so Kr = 1 Markov
// models with expensive rates still reach the hardware-adaptive planner.
constexpr double kMinTableCellsForGpu = 2e6;

// Execute a whole-horizon solve via CPU or OpenCL GPU according to `opt`.
// When `opt.preference == DevicePreference::Cpu` or a tiny table-only Auto
// solve falls below `kMinTableCellsForGpu`, runs directly on CPU without
// touching `global_runner()` or initializing the OpenCL driver.
template <class RunCpu, class Interrupt>
inline SolveReport execute_whole(smkov::Solver& s, const SolveOptions& opt, RunCpu&& run_cpu,
                                 Interrupt&& interrupt) {
  if (opt.preference == DevicePreference::Cpu) {
    SolveReport report;
    report.plan_reason = "cpu: requested or diagnostic counters active";
    const int budget = opt.cpu_threads > 0 ? opt.cpu_threads : smkov::openmp_threads();
    return detail::run_on_cpu(std::move(report), budget, std::forward<RunCpu>(run_cpu));
  }
  if (opt.preference == DevicePreference::Auto && s.whole) {
    const double cells =
        static_cast<double>(s.B) * static_cast<double>(s.N) * static_cast<double>(s.Kr);
    if (cells < kMinTableCellsForGpu && !detail::has_non_table_expression(s)) {
      SolveReport report;
      report.plan_reason = "cpu: small solve";
      const int budget = opt.cpu_threads > 0 ? opt.cpu_threads : smkov::openmp_threads();
      return detail::run_on_cpu(std::move(report), budget, std::forward<RunCpu>(run_cpu));
    }
  }
  return global_runner().solve(s, opt, std::forward<RunCpu>(run_cpu),
                               std::forward<Interrupt>(interrupt));
}

}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_DETAIL_RUNNER_SOLVE_H
