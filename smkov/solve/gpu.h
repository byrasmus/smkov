// Solves of smkov/solve.h on an OpenCL GPU.

#ifndef SMKOV_GPU_MODEL_H
#define SMKOV_GPU_MODEL_H

#include <smkov/gpu/gpu.h>
#include <smkov/solve/solve.h>

#include <map>
#include <string>
#include <utility>
#include <vector>

namespace smkov {
namespace gpu {

inline const char* launch_mode_name(LaunchMode mode) {
  switch (mode) {
    case LaunchMode::Gpu1D:
      return "gpu-1d";
    case LaunchMode::Gpu2DCoop:
      return "gpu-2d-coop";
    case LaunchMode::GpuCohort:
      return "gpu-cohort";
    case LaunchMode::Cpu:
    default:
      return "cpu";
  }
}

// Lets model::solve() choose between the CPU and a GPU, as `options` say. `report` is set by
// each solve and must outlive `execution`. Compiled programs are kept in `program_directory`.
inline void use_device(model::Execution& execution, SolveOptions options, SolveReport& report,
                       std::string program_directory = {}) {
  options.cpu_threads = execution.threads;
  const auto interrupt = execution.interrupt;
  execution.device = [options, interrupt, program_directory, &report](
                         Solver& solver, const std::vector<model::RowFunction>& rows,
                         const model::RunOnCpu& run_cpu) {
    // Addresses are used again by later solves, so each solve has its own registry.
    IrRegistry functions;
    model::detail::register_rows(rows, functions);
    if (!program_directory.empty()) {
      global_runner().set_binary_cache_dir(program_directory);
    }
    SolveOptions local = options;
    local.functions = &functions;
    report = execute_whole(solver, local, run_cpu, [&interrupt] {
      if (interrupt)
        interrupt();
    });
  };
  execution.sync_report = [&report](model::ExecutionReport& out) {
    out.device = launch_mode_name(report.executed_mode);
    out.device_name = report.device_name;
    out.precision = precision_label(report.precision);
    out.fallback_reason = report.fallback_reason;
    out.chunks = report.chunks;
    out.row_groups = report.row_groups;
    if (report.executed_mode != LaunchMode::Cpu) {
      out.kernel = "gpu";
    }
  };
}

}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_MODEL_H
