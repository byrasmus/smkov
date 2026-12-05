// Solves of smkov/solve.h on an OpenCL GPU.

#ifndef SMKOV_GPU_MODEL_H
#define SMKOV_GPU_MODEL_H

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "../gpu.h"
#include "../solve.h"

namespace smkov {
namespace gpu {

// The CPU solves this many cells in the time that a GPU needs to start. Smaller solves are not
// inspected for the automatic choice.
constexpr double kMinCellsForGpu = 2e6;

// Lets model::solve() choose between the CPU and a GPU, as `options` say. `report` is set by
// each solve and must outlive `execution`. Compiled programs are kept in `program_directory`.
inline void use_device(model::Execution& execution, SolveOptions options, SolveReport& report,
                       std::string program_directory = {}) {
  options.cpu_threads = execution.threads;
  const auto interrupt = execution.interrupt;
  execution.device = [options, interrupt, program_directory, &report](
                         Solver& solver, const std::vector<model::RowFunction>& rows,
                         const model::RunOnCpu& run_cpu) {
    const double cells = static_cast<double>(solver.B) * solver.N * solver.Kr;
    if (options.preference == DevicePreference::Auto && cells < kMinCellsForGpu) {
      report = SolveReport();
      report.plan_reason = "cpu: small solve";
      run_cpu(options.cpu_threads);
      return;
    }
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
}

}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_MODEL_H
