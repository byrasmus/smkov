// Layout contract between the OpenCL emitter and the runtime planner.

#ifndef SMKOV_GPU_DETAIL_KERNEL_CONTRACT_H
#define SMKOV_GPU_DETAIL_KERNEL_CONTRACT_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace smkov {
namespace gpu {

enum class Precision {
  Float64,  // strict IEEE-754 double precision (default)
  Mixed,    // opt-in FP32 hazard/IR evaluation + strict FP64 state/PV accumulation
  Float32   // opt-in single precision (unlocks full-rate consumer & Apple Silicon GPUs)
};

inline const char* precision_label(Precision p) {
  if (p == Precision::Float32)
    return "float32";
  if (p == Precision::Mixed)
    return "mixed";
  return "float64";
}

inline bool parse_precision(std::string_view text, Precision& out) {
  if (text == "float64") {
    out = Precision::Float64;
    return true;
  }
  if (text == "mixed") {
    out = Precision::Mixed;
    return true;
  }
  if (text == "float32") {
    out = Precision::Float32;
    return true;
  }
  return false;
}

enum class LaunchMode {
  Cpu,
  Gpu1D,      // 1 work-item per individual, coalesced SoA density buffer
  Gpu2DCoop,  // 1 work-group per individual, lanes parallel over duration cells
  GpuCohort   // 1 work-item per (individual, entry cohort) for acyclic duration states
};

struct WorkloadShape {
  int B = 0;
  int S = 0;
  int n_dens_states = 0;  // non-empty, non-scalar duration states
  int n_cohort_states = 0;
  int n_down_states = 0;
  int Kr = 1;
  int Wt = 1;
  int N = 1;
  int rec_every = 1;
  int rec_mask = 0;
  int n_exits = 0;
  int n_tasks = 0;
  int max_red_channels_2d = 1;
  int n_stream = 0;
  int n_terminal = 0;
  int ir_ops = 0;
  bool has_tail = false;
  bool has_dur_tasks = false;
  bool shared_states = false;     // CPU solves the state PDE once for all B individuals
  bool cpu_fft_volterra = false;  // CPU uses O(N log^2 N) FFT Volterra solver
  bool cohort_eligible = false;
  bool gpu_eligible = true;
  std::string ineligible_reason;
  std::uint64_t structure_hash = 0;

  std::size_t table_bytes = 0;
  std::size_t per_ind_output_bytes = 0;
};

// Exact static __local byte footprint of smkov_solve_2d (excluding s_dens and dynamic s_red).
inline std::size_t static_local_mem_2d_bytes(int S, int n_tasks, bool has_dur_tasks,
                                             std::size_t elem_sz) {
  const std::size_t s_cnt = static_cast<std::size_t>(std::max(0, S));
  const std::size_t nt_cnt = has_dur_tasks ? static_cast<std::size_t>(std::max(0, n_tasks)) : 0u;
  return elem_sz + 8u * s_cnt + nt_cnt * (elem_sz + 4u);
}

// Maximum __local bytes available for s_dens in smkov_solve_2d after static __local arrays
// and minimum reduction scratch, capped at 20 KiB to preserve occupancy (>= 2 WG/SM).
inline std::size_t local_dens_budget_2d_bytes(std::size_t local_mem_bytes,
                                              std::size_t static_lmem,
                                              std::size_t min_red_bytes) {
  constexpr std::size_t kMaxLocalDensBytes = 20480u;
  if (local_mem_bytes <= static_lmem + min_red_bytes)
    return 0u;
  return std::min(kMaxLocalDensBytes, local_mem_bytes - static_lmem - min_red_bytes);
}

}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_DETAIL_KERNEL_CONTRACT_H
