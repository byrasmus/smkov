// Packed model and generated OpenCL kernel types.

#ifndef SMKOV_GPU_KERNEL_TYPES_H
#define SMKOV_GPU_KERNEL_TYPES_H

#include <smkov/cpu/solver.h>
#include <smkov/ir/emit_opencl.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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
inline std::size_t local_dens_budget_2d_bytes(std::size_t local_mem_bytes, std::size_t static_lmem,
                                              std::size_t min_red_bytes) {
  constexpr std::size_t kMaxLocalDensBytes = 20480u;
  if (local_mem_bytes <= static_lmem + min_red_bytes)
    return 0u;
  return std::min(kMaxLocalDensBytes, local_mem_bytes - static_lmem - min_red_bytes);
}

}  // namespace gpu
}  // namespace smkov

namespace smkov {
namespace gpu {

struct SoaTableKey {
  const double* ptr = nullptr;
  long sb = 0;
  long sn = 0;
  long sk = 0;
  bool operator<(const SoaTableKey& o) const {
    if (ptr != o.ptr)
      return ptr < o.ptr;
    if (sb != o.sb)
      return sb < o.sb;
    if (sn != o.sn)
      return sn < o.sn;
    return sk < o.sk;
  }
};

struct SoaTableEntry {
  std::size_t off = 0;
  std::size_t sn = 0;
  std::size_t sk = 0;
};

struct PackedModelData {
  std::vector<double> tables;       // packed read-only factor/coord/covariate/param tables (FP64/Mixed)
  std::vector<float> tables_f32;    // direct FP32 packed tables (avoids double alloc + downcast)
  std::vector<int> ints;            // packed per-individual event indices (at least 1 int)
  std::vector<std::uint64_t> meta;  // runtime offsets and strides indexed via meta[IDX]
  std::map<const double*, std::size_t> table_offset;
  std::map<SoaTableKey, SoaTableEntry> soa_tables;
  std::map<std::pair<const double*, int>, std::size_t> soa_ir_x;
  int soa_B = 0;
  std::map<const double*, std::size_t> xgb_par_int_offset;
  std::map<const double*, std::size_t> xgb_x_int_offset;
  std::map<IrKey, int> fn_id;
  std::vector<std::size_t> ev_offset;
  std::vector<std::size_t> dur_cell_offset;
  std::vector<std::size_t> dur_trig_offset;
  std::size_t view_coeffs_offset = 0;
  std::size_t stop_step_offset = 0;
  bool has_stop_step = false;
  // Deterministic meta[] slot indices so OpenCL source stays invariant across B, N, Wt, Kr.
  std::map<const double*, std::size_t> table_meta_id;
  std::map<SoaTableKey, std::size_t> factor_meta_id;
  std::map<std::pair<const double*, int>, std::size_t> ir_x_meta_id;
  std::map<const double*, std::size_t> xgb_par_meta_id;
  std::map<const double*, std::size_t> xgb_x_meta_id;
  std::vector<std::size_t> ev_meta_id;
  std::vector<std::size_t> dur_cell_meta_id;
  std::vector<std::size_t> dur_trig_meta_id;
  std::size_t stop_step_meta_id = 0;
};

struct CohortTopology {
  bool eligible = false;
  std::vector<bool> is_cohort;
  std::vector<bool> is_downstream;
  std::vector<bool> is_upstream;
  std::vector<int> cohort_slot;
  std::vector<int> down_slot;
  int n_cohort = 0;
  int n_down = 0;
};

struct GeneratedKernel {
  std::string source;
  std::uint64_t source_hash = 0;
  LaunchMode mode = LaunchMode::Gpu1D;
  Precision precision = Precision::Float64;
  int n_dens_states = 0;
  std::size_t local_dens_bytes = 0;
  std::size_t static_local_bytes = 0;
  int max_red_channels = 1;
  int n_cohort_states = 0;
  int n_down_states = 0;
  int n_cohort_stream_slots = 0;
  int n_cohort_term_slots = 0;
  bool supports_2d = false;
  bool supports_cohort = false;
  int row_groups = 0;
  PackedModelData packed;
};

}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_KERNEL_TYPES_H
