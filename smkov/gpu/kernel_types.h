// Packed model and generated OpenCL kernel types.

#ifndef SMKOV_GPU_DETAIL_KERNEL_TYPES_H
#define SMKOV_GPU_DETAIL_KERNEL_TYPES_H

#include <smkov/cpu/solver.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <smkov/ir/emit_opencl.h>
#include <smkov/gpu/kernel_contract.h>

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
  std::vector<double> tables;       // packed read-only factor/coord/covariate/param tables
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
  PackedModelData packed;
};

}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_DETAIL_KERNEL_TYPES_H
