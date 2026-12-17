// Language-independent covariate packing, binary parameter-block ABI assembly,
// and pre-solve safety probing for compiled/JIT row functions (`sm_row_fn`).

#ifndef SMKOV_RUNTIME_NATIVE_BLOCK_H
#define SMKOV_RUNTIME_NATIVE_BLOCK_H

#include <smkov/base/error.h>
#include <smkov/base/parallel.h>
#include <smkov/cpu/plugin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <vector>

namespace smkov {
namespace runtime {

// Number of trailing NaN guard doubles placed after every parameter block so
// out-of-bounds vector parameter reads produce NaN (caught by the safety probe).
inline constexpr std::size_t kParGuardSize = 4096u;

// Exact float32 finite upper bound (2 - 2^-24) * 2^127 used by XGBoost inputs.
inline constexpr double kXgbFloatLimit = static_cast<double>(std::numeric_limits<float>::max());

// Staged-IR evaluation thresholds shared across bindings. A row must have
// kStagedMinCells duration cells to amortize packing its input tables. A
// single additional transcendental saves less than a heavy part, so the
// extended stage is reserved for grids of kStagedExtraMinPoints points.
inline constexpr int kStagedMinCells = 16;
inline constexpr double kStagedMaxTableValues = 8.0 * 1024.0 * 1024.0;
inline constexpr double kStagedExtraMinPoints = 2e6;
inline constexpr double kStagedParityRelTol = 1e-12;

enum class CovariateError { Ok = 0, Na = 1, NonFinite = 2, XgbRange = 3 };

// Transpose `nx` column vectors of length `individuals` into individual-major
// layout `out_x[b * nx + j] = cols[j][b]` while validating finiteness (or
// XGBoost single-precision range with NA allowed).
inline CovariateError pack_covariates(const double* const* cols, int nx, int individuals,
                                      bool xgboost_mode, double* out_x, int threads = 1) {
  if (nx < 0 || individuals < 0) {
    fail("internal: negative covariate packing dimensions");
  }
  if (nx == 0 || individuals == 0) {
    return CovariateError::Ok;
  }
  const std::size_t nx_u = static_cast<std::size_t>(nx);
  const std::size_t total = static_cast<std::size_t>(individuals) * nx_u;
  const int team = threading::memory_team(threads, total);
  if (xgboost_mode) {
    std::atomic<bool> bad_range{false};
    threading::for_static(team, individuals, [&](int, int b_beg, int b_end) {
      for (int b = b_beg; b < b_end; ++b) {
        double* row = out_x + static_cast<std::size_t>(b) * nx_u;
        for (int j = 0; j < nx; ++j) {
          const double v = cols[j][b];
          row[j] = v;
          if (!std::isnan(v) && (!std::isfinite(v) || std::fabs(v) >= kXgbFloatLimit)) {
            bad_range.store(true, std::memory_order_relaxed);
          }
        }
      }
    });
    return bad_range.load(std::memory_order_relaxed) ? CovariateError::XgbRange
                                                     : CovariateError::Ok;
  }
  std::atomic<bool> saw_na{false};
  std::atomic<bool> saw_inf{false};
  threading::for_static(team, individuals, [&](int, int b_beg, int b_end) {
    for (int b = b_beg; b < b_end; ++b) {
      double* row = out_x + static_cast<std::size_t>(b) * nx_u;
      for (int j = 0; j < nx; ++j) {
        const double v = cols[j][b];
        row[j] = v;
        if (std::isnan(v)) {
          saw_na.store(true, std::memory_order_relaxed);
        } else if (!std::isfinite(v)) {
          saw_inf.store(true, std::memory_order_relaxed);
        }
      }
    }
  });
  if (saw_na.load(std::memory_order_relaxed)) {
    return CovariateError::Na;
  }
  return saw_inf.load(std::memory_order_relaxed) ? CovariateError::NonFinite : CovariateError::Ok;
}

// Binary parameter-block layouts read by smkov's native / JIT evaluators:
//   * Raw:      [values..., kParGuardSize * NaN]
//   * Module:   [off_0..off_{G-1}, off_G (when G>0), values..., kParGuardSize * NaN]
//   * IrInterp: [bc_off, off_0..off_{G-1}, off_G (when G>0), values..., bytecode..., kParGuardSize * NaN]
// The trailing end-offset `off_G` gives every parameter group `i` its exact
// runtime length `off_{i+1} - off_i` without compile-time table expansion.
enum class ParLayout { Raw = 0, Module = 1, IrInterp = 2 };

namespace detail {
inline std::size_t checked_par_size_add(std::size_t size, std::size_t additional) {
  if (additional > std::vector<double>().max_size() - size) {
    fail("Compiled function parameter block is too large. Reduce the number of parameter values.");
  }
  return size + additional;
}

inline std::size_t par_offset_slots(ParLayout layout, std::size_t n_groups) {
  if (layout == ParLayout::Raw || n_groups == 0u) {
    return 0u;
  }
  return n_groups + 1u;
}
}  // namespace detail

inline std::size_t par_block_size(ParLayout layout, std::size_t n_groups, std::size_t total_values,
                                  std::size_t bytecode_len) {
  const bool interpreted = layout == ParLayout::IrInterp;
  const std::size_t parts[] = {interpreted ? 1u : 0u, detail::par_offset_slots(layout, n_groups),
                               total_values, interpreted ? bytecode_len : 0u};
  std::size_t size = kParGuardSize;
  for (const std::size_t part : parts) {
    size = detail::checked_par_size_add(size, part);
  }
  return size;
}

inline void pack_par_block(ParLayout layout, const double* const* groups,
                           const std::size_t* group_lens, std::size_t n_groups,
                           const double* bytecode, std::size_t bytecode_len, double* out_par) {
  std::size_t total_values = 0;
  for (std::size_t g = 0; g < n_groups; ++g) {
    total_values += group_lens[g];
  }
  const std::size_t off_slots = detail::par_offset_slots(layout, n_groups);
  std::size_t pos = 0;
  if (layout == ParLayout::IrInterp) {
    out_par[pos++] = static_cast<double>(1u + off_slots + total_values);
    if (n_groups > 0u) {
      std::size_t acc = 1u + off_slots;
      for (std::size_t g = 0; g < n_groups; ++g) {
        out_par[pos++] = static_cast<double>(acc);
        acc += group_lens[g];
      }
      out_par[pos++] = static_cast<double>(acc);
    }
  } else if (layout == ParLayout::Module && n_groups > 0u) {
    std::size_t acc = off_slots;
    for (std::size_t g = 0; g < n_groups; ++g) {
      out_par[pos++] = static_cast<double>(acc);
      acc += group_lens[g];
    }
    out_par[pos++] = static_cast<double>(acc);
  }
  for (std::size_t g = 0; g < n_groups; ++g) {
    if (group_lens[g] > 0) {
      std::memcpy(out_par + pos, groups[g], group_lens[g] * sizeof(double));
      pos += group_lens[g];
    }
  }
  if (layout == ParLayout::IrInterp && bytecode_len > 0) {
    std::memcpy(out_par + pos, bytecode, bytecode_len * sizeof(double));
    pos += bytecode_len;
  }
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  for (std::size_t i = 0; i < kParGuardSize; ++i) {
    out_par[pos + i] = qnan;
  }
}

inline std::vector<double> pack_compiled_ir_params(bool is_jit, const double* const* groups,
                                                   const std::size_t* lengths, std::size_t count,
                                                   const std::vector<double>& bytecode) {
  if (count > 0 && (!groups || !lengths)) {
    fail("Parameter pointer and length arrays are required.");
  }
  const auto layout = is_jit ? ParLayout::Module : ParLayout::IrInterp;
  std::size_t size = par_block_size(layout, count, 0, bytecode.size());
  for (std::size_t i = 0; i < count; ++i) {
    if (lengths[i] > 0 && !groups[i]) {
      fail("Missing parameter vector at index %llu.", static_cast<unsigned long long>(i));
    }
    size = detail::checked_par_size_add(size, lengths[i]);
  }
  std::vector<double> result(size);
  pack_par_block(layout, groups, lengths, count, bytecode.data(), bytecode.size(), result.data());
  return result;
}

struct ProbeResult {
  bool ok = true;
  int row = 0;  // 0-based individual index
  double t = 0.0;
  double d = 0.0;
  double value = 0.0;
};

// Probe a compiled row function over all individuals at (t_first, d_first),
// the 4 (t, d) corners for individual 0, and optionally (t_min, d_min) and
// (t_max, d_max) for all individuals (e.g. tables with extrapolate = "error").
// Stops at the first non-finite value without heap allocation.
inline ProbeResult probe_native_schedule(sm_row_fn fn, int individuals, double t_first,
                                         double t_min, double t_max, double d_first, double d_min,
                                         double d_max, bool check_endpoints, const double* x,
                                         int nx, const double* par) {
  if (fn == nullptr) {
    fail("invalid function pointer");
  }
  const std::size_t nx_u = static_cast<std::size_t>(nx > 0 ? nx : 0);
  const auto check_one = [&](int b, double tv, double dv, ProbeResult& bad) -> bool {
    double out = std::numeric_limits<double>::quiet_NaN();
    fn(tv, &dv, 1, x + static_cast<std::size_t>(b) * nx_u, par, &out);
    if (!std::isfinite(out)) {
      bad.ok = false;
      bad.row = b;
      bad.t = tv;
      bad.d = dv;
      bad.value = out;
      return false;
    }
    return true;
  };

  ProbeResult res;
  for (int b = 0; b < individuals; ++b) {
    if (!check_one(b, t_first, d_first, res))
      return res;
  }
  if (individuals > 0) {
    if (!check_one(0, t_min, d_min, res))
      return res;
    if (!check_one(0, t_min, d_max, res))
      return res;
    if (!check_one(0, t_max, d_min, res))
      return res;
    if (!check_one(0, t_max, d_max, res))
      return res;
  }
  if (check_endpoints) {
    for (int b = 0; b < individuals; ++b) {
      if (!check_one(b, t_min, d_min, res))
        return res;
    }
    for (int b = 0; b < individuals; ++b) {
      if (!check_one(b, t_max, d_max, res))
        return res;
    }
  }
  return res;
}

// Evaluate a row function at `count` individual points (t[i], d[i]) for 0-based
// individual indices `rows[i]`.
inline void probe_native_points(sm_row_fn fn, const double* t, const double* d, const double* x,
                                int nx, const int* rows, std::size_t count, const double* par,
                                double* out) {
  if (fn == nullptr) {
    fail("invalid function pointer");
  }
  if (nx < 0) {
    fail("internal: negative covariate count");
  }
  const std::size_t nx_u = static_cast<std::size_t>(nx);
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  for (std::size_t i = 0; i < count; ++i) {
    double dv = d[i];
    double v = qnan;
    fn(t[i], &dv, 1, x + static_cast<std::size_t>(rows[i]) * nx_u, par, &v);
    out[i] = v;
  }
}

// Bitwise check whether all `individuals` rows of an individual-major
// covariate block `x` (width `nx`) are identical without allocating a copy.
inline bool covariates_all_identical(const double* x, int nx, int individuals) {
  if (individuals <= 1 || nx <= 0) {
    return true;
  }
  const std::size_t row_bytes = static_cast<std::size_t>(nx) * sizeof(double);
  for (int b = 1; b < individuals; ++b) {
    if (std::memcmp(x, x + static_cast<std::size_t>(b) * static_cast<std::size_t>(nx), row_bytes) !=
        0) {
      return false;
    }
  }
  return true;
}

// Copy an individual-major covariate block `x` (`individuals x nx`) into
// `out_x` (`individuals x (nx + 1)`), appending the 0-based individual index
// as the trailing column of each row (used by staged IR row evaluators).
inline void append_row_index_covariate(const double* x, int nx, int individuals, double* out_x) {
  if (nx < 0 || individuals < 0) {
    fail("internal: negative staged covariate dimensions");
  }
  const std::size_t nx_u = static_cast<std::size_t>(nx);
  const std::size_t dst_stride = nx_u + 1u;
  for (int b = 0; b < individuals; ++b) {
    double* dst = out_x + static_cast<std::size_t>(b) * dst_stride;
    if (nx_u > 0u) {
      std::memcpy(dst, x + static_cast<std::size_t>(b) * nx_u, nx_u * sizeof(double));
    }
    dst[nx_u] = static_cast<double>(b);
  }
}

// Number of leading header slots before parameter group offsets in `par`.
inline int par_header_base(ParLayout layout) {
  return layout == ParLayout::IrInterp ? 1 : 0;
}

// Payload length of a packed parameter block excluding its trailing NaN guard.
inline std::size_t par_payload_length(std::size_t par_len) {
  return par_len > kParGuardSize ? (par_len - kParGuardSize) : 1u;
}

// Extract the `n_params` group offsets encoded in a packed parameter block.
inline std::vector<int> extract_par_offsets(ParLayout layout, const double* par,
                                            std::size_t par_len, std::size_t n_params) {
  std::vector<int> out;
  if (n_params == 0u) {
    return out;
  }
  const std::size_t base = static_cast<std::size_t>(par_header_base(layout));
  if (par == nullptr || base + n_params > par_len) {
    fail("internal: parameter block too short for header offsets");
  }
  out.resize(n_params);
  for (std::size_t i = 0; i < n_params; ++i) {
    out[i] = static_cast<int>(par[base + i]);
  }
  return out;
}

// Extract the `n_params` runtime group lengths encoded via the trailing end-offset.
inline std::vector<int> extract_par_lengths(ParLayout layout, const double* par,
                                            std::size_t par_len, std::size_t n_params) {
  std::vector<int> out;
  if (n_params == 0u) {
    return out;
  }
  const std::size_t base = static_cast<std::size_t>(par_header_base(layout));
  if (par == nullptr || base + n_params + 1u > par_len) {
    fail("internal: parameter block too short for header lengths");
  }
  out.resize(n_params);
  for (std::size_t i = 0; i < n_params; ++i) {
    const int start = static_cast<int>(par[base + i]);
    const int stop = static_cast<int>(par[base + i + 1u]);
    out[i] = stop >= start ? (stop - start) : 0;
  }
  return out;
}

// Decide whether staged-IR subexpression tables fit within the working-set and
// prefix-work budget, and whether an optional extended stage should be used.
// Returns: 0 = reject staging, 1 = use base stage, 2 = use extended stage.
inline int decide_staged_budget(int individuals, int n_times, const double* duration_index,
                                int n_dur, bool has_duration_stage, const double* base_counts,
                                std::size_t n_base, bool allow_extended, const double* ext_counts,
                                std::size_t n_ext) {
  double base_sum = 0.0;
  for (std::size_t i = 0; i < n_base; ++i) {
    base_sum += base_counts[i];
  }
  if (base_sum > kStagedMaxTableValues) {
    return 0;
  }
  if (!has_duration_stage) {
    return 1;
  }
  if (n_times <= 0 || n_dur <= 0 || individuals <= 0) {
    return 0;
  }
  // Early time steps only visit a prefix of distinct duration cells.
  double active_sum = 0.0;
  double running_max = duration_index[0];
  for (int i = 0; i < n_times; ++i) {
    const int di = i < n_dur ? i : (n_dur - 1);
    if (duration_index[di] > running_max) {
      running_max = duration_index[di];
    }
    active_sum += running_max + 1.0;
  }
  const double points = static_cast<double>(individuals) * active_sum;
  for (std::size_t i = 0; i < n_base; ++i) {
    if (2.0 * base_counts[i] > points) {
      return 0;
    }
  }
  if (allow_extended && n_ext > 0u && points >= kStagedExtraMinPoints) {
    double ext_sum = 0.0;
    bool ext_ok = true;
    for (std::size_t i = 0; i < n_ext; ++i) {
      ext_sum += ext_counts[i];
      if (2.0 * ext_counts[i] > points) {
        ext_ok = false;
      }
    }
    if (ext_ok && ext_sum <= kStagedMaxTableValues) {
      return 2;
    }
  }
  return 1;
}

// Verify numerical parity between an unstaged row function and its staged
// counterpart on the 3x3x3 corner/midpoint sample grid.
inline bool probe_staged_parity(sm_row_fn whole_fn, const double* whole_x, int whole_nx,
                                const double* whole_par, sm_row_fn staged_fn,
                                const double* staged_x, int staged_nx, const double* staged_par,
                                const double* time, int n_time, const double* duration,
                                const double* duration_index, int n_dur, int individuals,
                                double rel_tol = kStagedParityRelTol) {
  if (whole_fn == nullptr || staged_fn == nullptr || individuals <= 0 || n_time <= 0 ||
      n_dur <= 0) {
    return false;
  }
  const auto sample_3 = [](int n, int out[3]) -> int {
    int count = 0;
    const int cand[3] = {0, (n - 1) / 2, n - 1};
    for (int i = 0; i < 3; ++i) {
      bool dup = false;
      for (int j = 0; j < count; ++j) {
        if (out[j] == cand[i]) {
          dup = true;
          break;
        }
      }
      if (!dup) {
        out[count++] = cand[i];
      }
    }
    return count;
  };
  int b_idx[3];
  int t_idx[3];
  int d_idx[3];
  const int nb = sample_3(individuals, b_idx);
  const int nt = sample_3(n_time, t_idx);
  const int nd = sample_3(n_dur, d_idx);
  const std::size_t wnx = static_cast<std::size_t>(whole_nx > 0 ? whole_nx : 0);
  const std::size_t snx = static_cast<std::size_t>(staged_nx > 0 ? staged_nx : 0);
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  for (int ib = 0; ib < nb; ++ib) {
    const int b = b_idx[ib];
    const double* wx = whole_x + static_cast<std::size_t>(b) * wnx;
    const double* sx = staged_x + static_cast<std::size_t>(b) * snx;
    for (int it = 0; it < nt; ++it) {
      const int ti = t_idx[it];
      const double tv = time[ti];
      const double sv = static_cast<double>(ti);
      for (int id = 0; id < nd; ++id) {
        const int di = d_idx[id];
        const double dv = duration[di];
        const double sdv = duration_index[di];
        double before = qnan;
        double after = qnan;
        whole_fn(tv, &dv, 1, wx, whole_par, &before);
        staged_fn(sv, &sdv, 1, sx, staged_par, &after);
        if (!std::isfinite(before) || !std::isfinite(after)) {
          return false;
        }
        if (std::abs(after - before) > rel_tol * std::max(std::abs(after), std::abs(before))) {
          return false;
        }
      }
    }
  }
  return true;
}

}  // namespace runtime
}  // namespace smkov

#endif  // SMKOV_RUNTIME_NATIVE_BLOCK_H
