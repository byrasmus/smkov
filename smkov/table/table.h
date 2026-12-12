// smkov grouped 1D/2D interpolation tables (sm_table).
//
// Packs per-group knot vectors and rectangular value grids into a single flat
// double buffer evaluated in-place with zero heap allocations and zero
// language-runtime callbacks:
//   * O(1) regular-grid indexing with exact IEEE-754 boundary knot checks;
//   * amortized O(1) monotone-cursor search for irregular knots;
//   * 1D (t or d) and 2D (t, d) linear, constant (right/left continuous),
//     mixed-axis interpolation, optional per-individual time offset, and
//     clamp / zero / linear / error extrapolation;
//   * group-deduplicated tabulation (tabulate_grouped()) so portfolios with
//     many individuals sharing a few strata evaluate each unique group once.

#ifndef SMKOV_TABLE_TABLE_H
#define SMKOV_TABLE_TABLE_H

#include <smkov/base/error.h>
#include <smkov/base/parallel.h>
#include <smkov/cpu/plugin.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace smkov {
namespace interp_table {

constexpr double kTableMagic = 1397576770.0;  // "SMTB"
constexpr double kTableVersion = 1.0;

enum Method : int {
  kLinear = 0,
  kConstant = 1,
};

enum Continuity : int {
  kRight = 0,  // [k_i, k_{i+1}) (cadlag, R approx f = 0)
  kLeft = 1,   // (k_i, k_{i+1}] (caglad, R approx f = 1)
};

enum Extrapolate : int {
  kClamp = 0,
  kZero = 1,
  kExtrapLinear = 2,
  kError = 3,
};

// Positions in the header.
enum HeaderEntry : int {
  kMagicAt = 0,
  kVersionAt,
  kGroupCountAt,
  kHasTAt,
  kHasDAt,
  kHasTOffsetAt,
  kGroupColumnAt,    // covariate with the group, or -1
  kTOffsetColumnAt,  // covariate added to t, or -1
  kTMethodAt,
  kDMethodAt,
  kTContinuityAt,
  kDContinuityAt,
  kTExtrapolateAt,
  kDExtrapolateAt,
  kHasMissingAt,
  kMissingValueAt,  // the value of an unknown group
  kLengthAt,        // of the whole buffer
  kReservedAt,
  kHeaderLen
};

// Positions in the entries of a group. Knots and values are given by their
// offset in the buffer.
enum GroupEntry : int {
  kTCountAt = 0,
  kDCountAt,
  kTKnotsAt,
  kDKnotsAt,
  kValuesAt,  // d fastest
  kTRegularAt,
  kTStepAt,
  kTInverseStepAt,
  kDRegularAt,
  kDInverseStepAt,
  kGroupMetaLen
};

// Whether `par` starts with the header of a packed table of this version.
inline bool is_packed_table(const double* par) noexcept {
  return par != nullptr && par[kMagicAt] == kTableMagic && par[kVersionAt] == kTableVersion;
}

inline bool is_packed_table(const double* par, std::size_t par_len) noexcept {
  return par_len >= static_cast<std::size_t>(kHeaderLen) && is_packed_table(par);
}

}  // namespace interp_table
}  // namespace smkov

namespace smkov {
namespace interp_table {

struct TableGroups {
  std::vector<int> row_order;     // 0-based rows in group order
  std::vector<int> group_starts;  // 0-based first position of each group in row_order
  std::vector<int> group_ends;    // one past each group's last position
  // key_cols[c][g]: the code of column c shared by group g's rows.
  std::vector<std::vector<int>> key_cols;
};

// Groups `n_rows` rows by `n_cols` code columns, each code in
// [0, cardinalities[c]). Without columns every row is in one group. A stable
// least-significant-column counting sort gives the same order as a stable
// lexicographic sort in O(n_rows * n_cols).
inline TableGroups group_table_rows(const int* const* code_cols, int n_cols, int n_rows,
                                    const int* cardinalities) {
  if (n_cols < 0 || n_rows < 0) {
    fail("internal: negative table group dimensions");
  }
  for (int c = 0; c < n_cols; ++c) {
    if (code_cols[c] == nullptr && n_rows > 0) {
      fail("internal: table group codes are null");
    }
    if (cardinalities[c] < 1) {
      fail("internal: table group column without levels");
    }
    for (int i = 0; i < n_rows; ++i) {
      const int code = code_cols[c][i];
      if (code < 0 || code >= cardinalities[c]) {
        fail("internal: table group code %d outside [0, %d)", code, cardinalities[c]);
      }
    }
  }

  TableGroups out;
  out.key_cols.resize(static_cast<std::size_t>(n_cols));
  out.row_order.resize(static_cast<std::size_t>(n_rows));
  for (int i = 0; i < n_rows; ++i) {
    out.row_order[static_cast<std::size_t>(i)] = i;
  }
  if (n_rows == 0) {
    return out;
  }

  std::vector<int> sorted(static_cast<std::size_t>(n_rows));
  std::vector<int> counts;
  for (int c = n_cols - 1; c >= 0; --c) {
    const int* codes = code_cols[c];
    counts.assign(static_cast<std::size_t>(cardinalities[c]) + 1u, 0);
    for (int i = 0; i < n_rows; ++i) {
      ++counts[static_cast<std::size_t>(codes[i]) + 1u];
    }
    for (std::size_t k = 1; k < counts.size(); ++k) {
      counts[k] += counts[k - 1];
    }
    for (int row : out.row_order) {
      sorted[static_cast<std::size_t>(counts[static_cast<std::size_t>(codes[row])]++)] = row;
    }
    out.row_order.swap(sorted);
  }

  out.group_starts.push_back(0);
  for (int i = 1; i < n_rows; ++i) {
    const int row = out.row_order[static_cast<std::size_t>(i)];
    const int prev = out.row_order[static_cast<std::size_t>(i - 1)];
    for (int c = 0; c < n_cols; ++c) {
      if (code_cols[c][row] != code_cols[c][prev]) {
        out.group_ends.push_back(i);
        out.group_starts.push_back(i);
        break;
      }
    }
  }
  out.group_ends.push_back(n_rows);
  for (int c = 0; c < n_cols; ++c) {
    std::vector<int>& keys = out.key_cols[static_cast<std::size_t>(c)];
    keys.reserve(out.group_starts.size());
    for (int start : out.group_starts) {
      keys.push_back(code_cols[c][out.row_order[static_cast<std::size_t>(start)]]);
    }
  }
  return out;
}

}  // namespace interp_table
}  // namespace smkov

namespace smkov {
namespace table {

// Shared maximum element count for host-allocated tabulation buffers.
inline constexpr double kMaxTableCells = 2e9;

// A strided coordinate over (individual b, time step n, duration cell k):
// value(b, n, k) = p[b * sb + n * sn + k * sk]; `len` values at p.
struct TableCoord {
  const double* p = nullptr;
  std::size_t len = 0;
  double sb = 0;
  double sn = 0;
  double sk = 0;
};

namespace detail {
enum class TableRowLayout { Contiguous, Broadcast, Strided, Mapped };

inline void check_coord(const TableCoord& c, int nb, int nn, int nk) {
  if (c.p == nullptr)
    fail("internal: table coordinate without values");
  // The row loops form offsets in double and convert them to ptrdiff_t.
  constexpr double kMaxOffset =
      std::min(0x1p53 - 1.0, static_cast<double>(std::numeric_limits<std::ptrdiff_t>::max()));
  const auto valid_stride = [](double stride) {
    return stride >= 0.0 && stride <= kMaxOffset &&
           static_cast<double>(static_cast<std::ptrdiff_t>(stride)) == stride;
  };
  if (!valid_stride(c.sb) || !valid_stride(c.sn) || !valid_stride(c.sk))
    fail("internal: invalid table stride");
  const double max_offset = (nb - 1) * c.sb + (nn - 1) * c.sn + (nk - 1) * c.sk;
  if (max_offset > kMaxOffset || static_cast<std::size_t>(max_offset) >= c.len)
    fail("internal: table coordinate strides exceed the buffer or supported index range");
}
}  // namespace detail

// Values of a row function fn (with its optional point-list companion pts)
// on the grid nb x nn x nk; an axis the function does not vary over has size
// one. x holds nx data values per individual, par the parameters. The result
// (nb * nn * nk values) is laid out duration fastest, then time, then
// individual. A row of durations is one call, so SIMD row functions work at
// full width. Runs over `threads` OpenMP threads.
//
// With `k_map`, the nk durations are the distinct values of a grid of
// `nk_out` cells (durations clipped at a limit repeat): row r of the result
// holds nk_out values, cell k the value of duration k_map[k] (zero-based),
// each computed once.
inline void tabulate_rows(sm_row_fn fn, sm_points_fn pts, const TableCoord& t, const TableCoord& d,
                          const double* x, std::size_t x_len, int nx, const double* par,
                          std::size_t par_len, int nb, int nn, int nk, int threads, double* out,
                          const int* k_map = nullptr, int nk_out = 0, sm_row_fn x_batch = nullptr) {
  if (fn == nullptr)
    fail("invalid function pointer");
  if (nb < 1 || nn < 1 || nk < 1 || nx < 0)
    fail("internal: invalid table dimensions");
  const double cells = static_cast<double>(nb) * nn * nk;
  if (cells > kMaxTableCells)
    fail("A table of %.0f values is too large; use a smaller `batch_size`.", cells);
  if (x == nullptr || x_len < std::max<std::size_t>(1, static_cast<std::size_t>(nb) * nx)) {
    fail("internal: table covariate block too short");
  }
  if (par == nullptr || par_len < 1)
    fail("internal: table parameter block empty");
  detail::check_coord(t, nb, nn, nk);
  detail::check_coord(d, nb, nn, nk);
  if (t.sk != 0)
    fail("internal: time cannot vary over duration cells");
  if (k_map != nullptr) {
    if (nk_out < 1 || d.sk != 1)
      fail("internal: a duration map needs a row of durations");
    for (int k = 0; k < nk_out; ++k)
      if (k_map[k] < 0 || k_map[k] >= nk)
        fail("internal: invalid duration map");
    const double cells_out = static_cast<double>(nb) * nn * nk_out;
    if (cells_out > kMaxTableCells)
      fail("A table of %.0f values is too large; use a smaller `batch_size`.", cells_out);
  }
  if (threads < 1)
    threads = 1;
  const int max_useful = cells < 4096.0 ? 1 : std::max(1, static_cast<int>(cells / 4096.0));
  const int team_all = std::max(1, std::min(threads, max_useful));
  if (x_batch != nullptr && nk == 1 && nn == 1 && nb >= 1 && k_map == nullptr) {
    // One value per individual: transpose tiles of up to 64 individuals into L1-resident
    // SoA blocks and evaluate across individuals with full SIMD width. The time and the
    // duration are the two columns after the covariates.
    constexpr int kTile = 64;
    const int n_tiles = (nb + kTile - 1) / kTile;
    const int team = std::max(1, std::min(threads, n_tiles));
    smkov::threading::for_static(team, n_tiles, [&](int, int tbeg, int tend) {
      std::vector<double> x_soa((static_cast<std::size_t>(nx) + 2) * kTile);
      alignas(32) double out_tile[kTile];
      for (int tile = tbeg; tile < tend; ++tile) {
        const int b0 = tile * kTile;
        const int cnt = std::min(kTile, nb - b0);
        const int cnt_pad = (cnt + 3) & ~3;
        for (int c = 0; c < nx + 2; ++c) {
          const double* src = c < nx ? x + c : c == nx ? t.p : d.p;
          const double stride = c < nx ? nx : c == nx ? t.sb : d.sb;
          double* dst = x_soa.data() + static_cast<std::size_t>(c) * kTile;
          for (int i = 0; i < cnt; ++i) {
            dst[i] = src[static_cast<std::size_t>(b0 + i) * static_cast<std::size_t>(stride)];
          }
          const double pad = dst[cnt - 1];
          for (int i = cnt; i < cnt_pad; ++i) {
            dst[i] = pad;
          }
        }
        x_batch(t.p[0], x_soa.data(), cnt_pad, x, par, out_tile);
        std::copy_n(out_tile, cnt, out + b0);
      }
    });
    return;
  }
  // Only the columns bound to this function enter its key. Byte equality
  // preserves signed zero and NaN payloads. Compute directly into each first
  // occurrence, then scatter from those immutable rows after the team joins.
  std::vector<int> first, source;
  const std::size_t width = static_cast<std::size_t>(nn) * nk;
  if (nb > 1 && !t.sb && !d.sb && width >= 64 && width >= static_cast<std::size_t>(nx)) {
    std::unordered_map<std::string_view, int> seen;
    seen.reserve(nb);
    first.reserve(nb);
    source.reserve(nb);
    for (int b = 0; b < nb; ++b) {
      const auto* start = x + static_cast<std::size_t>(b) * nx;
      const std::string_view key(reinterpret_cast<const char*>(start), nx * sizeof(double));
      const auto entry = seen.emplace(key, b);
      if (entry.second)
        first.push_back(b);
      source.push_back(entry.first->second);
    }
    if (static_cast<int>(first.size()) == nb)
      first.clear();
  }
  const int count = first.empty() ? nb : static_cast<int>(first.size());
  const auto scatter = [&] {
    if (first.empty())
      return;
    const auto len = static_cast<std::size_t>(nn) * (k_map ? nk_out : nk);
    smkov::threading::for_static(std::min(team_all, nb), nb, [&](int, int begin, int end) {
      for (int b = begin; b < end; ++b) {
        if (b != source[b])
          std::copy_n(out + source[b] * len, len, out + b * len);
      }
    });
  };
  if (pts != nullptr && nk == 1 && nn > 1 && k_map == nullptr) {
    // One value per (individual, time step): time and duration both run
    // along the time axis, so a whole individual is one list of points.
    const bool t_run = t.sn == 1;
    const bool d_run = d.sn == 1;
    if ((t_run || t.sn == 0) && (d_run || d.sn == 0)) {
      // for_static() runs a team of one in the calling thread
      const int team = std::min(team_all, count);
      smkov::threading::for_static(team, count, [&](int, int b_beg, int b_end) {
        std::vector<double> tb(t_run ? 0 : nn), db(d_run ? 0 : nn);
        for (int j = b_beg; j < b_end; ++j) {
          const int b = first.empty() ? j : first[j];
          const double* tp = t.p + static_cast<std::ptrdiff_t>(b * t.sb);
          const double* dp = d.p + static_cast<std::ptrdiff_t>(b * d.sb);
          if (!t_run) {
            std::fill(tb.begin(), tb.end(), tp[0]);
            tp = tb.data();
          }
          if (!d_run) {
            std::fill(db.begin(), db.end(), dp[0]);
            dp = db.data();
          }
          pts(tp, dp, nn, x + static_cast<std::ptrdiff_t>(b) * nx, par,
              out + static_cast<std::ptrdiff_t>(b) * nn);
        }
      });
      scatter();
      return;
    }
  }
  const std::ptrdiff_t rows = static_cast<std::ptrdiff_t>(count) * nn;
  const int team = rows < 8 ? 1 : std::min(team_all, static_cast<int>(rows));
  using Layout = detail::TableRowLayout;
  const auto run_rows = [&](auto row_layout) {
    constexpr auto kLayout = decltype(row_layout)::value;
    const auto duration_stride = static_cast<std::ptrdiff_t>(d.sk);
    // Axis legend: b is the individual, n is the time step, k is the duration cell.
    smkov::threading::for_static(team, rows, [&](int, std::ptrdiff_t begin, std::ptrdiff_t end) {
      std::vector<double> scratch(kLayout == Layout::Mapped || kLayout == Layout::Strided ? nk : 0);
      for (std::ptrdiff_t j = begin; j < end; ++j) {
        const std::ptrdiff_t b = first.empty() ? j / nn : first[j / nn];
        const std::ptrdiff_t n = j % nn;
        const std::ptrdiff_t r = b * nn + n;
        const auto base_t = static_cast<std::ptrdiff_t>(b * t.sb + n * t.sn);
        const auto base_d = static_cast<std::ptrdiff_t>(b * d.sb + n * d.sn);
        const double* duration = d.p + base_d;
        if constexpr (kLayout == Layout::Strided) {
          for (int k = 0; k < nk; ++k)
            scratch[k] = duration[k * duration_stride];
          duration = scratch.data();
        }
        if constexpr (kLayout == Layout::Mapped) {
          fn(t.p[base_t], duration, nk, x + b * nx, par, scratch.data());
          double* row = out + r * nk_out;
          for (int k = 0; k < nk_out; ++k)
            row[k] = scratch[k_map[k]];
        } else if constexpr (kLayout == Layout::Broadcast) {
          double value;
          fn(t.p[base_t], duration, 1, x + b * nx, par, &value);
          std::fill_n(out + r * nk, nk, value);
        } else {
          fn(t.p[base_t], duration, nk, x + b * nx, par, out + r * nk);
        }
      }
    });
  };
  if (k_map != nullptr) {
    run_rows(std::integral_constant<Layout, Layout::Mapped>{});
  } else if (d.sk == 1 || nk == 1) {
    run_rows(std::integral_constant<Layout, Layout::Contiguous>{});
  } else if (d.sk == 0) {
    run_rows(std::integral_constant<Layout, Layout::Broadcast>{});
  } else {
    run_rows(std::integral_constant<Layout, Layout::Strided>{});
  }
  scatter();
}

}  // namespace table
}  // namespace smkov

namespace smkov {
namespace interp_table {

inline int parse_method(const std::string& name) {
  if (name == "linear") {
    return kLinear;
  }
  if (name == "constant") {
    return kConstant;
  }
  fail("internal: unknown table method '%s'", name.c_str());
}

inline int parse_continuity(const std::string& name) {
  if (name == "right") {
    return kRight;
  }
  if (name == "left") {
    return kLeft;
  }
  fail("internal: unknown table continuity '%s'", name.c_str());
}

inline int parse_extrapolate(const std::string& name) {
  if (name == "clamp") {
    return kClamp;
  }
  if (name == "zero") {
    return kZero;
  }
  if (name == "linear") {
    return kExtrapLinear;
  }
  if (name == "error") {
    return kError;
  }
  fail("internal: unknown table extrapolate '%s'", name.c_str());
}

struct TableSpec {
  bool has_t = false;
  bool has_d = false;
  bool has_by = false;
  bool has_t_offset = false;
  int t_method = kLinear;
  int d_method = kLinear;
  int t_continuity = kRight;
  int d_continuity = kRight;
  int t_extrap = kClamp;
  int d_extrap = kClamp;
  bool has_missing_val = false;
  double missing_val = 0.0;
};

struct GroupData {
  std::vector<double> t_knots;  // empty if !has_t
  std::vector<double> d_knots;  // empty if !has_d
  std::vector<double> values;   // length max(1, n_t) * max(1, n_d), d fastest
};

namespace detail {

enum LocateStatus : int {
  kStatusOk = 0,
  kStatusZero = 1,
  kStatusError = 2,
};

struct AxisLocate {
  int i0 = 0;
  int i1 = 0;
  double w = 0.0;
  int status = kStatusOk;
};

inline bool detect_regular(const std::vector<double>& knots, double& step_out,
                           double& inv_step_out) {
  step_out = 0.0;
  inv_step_out = 0.0;
  const std::size_t n = knots.size();
  if (n < 2 || n > 10000000u)
    return false;
  const double span = knots[n - 1] - knots[0];
  if (!(span > 0.0) || !std::isfinite(span))
    return false;
  const double step = span / static_cast<double>(n - 1);
  if (!(step > 0.0) || !std::isfinite(step))
    return false;
  const double tol = 1e-11 * step;
  for (std::size_t i = 1; i + 1 < n; ++i) {
    const double expected = knots[0] + static_cast<double>(i) * step;
    if (std::abs(knots[i] - expected) > tol)
      return false;
  }
  const double inv_step = 1.0 / step;
  if (!std::isfinite(inv_step))
    return false;
  step_out = step;
  inv_step_out = inv_step;
  return true;
}

inline void validate_knots(const std::vector<double>& knots, const char* axis_name, int group_idx) {
  if (knots.empty())
    fail("sm_table: group %d has no %s knots.", group_idx + 1, axis_name);
  for (std::size_t i = 0; i < knots.size(); ++i) {
    if (!std::isfinite(knots[i])) {
      fail("sm_table: group %d has non-finite %s knot.", group_idx + 1, axis_name);
    }
    if (i > 0 && !(knots[i] > knots[i - 1])) {
      fail("sm_table: group %d has duplicate or unsorted %s knots.", group_idx + 1, axis_name);
    }
  }
}

// Interval index i in [0, n - 2] for knots[0] < q < knots[n - 1].
// When LeftCont is false: knots[i] <= q < knots[i + 1].
// When LeftCont is true:  knots[i] < q <= knots[i + 1].
template <bool Regular, bool LeftCont>
inline int find_interval(double q, const double* __restrict__ knots, int n, double inv_step,
                         int& hint) noexcept {
  // Whether q lies in interval i or a later one.
  const auto reached = [q, knots](int i) noexcept {
    return LeftCont ? knots[i] < q : knots[i] <= q;
  };
  if constexpr (Regular) {
    int i = static_cast<int>(std::floor((q - knots[0]) * inv_step));
    if (i < 0)
      i = 0;
    else if (i > n - 2)
      i = n - 2;
    while (i > 0 && !reached(i))
      --i;
    while (i + 1 < n - 1 && reached(i + 1))
      ++i;
    return i;
  } else {
    // Branches, which are predicted: a minimum and maximum would make every
    // search wait for the previous one.
    int h = hint;
    if (h < 0)
      h = 0;
    else if (h > n - 2)
      h = n - 2;
    int lo = 0;
    int hi = n - 1;
    if (reached(h + 1)) {
      if (!reached(h + 2)) {  // h + 2 <= n - 1, because q < knots[n - 1]
        hint = h + 1;
        return hint;
      }
      lo = h + 2;
    } else {
      if (reached(h))
        return h;
      hi = h;
    }
    while (lo + 1 < hi) {
      const int mid = lo + ((hi - lo) >> 1);
      if (reached(mid))
        lo = mid;
      else
        hi = mid;
    }
    hint = lo;
    return lo;
  }
}

template <bool Regular, bool Constant, bool LeftCont>
inline AxisLocate locate_axis_t(double q, const double* __restrict__ knots, int n, double inv_step,
                                int extrap, int& hint) noexcept {
  if (std::isnan(q))
    return AxisLocate{0, 0, 0.0, kStatusError};
  if (n <= 1) {
    if (q == knots[0])
      return AxisLocate{0, 0, 0.0, kStatusOk};
    if (extrap == kZero)
      return AxisLocate{0, 0, 0.0, kStatusZero};
    if (extrap == kError)
      return AxisLocate{0, 0, 0.0, kStatusError};
    return AxisLocate{0, 0, 0.0, kStatusOk};
  }
  const double k_first = knots[0];
  const double k_last = knots[n - 1];
  if (q < k_first) {
    if (extrap == kClamp)
      return AxisLocate{0, 0, 0.0, kStatusOk};
    if (extrap == kZero)
      return AxisLocate{0, 0, 0.0, kStatusZero};
    if (extrap == kError)
      return AxisLocate{0, 0, 0.0, kStatusError};
    if constexpr (Constant) {
      return AxisLocate{0, 0, 0.0, kStatusOk};
    } else {
      const double w = (q - k_first) / (knots[1] - k_first);
      return AxisLocate{0, 1, w, kStatusOk};
    }
  }
  if (q > k_last) {
    if (extrap == kClamp)
      return AxisLocate{n - 1, n - 1, 0.0, kStatusOk};
    if (extrap == kZero)
      return AxisLocate{0, 0, 0.0, kStatusZero};
    if (extrap == kError)
      return AxisLocate{0, 0, 0.0, kStatusError};
    if constexpr (Constant) {
      return AxisLocate{n - 1, n - 1, 0.0, kStatusOk};
    } else {
      const double w = (q - knots[n - 2]) / (k_last - knots[n - 2]);
      return AxisLocate{n - 2, n - 1, w, kStatusOk};
    }
  }
  if (q == k_first)
    return AxisLocate{0, 0, 0.0, kStatusOk};
  if (q == k_last)
    return AxisLocate{n - 1, n - 1, 0.0, kStatusOk};

  const int i = find_interval<Regular, (Constant && LeftCont)>(q, knots, n, inv_step, hint);
  if constexpr (Constant) {
    const int idx = LeftCont ? (i + 1) : i;
    return AxisLocate{idx, idx, 0.0, kStatusOk};
  } else {
    if (q == knots[i])
      return AxisLocate{i, i, 0.0, kStatusOk};
    const double w = (q - knots[i]) / (knots[i + 1] - knots[i]);
    return AxisLocate{i, i + 1, w, kStatusOk};
  }
}

inline AxisLocate locate_axis(double q, const double* __restrict__ knots, int n, bool regular,
                              double inv_step, int method, int continuity, int extrap,
                              int& hint) noexcept {
  if (regular) {
    if (method == kLinear)
      return locate_axis_t<true, false, false>(q, knots, n, inv_step, extrap, hint);
    if (continuity == kLeft)
      return locate_axis_t<true, true, true>(q, knots, n, inv_step, extrap, hint);
    return locate_axis_t<true, true, false>(q, knots, n, inv_step, extrap, hint);
  }
  if (method == kLinear)
    return locate_axis_t<false, false, false>(q, knots, n, inv_step, extrap, hint);
  if (continuity == kLeft)
    return locate_axis_t<false, true, true>(q, knots, n, inv_step, extrap, hint);
  return locate_axis_t<false, true, false>(q, knots, n, inv_step, extrap, hint);
}

// Interpolate a row of knot values at the query points q along one axis.
// `value_at(i)` is the row's value at knot i: a stored table row, or for a 2D
// table the blend of two rows at the other axis' weight.
template <bool Regular, bool Constant, bool LeftCont, class ValueAt>
inline void eval_row_t(const double* __restrict__ q, int n_pts, const double* __restrict__ knots,
                       int n_knots, ValueAt value_at, double inv_step, int extrap,
                       double* __restrict__ out) noexcept {
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  if (n_knots <= 1) {
    const double k0 = knots[0];
    const double y0 = value_at(0);
    for (int k = 0; k < n_pts; ++k) {
      const double x = q[k];
      if (std::isnan(x)) {
        out[k] = kNaN;
      } else if (x == k0 || extrap == kClamp || extrap == kExtrapLinear) {
        out[k] = y0;
      } else {
        out[k] = (extrap == kZero) ? 0.0 : kNaN;
      }
    }
    return;
  }

  const double k_first = knots[0];
  const double k_last = knots[n_knots - 1];
  int hint = 0;
  int k = 0;
  while (k < n_pts) {
    const double x = q[k];
    if (x < k_first) {
      if (extrap == kClamp || (Constant && extrap == kExtrapLinear)) {
        const double y0 = value_at(0);
        do {
          out[k++] = y0;
        } while (k < n_pts && q[k] < k_first);
      } else if (extrap == kZero) {
        do {
          out[k++] = 0.0;
        } while (k < n_pts && q[k] < k_first);
      } else if (extrap == kError) {
        do {
          out[k++] = kNaN;
        } while (k < n_pts && q[k] < k_first);
      } else {
        const double y0 = value_at(0);
        const double slope = (value_at(1) - y0) / (knots[1] - k_first);
        do {
          out[k] = y0 + (q[k] - k_first) * slope;
          ++k;
        } while (k < n_pts && q[k] < k_first);
      }
      continue;
    }
    if (x > k_last) {
      if (extrap == kClamp || (Constant && extrap == kExtrapLinear)) {
        const double yn = value_at(n_knots - 1);
        do {
          out[k++] = yn;
        } while (k < n_pts && q[k] > k_last);
      } else if (extrap == kZero) {
        do {
          out[k++] = 0.0;
        } while (k < n_pts && q[k] > k_last);
      } else if (extrap == kError) {
        do {
          out[k++] = kNaN;
        } while (k < n_pts && q[k] > k_last);
      } else {
        const double kl = knots[n_knots - 2];
        const double yl = value_at(n_knots - 2);
        const double slope = (value_at(n_knots - 1) - yl) / (k_last - kl);
        do {
          out[k] = yl + (q[k] - kl) * slope;
          ++k;
        } while (k < n_pts && q[k] > k_last);
      }
      continue;
    }
    if (std::isnan(x)) {
      out[k++] = kNaN;
      continue;
    }
    if (x == k_first) {
      out[k++] = value_at(0);
      continue;
    }
    if (x == k_last) {
      out[k++] = value_at(n_knots - 1);
      continue;
    }

    const int i = find_interval<Regular, (Constant && LeftCont)>(x, knots, n_knots, inv_step, hint);
    const double k_lo = knots[i];
    const double k_hi = knots[i + 1];
    if constexpr (Constant) {
      if constexpr (LeftCont) {
        const double y_val = value_at(i + 1);
        do {
          out[k++] = y_val;
        } while (k < n_pts && q[k] > k_lo && q[k] <= k_hi);
      } else {
        const double y_val = value_at(i);
        do {
          out[k++] = y_val;
        } while (k < n_pts && q[k] >= k_lo && q[k] < k_hi);
      }
    } else {
      const double y0 = value_at(i);
      const double slope = (value_at(i + 1) - y0) / (k_hi - k_lo);
      do {
        out[k] = y0 + (q[k] - k_lo) * slope;
        ++k;
      } while (k < n_pts && q[k] >= k_lo && q[k] < k_hi);
    }
  }
}

// eval_row_t() for the axis' grid type and interpolation method. The 1D row
// captures its values by reference and the 2D blend by value: with GCC 13 at
// R's default optimisation on x86-64, the opposite captures made 4,096-point
// rows 1-4% slower.
template <class ValueAt>
inline void eval_row(const double* __restrict__ q, int n_pts, const double* __restrict__ knots,
                     int n_knots, ValueAt value_at, bool regular, double inv_step, int method,
                     int continuity, int extrap, double* __restrict__ out) noexcept {
  if (regular) {
    if (method == kLinear)
      eval_row_t<true, false, false>(q, n_pts, knots, n_knots, value_at, inv_step, extrap, out);
    else if (continuity == kLeft)
      eval_row_t<true, true, true>(q, n_pts, knots, n_knots, value_at, inv_step, extrap, out);
    else
      eval_row_t<true, true, false>(q, n_pts, knots, n_knots, value_at, inv_step, extrap, out);
  } else {
    if (method == kLinear)
      eval_row_t<false, false, false>(q, n_pts, knots, n_knots, value_at, inv_step, extrap, out);
    else if (continuity == kLeft)
      eval_row_t<false, true, true>(q, n_pts, knots, n_knots, value_at, inv_step, extrap, out);
    else
      eval_row_t<false, true, false>(q, n_pts, knots, n_knots, value_at, inv_step, extrap, out);
  }
}

inline void eval_1d_row(const double* __restrict__ q, int n_pts, const double* __restrict__ knots,
                        int n_knots, const double* __restrict__ vals, bool regular, double inv_step,
                        int method, int continuity, int extrap, double* __restrict__ out) noexcept {
  auto value_at = [&](int i) noexcept { return vals[i]; };
  eval_row(q, n_pts, knots, n_knots, value_at, regular, inv_step, method, continuity, extrap, out);
}

// The row at weight wt between rows row0 and row1 of a 2D table.
inline void eval_2d_blend_row(const double* __restrict__ q, int n_pts,
                              const double* __restrict__ knots, int n_knots,
                              const double* __restrict__ row0, const double* __restrict__ row1,
                              double wt, bool regular, double inv_step, int method, int continuity,
                              int extrap, double* __restrict__ out) noexcept {
  auto value_at = [row0, row1, wt](int i) noexcept { return row0[i] + wt * (row1[i] - row0[i]); };
  eval_row(q, n_pts, knots, n_knots, value_at, regular, inv_step, method, continuity, extrap, out);
}

// One axis of a group of a packed table: its knots and how a value between
// them is read (pack() lays out the header and the group's meta entries).
struct TableAxis {
  const double* knots;
  int n;
  bool regular;
  double inv_step;
  int method;
  int continuity;
  int extrap;

  AxisLocate locate(double q, int& hint) const noexcept {
    return locate_axis(q, knots, n, regular, inv_step, method, continuity, extrap, hint);
  }
  // The row of knot values `row` at the n_pts points q.
  void row(const double* q, int n_pts, const double* values, double* out) const noexcept {
    eval_1d_row(q, n_pts, knots, n, values, regular, inv_step, method, continuity, extrap, out);
  }
  // The blend at weight wt between rows row0 and row1 at the n_pts points q.
  void blend(const double* q, int n_pts, const double* row0, const double* row1, double wt,
             double* out) const noexcept {
    eval_2d_blend_row(q, n_pts, knots, n, row0, row1, wt, regular, inv_step, method, continuity,
                      extrap, out);
  }
};

// Group g of a packed table: its t and d axes (each read only if the table
// has it) and its values, d fastest.
struct TableGroup {
  TableAxis t;
  TableAxis d;
  const double* vals;
};

inline TableGroup table_group(const double* par, int g) noexcept {
  const double* meta = par + kHeaderLen + static_cast<std::ptrdiff_t>(g) * kGroupMetaLen;
  const auto at = [par](double offset) { return par + static_cast<std::ptrdiff_t>(offset); };
  const auto rule = [par](HeaderEntry entry) { return static_cast<int>(par[entry]); };
  return {{at(meta[kTKnotsAt]), static_cast<int>(meta[kTCountAt]), meta[kTRegularAt] != 0.0,
           meta[kTInverseStepAt], rule(kTMethodAt), rule(kTContinuityAt), rule(kTExtrapolateAt)},
          {at(meta[kDKnotsAt]), static_cast<int>(meta[kDCountAt]), meta[kDRegularAt] != 0.0,
           meta[kDInverseStepAt], rule(kDMethodAt), rule(kDContinuityAt), rule(kDExtrapolateAt)},
          at(meta[kValuesAt])};
}

// The value of values v at a point located on one axis.
inline double located_value(const AxisLocate& l, const double* v) noexcept {
  return (l.i0 == l.i1) ? v[l.i0] : v[l.i0] + l.w * (v[l.i1] - v[l.i0]);
}

// The value of a point that locate() could not place on the grid.
inline double unlocated_value(const AxisLocate& l) noexcept {
  return (l.status == kStatusZero) ? 0.0 : std::numeric_limits<double>::quiet_NaN();
}

// Validate a floating-point group code before narrowing to int so non-integer
// values never truncate and out-of-int-range values avoid UB. Because int fits
// exactly in IEEE-754 double, 0 <= raw_g < n_groups_d guarantees trunc(raw_g)
// is representable in int without calling libm floor(). Returns -1 if invalid.
SM_INLINE int resolve_group_index(double raw_g, double n_groups_d) noexcept {
  if (__builtin_expect(raw_g >= 0.0 && raw_g < n_groups_d, 1)) {
    const int candidate = static_cast<int>(raw_g);
    if (__builtin_expect(static_cast<double>(candidate) == raw_g, 1))
      return candidate;
  }
  return -1;
}

// The table's group of an individual with covariates x. False when the group
// is missing or unknown; every value is then `fill`.
inline bool select_group(const double* par, const double* x, int& g, double& fill) noexcept {
  g = 0;
  const int x_group_col = static_cast<int>(par[kGroupColumnAt]);
  if (x_group_col < 0)
    return true;
  const double raw_g = x[x_group_col];
  const int resolved = resolve_group_index(raw_g, par[kGroupCountAt]);
  if (__builtin_expect(resolved >= 0, 1)) {
    g = resolved;
    return true;
  }
  if (std::isnan(raw_g)) {
    fill = std::numeric_limits<double>::quiet_NaN();
    return false;
  }
  fill =
      (par[kHasMissingAt] != 0.0) ? par[kMissingValueAt] : std::numeric_limits<double>::quiet_NaN();
  return false;
}

// The value of group tg at one point (t_val, d_val), with a cursor per axis.
inline double eval_point(const TableGroup& tg, bool has_t, bool has_d, double t_val, double d_val,
                         int& hint_t, int& hint_d) noexcept {
  if (!has_t && !has_d)
    return tg.vals[0];
  if (!has_d) {
    const AxisLocate lt = tg.t.locate(t_val, hint_t);
    return (lt.status != kStatusOk) ? unlocated_value(lt) : located_value(lt, tg.vals);
  }
  if (!has_t) {
    const AxisLocate ld = tg.d.locate(d_val, hint_d);
    return (ld.status != kStatusOk) ? unlocated_value(ld) : located_value(ld, tg.vals);
  }
  const AxisLocate lt = tg.t.locate(t_val, hint_t);
  if (lt.status != kStatusOk)
    return unlocated_value(lt);
  const AxisLocate ld = tg.d.locate(d_val, hint_d);
  if (ld.status != kStatusOk)
    return unlocated_value(ld);
  const int n_d = tg.d.n;
  const double v0 = located_value(ld, tg.vals + static_cast<std::ptrdiff_t>(lt.i0) * n_d);
  if (lt.i0 == lt.i1)
    return v0;
  const double v1 = located_value(ld, tg.vals + static_cast<std::ptrdiff_t>(lt.i1) * n_d);
  return v0 + lt.w * (v1 - v0);
}

struct VecIntHash {
  std::size_t operator()(const std::vector<int>& v) const noexcept {
    std::size_t h = 1469598103934665603ULL;
    for (int x : v) {
      h ^= static_cast<std::size_t>(static_cast<std::uint32_t>(x));
      h *= 1099511628211ULL;
    }
    return h;
  }
};

}  // namespace detail

// Pack validated groups into a single flat double buffer suitable for CPU
// sm_row_fn/sm_points_fn and OpenCL GPU kernels.
inline std::vector<double> pack(const TableSpec& spec, const std::vector<GroupData>& groups) {
  if (groups.empty())
    fail("sm_table: table must contain at least one group.");
  if (spec.t_method != kLinear && spec.t_method != kConstant)
    fail("sm_table: invalid t interpolation method.");
  if (spec.d_method != kLinear && spec.d_method != kConstant)
    fail("sm_table: invalid d interpolation method.");
  if (spec.t_continuity != kRight && spec.t_continuity != kLeft)
    fail("sm_table: invalid t continuity.");
  if (spec.d_continuity != kRight && spec.d_continuity != kLeft)
    fail("sm_table: invalid d continuity.");
  if (spec.t_extrap < kClamp || spec.t_extrap > kError)
    fail("sm_table: invalid t extrapolation rule.");
  if (spec.d_extrap < kClamp || spec.d_extrap > kError)
    fail("sm_table: invalid d extrapolation rule.");
  if (spec.has_missing_val && !std::isfinite(spec.missing_val))
    fail("sm_table: `missing_group` numeric fallback must be finite.");

  const int n_groups = static_cast<int>(groups.size());
  std::size_t total =
      static_cast<std::size_t>(kHeaderLen) + static_cast<std::size_t>(n_groups) * kGroupMetaLen;

  for (int g = 0; g < n_groups; ++g) {
    const GroupData& gd = groups[static_cast<std::size_t>(g)];
    if (spec.has_t)
      detail::validate_knots(gd.t_knots, "t", g);
    if (spec.has_d)
      detail::validate_knots(gd.d_knots, "d", g);
    const std::size_t nt = spec.has_t ? gd.t_knots.size() : 1u;
    const std::size_t nd = spec.has_d ? gd.d_knots.size() : 1u;
    const std::size_t expected = nt * nd;
    if (gd.values.size() != expected) {
      fail("sm_table: group %d expected %llu values for %llu x %llu grid, got %llu.", g + 1,
           static_cast<unsigned long long>(expected), static_cast<unsigned long long>(nt),
           static_cast<unsigned long long>(nd), static_cast<unsigned long long>(gd.values.size()));
    }
    for (double v : gd.values) {
      if (!std::isfinite(v))
        fail("sm_table: group %d contains non-finite values.", g + 1);
    }
    total += (spec.has_t ? nt : 0u) + (spec.has_d ? nd : 0u) + expected;
  }

  std::vector<double> par(total, 0.0);
  const int x_group_col = spec.has_by ? 0 : -1;
  const int x_toff_col = spec.has_t_offset ? (spec.has_by ? 1 : 0) : -1;

  par[kMagicAt] = kTableMagic;
  par[kVersionAt] = kTableVersion;
  par[kGroupCountAt] = static_cast<double>(n_groups);
  par[kHasTAt] = spec.has_t ? 1.0 : 0.0;
  par[kHasDAt] = spec.has_d ? 1.0 : 0.0;
  par[kHasTOffsetAt] = spec.has_t_offset ? 1.0 : 0.0;
  par[kGroupColumnAt] = static_cast<double>(x_group_col);
  par[kTOffsetColumnAt] = static_cast<double>(x_toff_col);
  par[kTMethodAt] = static_cast<double>(spec.t_method);
  par[kDMethodAt] = static_cast<double>(spec.d_method);
  par[kTContinuityAt] = static_cast<double>(spec.t_continuity);
  par[kDContinuityAt] = static_cast<double>(spec.d_continuity);
  par[kTExtrapolateAt] = static_cast<double>(spec.t_extrap);
  par[kDExtrapolateAt] = static_cast<double>(spec.d_extrap);
  par[kHasMissingAt] = spec.has_missing_val ? 1.0 : 0.0;
  par[kMissingValueAt] = spec.has_missing_val ? spec.missing_val : 0.0;
  par[kLengthAt] = static_cast<double>(total);

  std::size_t cursor =
      static_cast<std::size_t>(kHeaderLen) + static_cast<std::size_t>(n_groups) * kGroupMetaLen;
  for (int g = 0; g < n_groups; ++g) {
    const GroupData& gd = groups[static_cast<std::size_t>(g)];
    const std::size_t nt = spec.has_t ? gd.t_knots.size() : 1u;
    const std::size_t nd = spec.has_d ? gd.d_knots.size() : 1u;
    double t_step = 0.0;
    double t_inv = 0.0;
    double d_step = 0.0;
    double d_inv = 0.0;
    const bool t_reg = spec.has_t && detail::detect_regular(gd.t_knots, t_step, t_inv);
    const bool d_reg = spec.has_d && detail::detect_regular(gd.d_knots, d_step, d_inv);

    const std::size_t t_off = spec.has_t ? cursor : 0u;
    if (spec.has_t) {
      std::copy(gd.t_knots.begin(), gd.t_knots.end(),
                par.begin() + static_cast<std::ptrdiff_t>(cursor));
      cursor += nt;
    }
    const std::size_t d_off = spec.has_d ? cursor : 0u;
    if (spec.has_d) {
      std::copy(gd.d_knots.begin(), gd.d_knots.end(),
                par.begin() + static_cast<std::ptrdiff_t>(cursor));
      cursor += nd;
    }
    const std::size_t v_off = cursor;
    std::copy(gd.values.begin(), gd.values.end(),
              par.begin() + static_cast<std::ptrdiff_t>(cursor));
    cursor += gd.values.size();

    double* meta = par.data() + kHeaderLen + static_cast<std::ptrdiff_t>(g) * kGroupMetaLen;
    meta[kTCountAt] = static_cast<double>(nt);
    meta[kDCountAt] = static_cast<double>(nd);
    meta[kTKnotsAt] = static_cast<double>(t_off);
    meta[kDKnotsAt] = static_cast<double>(d_off);
    meta[kValuesAt] = static_cast<double>(v_off);
    meta[kTRegularAt] = t_reg ? 1.0 : 0.0;
    meta[kTStepAt] = t_step;
    meta[kTInverseStepAt] = t_inv;
    meta[kDRegularAt] = d_reg ? 1.0 : 0.0;
    meta[kDInverseStepAt] = d_inv;
  }
  return par;
}

// Standard sm_row_fn evaluator: evaluates n durations d[0..n) at clock time t
// for one individual with covariates x and packed table par.
inline void table_row(double t, const double* d, int n, const double* x, const double* par,
                      double* out) {
  if (n <= 0)
    return;
  int g = 0;
  double fill = 0.0;
  if (!detail::select_group(par, x, g, fill)) {
    std::fill_n(out, n, fill);
    return;
  }
  const bool has_t = par[kHasTAt] != 0.0;
  const bool has_d = par[kHasDAt] != 0.0;
  const int x_toff_col = static_cast<int>(par[kTOffsetColumnAt]);
  const double t_q = (x_toff_col >= 0) ? (t + x[x_toff_col]) : t;
  const detail::TableGroup tg = detail::table_group(par, g);

  if (!has_d) {
    double val = tg.vals[0];
    if (has_t) {
      int hint_t = 0;
      const detail::AxisLocate lt = tg.t.locate(t_q, hint_t);
      val = (lt.status == detail::kStatusOk) ? detail::located_value(lt, tg.vals)
                                             : detail::unlocated_value(lt);
    }
    std::fill_n(out, n, val);
    return;
  }

  if (!has_t) {
    tg.d.row(d, n, tg.vals, out);
    return;
  }

  int hint_t = 0;
  const detail::AxisLocate lt = tg.t.locate(t_q, hint_t);
  if (lt.status != detail::kStatusOk) {
    std::fill_n(out, n, detail::unlocated_value(lt));
    return;
  }
  const double* row0 = tg.vals + static_cast<std::ptrdiff_t>(lt.i0) * tg.d.n;
  if (lt.i0 == lt.i1) {
    tg.d.row(d, n, row0, out);
  } else {
    const double* row1 = tg.vals + static_cast<std::ptrdiff_t>(lt.i1) * tg.d.n;
    tg.d.blend(d, n, row0, row1, lt.w, out);
  }
}

// Standard sm_points_fn evaluator: evaluates n points (t[i], d[i]) for one
// individual with monotone cursor tracking along both t and d.
inline void table_points(const double* t, const double* d, int n, const double* x,
                         const double* par, double* out) {
  if (n <= 0)
    return;
  int g = 0;
  double fill = 0.0;
  if (!detail::select_group(par, x, g, fill)) {
    std::fill_n(out, n, fill);
    return;
  }
  const bool has_t = par[kHasTAt] != 0.0;
  const bool has_d = par[kHasDAt] != 0.0;
  const int x_toff_col = static_cast<int>(par[kTOffsetColumnAt]);
  const double t_off = (x_toff_col >= 0) ? x[x_toff_col] : 0.0;
  const detail::TableGroup tg = detail::table_group(par, g);

  // Fast 1D t-only path with zero offset: reuse specialized loop directly.
  if (has_t && !has_d && t_off == 0.0) {
    tg.t.row(t, n, tg.vals, out);
    return;
  }

  // Fast 1D d-only path.
  if (!has_t && has_d) {
    tg.d.row(d, n, tg.vals, out);
    return;
  }

  int hint_t = 0;
  int hint_d = 0;
  for (int i = 0; i < n; ++i) {
    out[i] = detail::eval_point(tg, has_t, has_d, t[i] + t_off, d[i], hint_t, hint_d);
  }
}

// Evaluate n independent rows (group_id[i], t_val[i], d_val[i], t_off[i])
// directly in parallel (for R predict() and C++ direct callers).
inline void eval_direct(const double* par, std::size_t par_len, const int* group_id,
                        const double* t_val, const double* d_val, const double* t_off,
                        std::size_t n_pts, int threads, double* out) {
  if (!is_packed_table(par, par_len))
    fail("internal: invalid packed sm_table buffer");
  if (n_pts == 0)
    return;
  const int n_groups = static_cast<int>(par[kGroupCountAt]);
  const bool has_missing_val = par[kHasMissingAt] != 0.0;
  const double missing_val = par[kMissingValueAt];
  const bool has_t = par[kHasTAt] != 0.0;
  const bool has_d = par[kHasDAt] != 0.0;
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

  const int team =
      (threads > 1 && n_pts >= 4096u) ? std::min(threads, static_cast<int>(n_pts / 2048u)) : 1;

  auto run_range = [&](std::size_t beg, std::size_t end) {
    int hint_t = 0;
    int hint_d = 0;
    int last_g = -2;
    detail::TableGroup tg{};
    for (std::size_t i = beg; i < end; ++i) {
      const int g = (group_id != nullptr) ? group_id[i] : 0;
      if (g < 0 || g >= n_groups) {
        out[i] = has_missing_val ? missing_val : kNaN;
        continue;
      }
      if (g != last_g) {
        hint_t = 0;
        hint_d = 0;
        last_g = g;
        tg = detail::table_group(par, g);
      }
      const double tv = (t_val != nullptr ? t_val[i] : 0.0) + (t_off != nullptr ? t_off[i] : 0.0);
      const double dv = (d_val != nullptr ? d_val[i] : 0.0);
      out[i] = detail::eval_point(tg, has_t, has_d, tv, dv, hint_t, hint_d);
    }
  };

  smkov::threading::for_static(team, n_pts,
                               [&](int, std::size_t beg, std::size_t end) { run_range(beg, end); });
}

// Tabulate a grouped table (no t_offset, nx == 1 with x[b] = group_id) by
// computing each distinct group present in the batch ONCE and scattering rows
// to individuals in parallel.
inline void tabulate_grouped(const smkov::table::TableCoord& t, const smkov::table::TableCoord& d,
                             const double* group_x, int nb, const double* par, std::size_t par_len,
                             int nn, int nk, int threads, double* out, const int* k_map = nullptr,
                             int nk_out = 0) {
  if (!is_packed_table(par, par_len))
    fail("internal: invalid packed sm_table buffer");
  if (nb < 1 || nn < 1 || nk < 1)
    fail("internal: invalid grouped table dimensions");
  const int n_groups = static_cast<int>(par[kGroupCountAt]);
  const int nk_eff = (k_map != nullptr) ? nk_out : nk;
  const double cells_out =
      static_cast<double>(nb) * static_cast<double>(nn) * static_cast<double>(nk_eff);
  if (cells_out > smkov::table::kMaxTableCells) {
    fail("A table of %.0f values is too large; use a smaller `batch_size`.", cells_out);
  }
  const std::size_t row_len = static_cast<std::size_t>(nn) * static_cast<std::size_t>(nk_eff);

  // Deduplicate group ids present in this batch (separating out-of-range
  // missing sentinel at slot n_groups from NaN at slot n_groups + 1).
  std::vector<int> group_to_slot(static_cast<std::size_t>(n_groups) + 2u, -1);
  std::vector<double> unique_x;
  std::vector<int> b_slot(static_cast<std::size_t>(nb), 0);
  unique_x.reserve(static_cast<std::size_t>(std::min(nb, n_groups + 2)));

  const double n_groups_d = par[kGroupCountAt];
  for (int b = 0; b < nb; ++b) {
    const double raw = group_x[b];
    int key = detail::resolve_group_index(raw, n_groups_d);
    if (__builtin_expect(key < 0, 0))
      key = std::isnan(raw) ? (n_groups + 1) : n_groups;
    int slot = group_to_slot[static_cast<std::size_t>(key)];
    if (slot < 0) {
      slot = static_cast<int>(unique_x.size());
      group_to_slot[static_cast<std::size_t>(key)] = slot;
      if (key < n_groups) {
        unique_x.push_back(static_cast<double>(key));
      } else if (key == n_groups) {
        unique_x.push_back(-1.0);
      } else {
        unique_x.push_back(std::numeric_limits<double>::quiet_NaN());
      }
    }
    b_slot[static_cast<std::size_t>(b)] = slot;
  }

  const int n_unique = static_cast<int>(unique_x.size());
  if (n_unique >= nb || t.sb != 0.0 || d.sb != 0.0) {
    smkov::table::tabulate_rows(&table_row, &table_points, t, d, group_x,
                                static_cast<std::size_t>(nb), 1, par, par_len, nb, nn, nk, threads,
                                out, k_map, nk_out);
    return;
  }

  std::vector<double> unique_out(static_cast<std::size_t>(n_unique) * row_len);
  smkov::table::tabulate_rows(&table_row, &table_points, t, d, unique_x.data(), unique_x.size(), 1,
                              par, par_len, n_unique, nn, nk, threads, unique_out.data(), k_map,
                              nk_out);

  const std::size_t row_bytes = row_len * sizeof(double);
  const std::size_t total_elems = static_cast<std::size_t>(nb) * row_len;
  const int team = (threads > 1 && total_elems >= 16384u) ? std::min(threads, nb) : 1;
  smkov::threading::for_static(team, nb, [&](int, int b_beg, int b_end) {
    for (int b = b_beg; b < b_end; ++b) {
      const int slot = b_slot[static_cast<std::size_t>(b)];
      std::memcpy(out + static_cast<std::size_t>(b) * row_len,
                  unique_out.data() + static_cast<std::size_t>(slot) * row_len, row_bytes);
    }
  });
}

// Fast multi-column tuple matcher: maps each individual's integer column codes
// (0-based; negative means unmatched) to a 0-based group id (-1 if not found).
// Uses a flat O(1) LUT when the Cartesian product of cardinalities is small,
// otherwise a C++ hash map.
inline void match_group_tuples(const int* const* query_cols, int n_cols, int n_rows,
                               const int* const* key_cols, int n_groups, const int* cardinalities,
                               int* out_groups) {
  if (n_rows <= 0)
    return;
  if (n_cols <= 0 || n_groups <= 0) {
    std::fill_n(out_groups, n_rows, -1);
    return;
  }
  std::uint64_t prod = 1;
  bool use_lut = true;
  for (int c = 0; c < n_cols; ++c) {
    if (cardinalities[c] <= 0 || prod > 65536u / static_cast<std::uint64_t>(cardinalities[c])) {
      use_lut = false;
      break;
    }
    prod *= static_cast<std::uint64_t>(cardinalities[c]);
  }

  if (use_lut) {
    std::vector<int> strides(static_cast<std::size_t>(n_cols), 1);
    for (int c = n_cols - 2; c >= 0; --c) {
      strides[static_cast<std::size_t>(c)] =
          strides[static_cast<std::size_t>(c + 1)] * cardinalities[c + 1];
    }
    std::vector<int> lut(static_cast<std::size_t>(prod), -1);
    for (int g = 0; g < n_groups; ++g) {
      std::size_t idx = 0;
      for (int c = 0; c < n_cols; ++c) {
        idx += static_cast<std::size_t>(key_cols[c][g]) *
               static_cast<std::size_t>(strides[static_cast<std::size_t>(c)]);
      }
      lut[idx] = g;
    }
    for (int i = 0; i < n_rows; ++i) {
      std::size_t idx = 0;
      bool valid = true;
      for (int c = 0; c < n_cols; ++c) {
        const int v = query_cols[c][i];
        if (v < 0 || v >= cardinalities[c]) {
          valid = false;
          break;
        }
        idx += static_cast<std::size_t>(v) *
               static_cast<std::size_t>(strides[static_cast<std::size_t>(c)]);
      }
      out_groups[i] = valid ? lut[idx] : -1;
    }
    return;
  }

  std::unordered_map<std::vector<int>, int, detail::VecIntHash> map;
  map.reserve(static_cast<std::size_t>(n_groups) * 2u);
  std::vector<int> key(static_cast<std::size_t>(n_cols));
  for (int g = 0; g < n_groups; ++g) {
    for (int c = 0; c < n_cols; ++c)
      key[static_cast<std::size_t>(c)] = key_cols[c][g];
    map.emplace(key, g);
  }
  for (int i = 0; i < n_rows; ++i) {
    bool valid = true;
    for (int c = 0; c < n_cols; ++c) {
      const int v = query_cols[c][i];
      if (v < 0) {
        valid = false;
        break;
      }
      key[static_cast<std::size_t>(c)] = v;
    }
    if (!valid) {
      out_groups[i] = -1;
      continue;
    }
    const auto it = map.find(key);
    out_groups[i] = (it != map.end()) ? it->second : -1;
  }
}

// Validate, sort, and pack grouped rows directly from raw (t, d, values)
// columns and pre-grouped row slices [starts[g], ends[g]) into `row_order`,
// avoiding per-group host-language loops and intermediate group lists.
inline std::vector<double> pack_grouped_rows(const TableSpec& spec, int n_rows,
                                             const int* row_order, const int* group_starts,
                                             const int* group_ends, int n_groups,
                                             const double* t_vals, const double* d_vals,
                                             const double* vals,
                                             const std::vector<std::string>& group_labels) {
  if (n_rows < 1 || n_groups < 1) {
    fail("sm_table(): table must contain at least one row and one group.");
  }
  if (row_order == nullptr || group_starts == nullptr || group_ends == nullptr || vals == nullptr) {
    fail("internal: missing table row arrays");
  }
  if ((spec.has_t && t_vals == nullptr) || (spec.has_d && d_vals == nullptr)) {
    fail("internal: missing table axis arrays");
  }
  if (static_cast<int>(group_labels.size()) != n_groups) {
    fail("internal: group label count mismatch");
  }
  std::vector<GroupData> groups(static_cast<std::size_t>(n_groups));
  std::vector<int> idx;
  for (int g = 0; g < n_groups; ++g) {
    const int beg = group_starts[g];
    const int end = group_ends[g];
    if (beg < 0 || end <= beg || end > n_rows) {
      fail("internal: invalid table group slice");
    }
    const int count = end - beg;
    const std::string& glabel = group_labels[static_cast<std::size_t>(g)];
    idx.resize(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
      const int r = row_order[beg + i];
      if (r < 0 || r >= n_rows) {
        fail("internal: table row index out of range");
      }
      idx[static_cast<std::size_t>(i)] = r;
    }
    GroupData& dst = groups[static_cast<std::size_t>(g)];
    if (!spec.has_t && !spec.has_d) {
      if (count != 1) {
        fail("sm_table(): %s has %d rows but neither `t` nor `d` is set.", glabel.c_str(), count);
      }
      dst.values.push_back(vals[idx[0]]);
      continue;
    }
    if (spec.has_t != spec.has_d) {
      const double* axis = spec.has_t ? t_vals : d_vals;
      std::vector<double>& knots = spec.has_t ? dst.t_knots : dst.d_knots;
      std::sort(idx.begin(), idx.end(), [axis](int a, int b) { return axis[a] < axis[b]; });
      knots.reserve(idx.size());
      dst.values.reserve(idx.size());
      for (int r : idx) {
        if (!knots.empty() && axis[r] == knots.back()) {
          fail("sm_table(): %s contains duplicate `%s` knots.", glabel.c_str(),
               spec.has_t ? "t" : "d");
        }
        knots.push_back(axis[r]);
        dst.values.push_back(vals[r]);
      }
      continue;
    }
    // 2D rectangular (t, d) grid sorted by (t, d) with d fastest.
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
      if (t_vals[a] != t_vals[b]) {
        return t_vals[a] < t_vals[b];
      }
      return d_vals[a] < d_vals[b];
    });
    dst.t_knots.reserve(static_cast<std::size_t>(count));
    dst.d_knots.reserve(static_cast<std::size_t>(count));
    for (int r : idx) {
      const double tv = t_vals[r];
      if (dst.t_knots.empty() || tv != dst.t_knots.back()) {
        dst.t_knots.push_back(tv);
      }
      dst.d_knots.push_back(d_vals[r]);
    }
    std::sort(dst.d_knots.begin(), dst.d_knots.end());
    dst.d_knots.erase(std::unique(dst.d_knots.begin(), dst.d_knots.end()), dst.d_knots.end());
    const std::size_t nt = dst.t_knots.size();
    const std::size_t nd = dst.d_knots.size();
    if (static_cast<std::size_t>(count) != nt * nd) {
      fail(
          "sm_table(): %s must form a complete rectangular (t, d) grid (%.0f x %.0f = %.0f rows, "
          "got %d).",
          glabel.c_str(), static_cast<double>(nt), static_cast<double>(nd),
          static_cast<double>(nt * nd), count);
    }
    dst.values.resize(static_cast<std::size_t>(count));
    for (std::size_t it = 0; it < nt; ++it) {
      const double expected_t = dst.t_knots[it];
      for (std::size_t id = 0; id < nd; ++id) {
        const int r = idx[it * nd + id];
        if (t_vals[r] != expected_t || d_vals[r] != dst.d_knots[id]) {
          fail(
              "sm_table(): %s has duplicate or missing (t, d) cells; each group must be a "
              "complete rectangular grid.",
              glabel.c_str());
        }
        dst.values[it * nd + id] = vals[r];
      }
    }
  }
  return pack(spec, groups);
}

}  // namespace interp_table
}  // namespace smkov

#endif  // SMKOV_TABLE_TABLE_H
