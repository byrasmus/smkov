#ifndef SMKOV_VIEW_FRAME_H
#define SMKOV_VIEW_FRAME_H

// A view as one long table (a data frame in R): key columns, then one value
// column per leaf of the view.
//
// A streamed view has a row per individual and recording interval, the
// intervals of an individual together and in time order, and the keys `id`,
// `from` and `to`. A cumulated view has a row per individual and the key
// `id`. Rows run in the column-major order of a leaf (interval x individual
// when streamed), so each leaf's buffer is a value column as it is and only
// the keys are written.

#include <smkov/base/error.h>
#include <smkov/base/parallel.h>
#include <smkov/model/plan.h>

#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace smkov {
namespace view_frame {

// The key columns of a streamed view, in order; a cumulated view has only
// the first.
inline constexpr const char* kKeyNames[] = {"id", "from", "to"};
inline constexpr int kStreamedKeys = 3;
inline constexpr int kCumulatedKeys = 1;

// Contiguous half-open interval index range [begin, end) into `times`.
struct IntervalWindow {
  std::size_t begin = 0;
  std::size_t end = 0;

  std::size_t count() const {
    return end - begin;
  }
};

namespace detail {

inline double infer_scale(const double* times, std::size_t time_count, double steps_per_unit) {
  if (steps_per_unit > 0.0)
    return steps_per_unit;
  if (times != nullptr && time_count > 1 && times[1] > times[0])
    return 1.0 / (times[1] - times[0]);
  return 1.0;
}

inline double in_steps(double x, double scale) {
  const double steps = x * scale;
  const double whole = std::nearbyint(steps);
  return std::fabs(steps - whole) <= plan::detail::snap_tolerance() ? whole : steps;
}

inline void check_bounds(bool has_from, double from_val, bool has_to, double to_val, double scale) {
  if (has_from && (!std::isfinite(from_val) || from_val < 0.0))
    fail("`from` must be a single finite non-negative number.");
  if (has_to && (!std::isfinite(to_val) || to_val < 0.0))
    fail("`to` must be a single finite non-negative number.");
  if (has_from && has_to) {
    const double fs = in_steps(from_val, scale);
    const double ts = in_steps(to_val, scale);
    if (fs > ts + plan::detail::snap_tolerance())
      fail("`from` (%g) must be less than or equal to `to` (%g).", from_val, to_val);
  }
}

inline void check_individuals(const std::size_t* sel, std::size_t sel_count,
                              std::size_t total_individuals) {
  for (std::size_t i = 0; i < sel_count; ++i) {
    if (sel[i] >= total_individuals)
      fail("internal: a view frame individual is out of range");
  }
}

inline constexpr const char* kRowLimit =
    "A view frame has more rows than a column can hold; select fewer rows.";

}  // namespace detail

// Whether `name` is a key column of a view frame, streamed or cumulated.
inline bool is_key(const std::string& name, bool terminal) {
  const int keys = terminal ? kCumulatedKeys : kStreamedKeys;
  for (int k = 0; k < keys; ++k) {
    if (name == kKeyNames[k])
      return true;
  }
  return false;
}

// Select the contiguous range of recording intervals [times[r], times[r+1]]
// satisfying (times[r] >= from) and (times[r+1] <= to) in grid steps.
inline IntervalWindow select_intervals(const double* times, std::size_t time_count, bool has_from,
                                       double from_val, bool has_to, double to_val,
                                       double steps_per_unit = 0.0) {
  if (times == nullptr || time_count < 2)
    fail("internal: selecting intervals needs at least two recording times");
  const double scale = detail::infer_scale(times, time_count, steps_per_unit);
  detail::check_bounds(has_from, from_val, has_to, to_val, scale);
  const std::size_t intervals = time_count - 1;
  const double tol = plan::detail::snap_tolerance();
  std::size_t begin = 0;
  std::size_t end = intervals;
  if (has_from) {
    const double fs = detail::in_steps(from_val, scale) - tol;
    while (begin < intervals && detail::in_steps(times[begin], scale) < fs)
      ++begin;
  }
  if (has_to) {
    const double ts = detail::in_steps(to_val, scale) + tol;
    while (end > begin && detail::in_steps(times[end], scale) > ts)
      --end;
  }
  return IntervalWindow{begin, end};
}

// Whether a cumulated row covering [row_from, row_to] lies inside [from, to].
inline bool matches_window(double row_from, double row_to, bool has_from, double from_val,
                           bool has_to, double to_val, double scale) {
  const double tol = plan::detail::snap_tolerance();
  if (has_from && detail::in_steps(row_from, scale) < detail::in_steps(from_val, scale) - tol)
    return false;
  if (has_to && detail::in_steps(row_to, scale) > detail::in_steps(to_val, scale) + tol)
    return false;
  return true;
}

// The rows of a streamed view: `intervals` x `individuals`, checked against
// `max_rows` (the longest column the caller can hold).
inline std::size_t streamed_rows(int intervals, int individuals, std::size_t max_rows) {
  if (intervals < 1 || individuals < 0)
    fail("internal: a streamed view frame needs intervals >= 1 and individuals >= 0");
  const std::size_t r = static_cast<std::size_t>(intervals);
  const std::size_t b = static_cast<std::size_t>(individuals);
  if (b != 0 && r > max_rows / b) {
    fail("A view frame of %d intervals and %d individuals has more rows than a column can hold.",
         intervals, individuals);
  }
  return r * b;
}

// Row count for a selected interval window and individual subset.
inline std::size_t selected_streamed_rows(std::size_t interval_count, std::size_t individual_count,
                                          std::size_t max_rows) {
  return smkov::detail::checked_size_product(interval_count, individual_count, max_rows,
                                             detail::kRowLimit);
}

// Write the keys of a streamed view: `write_id(row, individual)` for each
// row (individuals counted from 0), and the interval of each row as
// [from, to) of `times`, which holds the `intervals + 1` recording times.
// `from` and `to` each hold streamed_rows() values.
template <class WriteId>
inline void fill_streamed_keys(int intervals, int individuals, const double* times,
                               WriteId&& write_id, double* from, double* to) {
  if (times == nullptr || from == nullptr || to == nullptr)
    fail("internal: view frame keys need times, from and to");
  const std::size_t r_count = static_cast<std::size_t>(intervals);
  std::size_t row = 0;
  for (int b = 0; b < individuals; ++b) {
    std::memcpy(from + row, times, r_count * sizeof(double));
    std::memcpy(to + row, times + 1, r_count * sizeof(double));
    for (std::size_t r = 0; r < r_count; ++r, ++row)
      write_id(row, b);
  }
}

// Write keys for a selected interval window and individual subset (empty = all).
template <class WriteId>
inline void fill_selected_streamed_keys(IntervalWindow win, const double* times,
                                        std::size_t total_individuals, const std::size_t* ind_sel,
                                        std::size_t ind_sel_count, WriteId&& write_id, double* from,
                                        double* to) {
  if (times == nullptr)
    fail("internal: view frame keys need times");
  detail::check_individuals(ind_sel, ind_sel_count, total_individuals);
  const std::size_t r_count = win.count();
  const bool all_b = ind_sel_count == 0;
  const std::size_t n_b = all_b ? total_individuals : ind_sel_count;
  if (r_count == 0 || n_b == 0)
    return;
  if (from == nullptr || to == nullptr)
    fail("internal: view frame keys need from and to buffers");
  std::size_t row = 0;
  for (std::size_t ib = 0; ib < n_b; ++ib) {
    const std::size_t b = all_b ? ib : ind_sel[ib];
    std::memcpy(from + row, times + win.begin, r_count * sizeof(double));
    std::memcpy(to + row, times + win.begin + 1, r_count * sizeof(double));
    for (std::size_t r = 0; r < r_count; ++r, ++row)
      write_id(row, b);
  }
}

// Copy a selected slice of a column-major [total_intervals, total_individuals] leaf.
inline void copy_selected_streamed_leaf(const double* src, std::size_t total_intervals,
                                        IntervalWindow win, std::size_t total_individuals,
                                        const std::size_t* ind_sel, std::size_t ind_sel_count,
                                        double* dst, int threads = threading::max_threads()) {
  detail::check_individuals(ind_sel, ind_sel_count, total_individuals);
  const std::size_t r_count = win.count();
  const bool all_b = ind_sel_count == 0;
  const std::size_t n_b = all_b ? total_individuals : ind_sel_count;
  if (r_count == 0 || n_b == 0)
    return;
  if (src == nullptr || dst == nullptr)
    fail("internal: copying a streamed leaf needs source and destination buffers");
  const int team = threading::memory_team(threads, n_b * r_count);
  threading::for_static(team, n_b, [&](int, std::size_t b_beg, std::size_t b_end) {
    for (std::size_t ib = b_beg; ib < b_end; ++ib) {
      const std::size_t b = all_b ? ib : ind_sel[ib];
      std::memcpy(dst + ib * r_count, src + win.begin + total_intervals * b,
                  r_count * sizeof(double));
    }
  });
}

// Copy selected entries of a cumulated length-`total_individuals` leaf.
inline void copy_selected_cumulated_leaf(const double* src, std::size_t total_individuals,
                                         const std::size_t* ind_sel, std::size_t ind_sel_count,
                                         double* dst, int threads = threading::max_threads()) {
  detail::check_individuals(ind_sel, ind_sel_count, total_individuals);
  if (ind_sel_count == 0)
    return;
  if (src == nullptr || dst == nullptr)
    fail("internal: copying a cumulated leaf needs source and destination buffers");
  const int team = threading::memory_team(threads, ind_sel_count);
  threading::for_static(team, ind_sel_count, [&](int, std::size_t beg, std::size_t end) {
    for (std::size_t ib = beg; ib < end; ++ib)
      dst[ib] = src[ind_sel[ib]];
  });
}

// Parameters for extracting a long cashflow table across one or more leaves.
struct CashflowSelection {
  const double* times = nullptr;  // length `intervals + 1`
  std::size_t time_count = 0;
  const double* horizons = nullptr;  // length 1 or `individuals`
  std::size_t horizon_count = 0;
  std::size_t individuals = 0;
  const double* weights = nullptr;  // optional: nullptr, length 1, or `individuals`
  std::size_t weight_count = 0;
  bool portfolio = false;
  bool has_from = false;
  double from_val = 0.0;
  bool has_to = false;
  double to_val = 0.0;
  double steps_per_unit = 0.0;
  std::vector<std::size_t> individuals_sel;  // 0-based, empty = all
};

inline double selected_max_horizon(const CashflowSelection& sel) {
  if (sel.horizon_count == 1)
    return sel.horizons[0];
  const bool all_b = sel.individuals_sel.empty();
  const std::size_t n_b = all_b ? sel.individuals : sel.individuals_sel.size();
  double mx = 0.0;
  for (std::size_t ib = 0; ib < n_b; ++ib) {
    const double h = sel.horizons[all_b ? ib : sel.individuals_sel[ib]];
    if (h > mx)
      mx = h;
  }
  return mx;
}

// Number of rows contributed by one leaf (streamed or cumulated).
inline std::size_t cashflow_leaf_rows(const CashflowSelection& sel, bool streamed,
                                      IntervalWindow win, double scale, std::size_t max_rows) {
  const bool all_b = sel.individuals_sel.empty();
  const std::size_t n_b = all_b ? sel.individuals : sel.individuals_sel.size();
  if (streamed) {
    return sel.portfolio
               ? win.count()
               : smkov::detail::checked_size_product(win.count(), n_b, max_rows, detail::kRowLimit);
  }
  if (sel.portfolio) {
    if (n_b == 0)
      return 0;
    const double h = selected_max_horizon(sel);
    return matches_window(sel.times[0], h, sel.has_from, sel.from_val, sel.has_to, sel.to_val,
                          scale)
               ? 1
               : 0;
  }
  std::size_t rows = 0;
  for (std::size_t ib = 0; ib < n_b; ++ib) {
    const std::size_t b = all_b ? ib : sel.individuals_sel[ib];
    const double h = sel.horizons[sel.horizon_count == 1 ? 0 : b];
    if (matches_window(sel.times[0], h, sel.has_from, sel.from_val, sel.has_to, sel.to_val, scale))
      ++rows;
  }
  return rows;
}

// Fill rows for one cashflow leaf starting at `offset`, returning the next offset.
// `write_meta(row, b)` writes view, component, and (when !portfolio) id.
template <class WriteMeta>
inline std::size_t fill_cashflow_leaf(const CashflowSelection& sel, const double* src,
                                      bool streamed, IntervalWindow win, double scale,
                                      std::size_t offset, double* from_out, double* to_out,
                                      double* value_out, WriteMeta&& write_meta) {
  const bool all_b = sel.individuals_sel.empty();
  const std::size_t n_b = all_b ? sel.individuals : sel.individuals_sel.size();
  const bool scalar_w = sel.weights != nullptr && sel.weight_count == 1;
  const bool per_ind_w = sel.weights != nullptr && sel.weight_count > 1;
  const double w0 = scalar_w ? sel.weights[0] : 1.0;
  const std::size_t total_intervals = sel.time_count - 1;
  if (streamed) {
    const std::size_t r_count = win.count();
    if (r_count == 0)
      return offset;
    if (sel.portfolio) {
      std::memcpy(from_out + offset, sel.times + win.begin, r_count * sizeof(double));
      std::memcpy(to_out + offset, sel.times + win.begin + 1, r_count * sizeof(double));
      double* dst = value_out + offset;
      for (std::size_t r = 0; r < r_count; ++r) {
        dst[r] = 0.0;
        write_meta(offset + r, 0);
      }
      for (std::size_t ib = 0; ib < n_b; ++ib) {
        const std::size_t b = all_b ? ib : sel.individuals_sel[ib];
        const double* col = src + win.begin + total_intervals * b;
        if (per_ind_w) {
          const double wb = sel.weights[b];
          for (std::size_t r = 0; r < r_count; ++r)
            dst[r] += wb * col[r];
        } else {
          for (std::size_t r = 0; r < r_count; ++r)
            dst[r] += col[r];
        }
      }
      if (scalar_w) {
        for (std::size_t r = 0; r < r_count; ++r)
          dst[r] *= w0;
      }
      return offset + r_count;
    }
    std::size_t row = offset;
    for (std::size_t ib = 0; ib < n_b; ++ib) {
      const std::size_t b = all_b ? ib : sel.individuals_sel[ib];
      const double* col = src + win.begin + total_intervals * b;
      std::memcpy(from_out + row, sel.times + win.begin, r_count * sizeof(double));
      std::memcpy(to_out + row, sel.times + win.begin + 1, r_count * sizeof(double));
      if (sel.weights == nullptr) {
        std::memcpy(value_out + row, col, r_count * sizeof(double));
      } else {
        const double w = scalar_w ? w0 : sel.weights[b];
        for (std::size_t r = 0; r < r_count; ++r)
          value_out[row + r] = col[r] * w;
      }
      for (std::size_t r = 0; r < r_count; ++r, ++row)
        write_meta(row, b);
    }
    return row;
  }
  if (sel.portfolio) {
    if (n_b == 0)
      return offset;
    const double h = selected_max_horizon(sel);
    if (!matches_window(sel.times[0], h, sel.has_from, sel.from_val, sel.has_to, sel.to_val, scale))
      return offset;
    double acc = 0.0;
    for (std::size_t ib = 0; ib < n_b; ++ib) {
      const std::size_t b = all_b ? ib : sel.individuals_sel[ib];
      acc += per_ind_w ? sel.weights[b] * src[b] : src[b];
    }
    if (scalar_w)
      acc *= w0;
    from_out[offset] = sel.times[0];
    to_out[offset] = h;
    value_out[offset] = acc;
    write_meta(offset, 0);
    return offset + 1;
  }
  std::size_t row = offset;
  for (std::size_t ib = 0; ib < n_b; ++ib) {
    const std::size_t b = all_b ? ib : sel.individuals_sel[ib];
    const double h = sel.horizons[sel.horizon_count == 1 ? 0 : b];
    if (!matches_window(sel.times[0], h, sel.has_from, sel.from_val, sel.has_to, sel.to_val, scale))
      continue;
    from_out[row] = sel.times[0];
    to_out[row] = h;
    value_out[row] = sel.weights == nullptr ? src[b] : src[b] * (scalar_w ? w0 : sel.weights[b]);
    write_meta(row, b);
    ++row;
  }
  return row;
}

}  // namespace view_frame
}  // namespace smkov

#endif  // SMKOV_VIEW_FRAME_H
