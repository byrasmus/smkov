#ifndef SMKOV_TABLE_VALIDATION_H
#define SMKOV_TABLE_VALIDATION_H

#include <smkov/base/error.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace smkov::table {

constexpr std::size_t kMaxTabulateGridRows = 50000000u;

struct GridSample {
  std::vector<std::vector<std::size_t>> axis_indices;
  std::size_t count = 0;
};

// Overflow-safe Cartesian grid size check shared by R and Python model tabulation.
inline std::size_t checked_grid_rows(const std::vector<std::size_t>& axis_sizes,
                                     std::size_t max_rows = kMaxTabulateGridRows) {
  std::uint64_t total = 1u;
  for (std::size_t sz : axis_sizes) {
    if (sz == 0u)
      throw smkov::error("Grid axes must be non-empty.");
    if (sz > max_rows / total) {
      throw smkov::error("Tabulation grid exceeds limit of " + std::to_string(max_rows) +
                         " rows; use fewer knots or groups.");
    }
    total *= static_cast<std::uint64_t>(sz);
  }
  return static_cast<std::size_t>(total);
}

// Evenly spaced, deduplicated row-major Cartesian grid sample (0-based per axis).
inline GridSample sample_grid(const std::vector<std::size_t>& axis_sizes, std::size_t max_points) {
  if (axis_sizes.empty() || max_points == 0u)
    throw smkov::error("Grid sample requires non-empty axes and positive max_points.");
  double total_d = 1.0;
  std::uint64_t total = 1u;
  bool overflow = false;
  for (std::size_t sz : axis_sizes) {
    if (sz == 0u)
      throw smkov::error("Grid sample axes must be non-empty.");
    total_d *= static_cast<double>(sz);
    if (!overflow && static_cast<std::uint64_t>(sz) <= std::numeric_limits<std::uint64_t>::max() / total) {
      total *= static_cast<std::uint64_t>(sz);
    } else {
      overflow = true;
    }
  }
  const std::size_t take =
      overflow ? max_points : static_cast<std::size_t>(std::min<std::uint64_t>(max_points, total));
  std::vector<std::uint64_t> linear;
  linear.reserve(take);
  if (!overflow && total <= max_points) {
    for (std::uint64_t i = 0; i < total; ++i)
      linear.push_back(i);
  } else if (take == 1u) {
    linear.push_back(0u);
  } else {
    const double span = (overflow ? total_d : static_cast<double>(total)) - 1.0;
    const double denom = static_cast<double>(take - 1u);
    for (std::size_t j = 0; j < take; ++j) {
      const double pos = (span * static_cast<double>(j)) / denom;
      const auto idx = static_cast<std::uint64_t>(std::llround(pos));
      if (linear.empty() || linear.back() != idx)
        linear.push_back(idx);
    }
  }
  GridSample out;
  out.count = linear.size();
  out.axis_indices.resize(axis_sizes.size());
  for (auto& col : out.axis_indices)
    col.resize(out.count);
  for (std::size_t i = 0; i < out.count; ++i) {
    std::uint64_t rem = linear[i];
    for (std::size_t a = axis_sizes.size(); a-- > 0;) {
      const auto sz = static_cast<std::uint64_t>(axis_sizes[a]);
      out.axis_indices[a][i] = static_cast<std::size_t>(rem % sz);
      rem /= sz;
    }
  }
  return out;
}

// Overflow-safe interior midpoints between consecutive knots.
inline std::vector<double> knot_midpoints(const double* knots, std::size_t count) {
  if (count == 0u || knots == nullptr)
    return {};
  if (count == 1u)
    return {knots[0]};
  std::vector<double> out(count - 1u);
  for (std::size_t i = 0; i + 1u < count; ++i)
    out[i] = 0.5 * knots[i] + 0.5 * knots[i + 1u];
  return out;
}

// Shared determinism probe: returns true iff repeated evaluation matches within rel_tol.
inline bool check_deterministic(const double* first, const double* repeat, std::size_t count,
                                double rel_tol = 1e-12, std::size_t* bad_row = nullptr) {
  if (count == 0u)
    return true;
  if (first == nullptr || repeat == nullptr)
    throw smkov::error("Determinism probe requires non-null prediction vectors.");
  for (std::size_t i = 0; i < count; ++i) {
    const double a = first[i];
    const double b = repeat[i];
    const bool ok =
        (a == b) || (std::isnan(a) && std::isnan(b)) ||
        (rel_tol > 0.0 && std::isfinite(a) && std::isfinite(b) &&
         std::abs(b - a) <= rel_tol * std::max(1.0, std::abs(a)));
    if (!ok) {
      if (bad_row != nullptr)
        *bad_row = i;
      return false;
    }
  }
  return true;
}

struct Comparison {
  std::size_t worst = 0;
  std::size_t first_above = 0;
  std::size_t above = 0;
  double max_abs = 0.0;
  double max_rel = 0.0;
  double max_combined = 0.0;
  double rmse = 0.0;
};

inline Comparison compare(const double* actual, const double* reference, std::size_t count,
                          double tolerance = std::numeric_limits<double>::infinity()) {
  if (actual == nullptr || reference == nullptr || count == 0)
    throw smkov::error("Compare at least one pair of table and model predictions.");
  if (!(tolerance > 0.0))
    throw smkov::error("Comparison tolerance must be positive.");
  constexpr double kRelativeFloor = 1e-12;
  constexpr double kMax = std::numeric_limits<double>::max();
  double worst_scaled = 0.0;
  Comparison out;
  for (std::size_t row = 0; row < count; ++row) {
    if (!std::isfinite(actual[row]) || !std::isfinite(reference[row]))
      throw smkov::error("Table and model predictions must be finite at row " +
                         std::to_string(row + 1) + ".");
    const double error = std::abs(actual[row] - reference[row]);
    const double scale = std::max(std::abs(reference[row]), kRelativeFloor);
    const double relative = std::isfinite(error)
                                ? error / scale
                                : std::abs(actual[row] / scale - reference[row] / scale);
    const double combined = std::min(error, relative);
    const double scaled =
        std::isfinite(error) ? 0.0 : std::abs(actual[row] / kMax - reference[row] / kMax);
    if (error > out.max_abs || scaled > worst_scaled) {
      out.max_abs = error;
      out.worst = row;
      worst_scaled = scaled;
    }
    out.max_rel = std::max(out.max_rel, relative);
    out.max_combined = std::max(out.max_combined, combined);
    if (combined > tolerance) {
      if (out.above == 0)
        out.first_above = row;
      ++out.above;
    }
  }
  if (out.max_abs > 0.0) {
    // Scale before squaring so finite results survive large and tiny input values.
    const double scale = std::min(out.max_abs, kMax);
    double squares = 0.0;
    for (std::size_t row = 0; row < count; ++row) {
      const double difference = actual[row] - reference[row];
      const double scaled = std::isfinite(difference)
                                ? difference / scale
                                : actual[row] / scale - reference[row] / scale;
      squares += scaled * scaled;
    }
    out.rmse = scale * std::sqrt(squares / static_cast<double>(count));
  }
  return out;
}

}  // namespace smkov::table

#endif  // SMKOV_TABLE_VALIDATION_H
