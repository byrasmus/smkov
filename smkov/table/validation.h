#ifndef SMKOV_TABLE_VALIDATION_H
#define SMKOV_TABLE_VALIDATION_H

#include <smkov/base/error.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>

namespace smkov::table {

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
