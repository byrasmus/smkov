// Initial-mass normalisation shared by language bindings.

#ifndef SMKOV_DETAIL_INITIAL_MASS_H
#define SMKOV_DETAIL_INITIAL_MASS_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include <smkov/base/error.h>

namespace smkov {
namespace plan {

template <class Value>
struct InitialMassColumn {
  Value* values = nullptr;
  std::size_t length = 0;
};

inline void validate_initial_indices(const int* indices, std::size_t individuals, int states) {
  if (indices == nullptr || individuals == 0 || states < 1 ||
      !std::all_of(indices, indices + individuals,
                   [states](int index) { return index >= 0 && index < states; })) {
    fail("Invalid per-individual starting state. Check the initial distribution.");
  }
}

// Solver setup uses one column at a time from the validated zero-based indices.
inline void write_indexed_initial_mass(const int* indices, std::size_t individuals, int state,
                                       double* output) {
  for (std::size_t individual = 0; individual < individuals; ++individual) {
    output[individual] = static_cast<double>(indices[individual] == state);
  }
}

// A scalar input broadcasts over individuals. An all-zero row retains zero
// mass. Each output column has a distinct caller-owned buffer.
inline void normalise_initial_masses(const std::vector<InitialMassColumn<const double>>& masses,
                                     const std::vector<InitialMassColumn<double>>& output,
                                     std::size_t individuals) {
  if (masses.empty() || output.size() != masses.size() || individuals == 0) {
    fail("internal: invalid initial-mass dimensions");
  }
  for (std::size_t state = 0; state < masses.size(); ++state) {
    const auto& mass = masses[state];
    if (mass.values == nullptr || (mass.length != 1 && mass.length != individuals) ||
        output[state].values == nullptr || output[state].length != individuals) {
      fail("internal: invalid initial-mass column");
    }
    const auto valid = [](double value) { return std::isfinite(value) && value >= 0; };
    if (!std::all_of(mass.values, mass.values + mass.length, valid)) {
      fail("internal: initial masses must be finite and non-negative");
    }
  }
  for (std::size_t individual = 0; individual < individuals; ++individual) {
    const auto value_at = [individual](const InitialMassColumn<const double>& column) {
      return column.values[column.length == 1 ? 0 : individual];
    };
    long double total = 0.0L;
    for (const auto& column : masses) {
      total += value_at(column);
    }
    if (total <= std::numeric_limits<double>::max()) {
      const double denominator = static_cast<double>(total);
      const double divisor = denominator == 0.0 ? 1.0 : denominator;
      for (std::size_t state = 0; state < masses.size(); ++state) {
        output[state].values[individual] = value_at(masses[state]) / divisor;
      }
      continue;
    }

    // Scaling before summing keeps the total finite even on targets where
    // long double has the same range as double.
    double maximum = 0.0;
    for (const auto& column : masses) {
      maximum = std::max(maximum, value_at(column));
    }
    total = 0.0L;
    for (const auto& column : masses) {
      total += static_cast<long double>(value_at(column)) / maximum;
    }
    for (std::size_t state = 0; state < masses.size(); ++state) {
      const auto scaled = static_cast<long double>(value_at(masses[state])) / maximum;
      output[state].values[individual] = static_cast<double>(scaled / total);
    }
  }
}

}  // namespace plan
}  // namespace smkov

#endif  // SMKOV_DETAIL_INITIAL_MASS_H
