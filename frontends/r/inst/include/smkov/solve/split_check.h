// The check that a function split into a sum of products gives the values of the function as
// written.

#ifndef SMKOV_SOLVE_SPLIT_CHECK_H
#define SMKOV_SOLVE_SPLIT_CHECK_H

#include <smkov/ir/cpp_split.h>
#include <smkov/solve/types.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace smkov::model {

namespace detail {

// The value of a constant or a native function at one point of individual `b`.
inline double split_part_value(const Function& part, double t, double d, int b) {
  if (part.is_constant())
    return part.value;
  if (!part.native_binding)
    fail("internal: a split function can only be checked when its parts are native.");
  const auto& binding = *part.native_binding;
  const double zero = 0.0;
  const double* x = binding.nx == 0 ? &zero : binding.x + static_cast<std::size_t>(b) * binding.nx;
  double out = 0.0;
  binding.row_fn(t, &d, 1, x, binding.par, &out);
  return out * binding.scale;
}

inline std::string format_double(double value) {
  char text[40];
  std::snprintf(text, sizeof text, "%.17g", value);
  return text;
}

}  // namespace detail

// Compares `split`, a sum of products, with `whole` at a few points (t, d) for the first,
// a middle and the last of `individuals`, on a grid of `horizon` and step `step`. They agree
// up to rounding (runtime::kCppSplitRelTol of the sum of the terms' sizes), and a value that
// is not finite must be so in both. Returns an empty string, or where they differ: text that
// an `includes` macro without parentheses makes mean something else in a part than in the
// whole can do that. The message numbers individual b as labels[b], or b + 1.
inline std::string split_mismatch(const Function& whole, const Function& split, int individuals,
                                  double horizon, double step, const int* labels = nullptr) {
  if (!split.terms || individuals < 1)
    fail("internal: split_mismatch() needs a sum of products and individuals.");
  const double points[] = {0.0, 0.5 * step, 0.5 * horizon, horizon};
  std::vector<int> rows = {0, (individuals - 1) / 2, individuals - 1};
  rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
  for (double d : points) {
    for (double t : points) {
      for (int b : rows) {
        const double expected = detail::split_part_value(whole, t, d, b);
        double total = 0.0;
        double size = 0.0;
        for (const auto& term : *split.terms) {
          double product = 1.0;
          for (const Function& part : term)
            product *= detail::split_part_value(part, t, d, b);
          total += product;
          size += std::fabs(product);
        }
        const bool finite = std::isfinite(expected) && std::isfinite(total);
        const bool same = finite
                              ? std::fabs(expected - total) <=
                                    runtime::kCppSplitRelTol * std::max(size, std::fabs(expected))
                              : expected == total || (std::isnan(expected) && std::isnan(total));
        if (!same) {
          return "at t = " + detail::format_double(t) + ", d = " + detail::format_double(d) +
                 " for individual " + std::to_string(labels ? labels[b] : b + 1) + ": " +
                 detail::format_double(expected) + " as written, " + detail::format_double(total) +
                 " split";
        }
      }
    }
  }
  return {};
}

}  // namespace smkov::model

#endif  // SMKOV_SOLVE_SPLIT_CHECK_H
