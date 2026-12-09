// Dense model-matrix columns of a general GLM interaction term.
//
// Two-variable terms have structured design blocks (kCatNum, kCatCat,
// kNumNum). A term of three or more variables is materialised once as a
// kDense block: every combination of its parts' columns, with the first part
// varying fastest as in R's model.matrix(). Factor parts are read from their
// 1-based codes and expanded by one-hot coding or their contrast matrix; no
// indicator matrix is built.

#ifndef SMKOV_DETAIL_GLM_INTERACTION_H
#define SMKOV_DETAIL_GLM_INTERACTION_H

#include <climits>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <smkov/base/error.h>
#include <smkov/base/parallel.h>
#include <smkov/glm/design.h>

namespace smkov {
namespace glm {

// The persisted design-spec code of a general interaction term, matching
// BlockKind::kInteraction for streaming prediction.
inline constexpr int kInteractionSpecKind = static_cast<int>(BlockKind::kInteraction);

// Writes the term's n_out x interaction_width(parts) columns, column-major,
// into `out`. Output row i reads source row rows[i] (0-based), or row i when
// `rows` is null. Each value multiplies the parts left to right, the order
// R's model.matrix() uses, so the columns match it bit for bit.
inline void expand_interaction(const std::vector<InteractionPart>& parts, std::size_t n_source,
                               const std::int64_t* rows, std::size_t n_out, double* out,
                               int threads) {
  const int width = interaction_width(parts);
  if (n_out > 0 && width > 0 && out == nullptr) {
    fail("internal: interaction output buffer is null");
  }
  if (rows != nullptr) {
    for (std::size_t i = 0; i < n_out; ++i) {
      if (rows[i] < 0 || static_cast<std::uint64_t>(rows[i]) >= n_source) {
        fail("internal: interaction row index %.0f outside [0, %.0f)", static_cast<double>(rows[i]),
             static_cast<double>(n_source));
      }
    }
  } else if (n_out > n_source) {
    fail("internal: interaction output has more rows than its source");
  }
  for (const InteractionPart& part : parts) {
    if (!part.is_factor()) {
      for (const double* column : part.columns) {
        if (column == nullptr && n_source > 0) {
          fail("internal: interaction numeric column is null");
        }
      }
      continue;
    }
    detail::validate_factor_meta(part.codes, part.n_levels, part.ref_level, part.contrasts,
                                 part.n_contrast_cols);
    for (std::size_t i = 0; i < n_out; ++i) {
      const std::size_t row = rows != nullptr ? static_cast<std::size_t>(rows[i]) : i;
      const std::int32_t code = part.codes[row];
      if (code < 1 || code > part.n_levels) {
        fail("Factor code out of range [1, %d] at row %.0f (got %d).", part.n_levels,
             static_cast<double>(row) + 1.0, static_cast<int>(code));
      }
    }
  }
  if (n_out == 0 || width == 0) {
    return;
  }

  const std::size_t n_parts = parts.size();
  threading::for_dynamic(threads, width, 1, [&](int /*tid*/, int col) {
    // Local column of each part: the first part varies fastest.
    int local_cols[kMaxInteractionParts];
    int rest = col;
    for (std::size_t p = 0; p < n_parts; ++p) {
      const int part_width = parts[p].width();
      local_cols[p] = rest % part_width;
      rest /= part_width;
    }
    double* dst = out + static_cast<std::size_t>(col) * n_out;
    for (std::size_t i = 0; i < n_out; ++i) {
      const std::size_t row = rows != nullptr ? static_cast<std::size_t>(rows[i]) : i;
      double v = parts[0].value(row, local_cols[0]);
      for (std::size_t p = 1; p < n_parts; ++p) {
        v *= parts[p].value(row, local_cols[p]);
      }
      dst[i] = v;
    }
  });
}

}  // namespace glm
}  // namespace smkov

#endif  // SMKOV_DETAIL_GLM_INTERACTION_H
