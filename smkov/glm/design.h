// Zero-copy structured GLM design matrix and exact sufficient-statistics row
// compression.
//
// Avoids materialising O(N * P) dense model matrices: numeric columns are read
// directly via const double* pointers and categorical factors via 1-based
// int32_t level codes. Also provides exact sufficient-statistics row
// compression (including arbitrary offsets for log-link Poisson).

#ifndef SMKOV_GLM_DESIGN_H
#define SMKOV_GLM_DESIGN_H

#include <smkov/base/error.h>
#include <smkov/base/fastmath.h>
#include <smkov/base/parallel.h>
#include <smkov/glm/family.h>
#include <smkov/glm/prep.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace smkov {
namespace glm {

struct SplinePiece {
  double pivot;
  // Row-major [power, basis column], in ascending power order.
  std::vector<double> coefficients;
};

struct SplinePolynomial {
  std::vector<double> breaks;
  int columns;
  // Left extrapolation, interior intervals, then right extrapolation.
  std::vector<SplinePiece> pieces;
};

struct SplineBasis {
  std::vector<double> augmented;
  std::vector<double> projection;
  double lower;
  double upper;
  int order;
  int shift;
  int columns;
  bool natural;
};

inline bool can_evaluate_spline_degree(int degree) {
  return degree >= 1 && degree < detail::kMaxSplineOrd;
}

inline SplineBasis prepare_spline_basis(const std::vector<double>& knots, double lower,
                                        double upper, int degree, bool natural,
                                        bool include_intercept) {
  const auto max_index = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (!std::isfinite(lower) || !std::isfinite(upper) || lower >= upper || degree < 1 ||
      (natural && degree != 3) || knots.size() > max_index ||
      2 * (static_cast<std::size_t>(degree) + 1) > max_index - knots.size()) {
    fail("Invalid spline degree or knot boundaries. Check the fitted spline basis.");
  }
  for (std::size_t i = 0; i < knots.size(); ++i) {
    const double knot = knots[i];
    if (!std::isfinite(knot) || !(knot > lower && knot < upper)) {
      fail("Interior spline knot %.0f (%g) must lie strictly between boundary knots (%g, %g).",
           static_cast<double>(i + 1), knot, lower, upper);
    }
  }
  const int order = degree + 1;
  const int shift = include_intercept ? 0 : 1;
  auto augmented = detail::make_augmented_knots(knots.data(), static_cast<int>(knots.size()), lower,
                                                upper, order);
  const int columns = static_cast<int>(augmented.size()) - order - shift - (natural ? 2 : 0);
  auto projection = natural ? detail::natural_spline_projection(augmented, lower, upper, shift)
                            : std::vector<double>{};
  return {
      std::move(augmented), std::move(projection), lower, upper, order, shift, columns, natural};
}

namespace detail {

inline SplinePiece spline_piece(const SplineBasis& basis, double pivot, int powers) {
  if (!basis.natural) {
    return {pivot, bspline_taylor(basis.augmented, basis.order, basis.shift, pivot)};
  }
  const int columns = basis.columns;
  SplinePiece piece{pivot, std::vector<double>(static_cast<std::size_t>(powers) * columns)};
  double factorial = 1.0;
  for (int derivative = 0; derivative < powers; ++derivative) {
    if (derivative > 1) {
      factorial *= static_cast<double>(derivative);
    }
    double* row = piece.coefficients.data() + static_cast<std::size_t>(derivative) * columns;
    projected_spline_derivative(basis.augmented, basis.projection, columns, pivot, derivative, row);
    for (int col = 0; col < columns; ++col) {
      row[col] /= factorial;
    }
  }
  return piece;
}

inline SplinePiece exterior_spline_piece(const SplineBasis& basis, bool left) {
  const double boundary = left ? basis.lower : basis.upper;
  if (basis.natural) {
    return spline_piece(basis, boundary, 2);
  }
  const std::size_t knot = left ? basis.order : basis.augmented.size() - basis.order - 1;
  const double pivot = 0.75 * boundary + 0.25 * basis.augmented[knot];
  return spline_piece(basis, pivot, basis.order);
}

}  // namespace detail

// Writes a column-major basis for finite predictors. The caller supplies
// has_outside from the predictor range so in-range data skip exterior setup.
inline void evaluate_spline_basis(const SplineBasis& basis, const double* x, std::size_t rows,
                                  bool has_outside, int threads, double* out) {
  if (x == nullptr || out == nullptr || rows == 0 || !can_evaluate_spline_degree(basis.order - 1)) {
    fail("Invalid spline evaluation dimensions or order.");
  }
  const auto left = has_outside ? detail::exterior_spline_piece(basis, true) : SplinePiece{};
  const auto right = has_outside ? detail::exterior_spline_piece(basis, false) : SplinePiece{};
  const double* left_base = has_outside ? left.coefficients.data() : nullptr;
  const double* right_base = has_outside ? right.coefficients.data() : nullptr;
  const int knot_count = static_cast<int>(basis.augmented.size());
  if (basis.natural) {
    eval_ns_basis(x, rows, basis.augmented.data(), knot_count, basis.lower, basis.upper,
                  basis.projection.data(), left_base,
                  has_outside ? left_base + basis.columns : nullptr, right_base,
                  has_outside ? right_base + basis.columns : nullptr, basis.columns, threads, out);
  } else {
    eval_bs_basis(x, rows, basis.augmented.data(), knot_count, basis.order, basis.shift == 0,
                  basis.lower, basis.upper, left.pivot, left_base, right.pivot, right_base,
                  basis.columns, threads, out);
  }
}

// Turn each polynomial piece into Horner coefficients at an interior pivot.
inline SplinePolynomial spline_polynomial(const std::vector<double>& knots, double lower,
                                          double upper, int degree, bool natural,
                                          bool include_intercept) {
  const auto basis = prepare_spline_basis(knots, lower, upper, degree, natural, include_intercept);
  SplinePolynomial result{{lower}, basis.columns, {}};
  for (double knot : basis.augmented) {
    if (knot > result.breaks.back() && knot < upper) {
      result.breaks.push_back(knot);
    }
  }
  result.breaks.push_back(upper);
  result.pieces.push_back(detail::exterior_spline_piece(basis, true));
  for (std::size_t i = 1; i < result.breaks.size(); ++i) {
    const double pivot = 0.5 * result.breaks[i - 1] + 0.5 * result.breaks[i];
    result.pieces.push_back(detail::spline_piece(basis, pivot, basis.order));
  }
  result.pieces.push_back(detail::exterior_spline_piece(basis, false));
  return result;
}

}  // namespace glm
}  // namespace smkov

namespace smkov {
namespace glm {

enum class BlockKind : int {
  kIntercept = 0,
  kDense = 1,
  kCategorical = 2,
  kCatNum = 3,
  kCatCat = 4,
  kNumNum = 5,
  kInteraction = 6
};

// Variables one interaction term may combine (a fixed per-column workspace).
inline constexpr int kMaxInteractionParts = 32;

// One-hot coding of a 1-based factor level: the 0-based active column, or -1
// for the dropped reference level. ref_level == 0 keeps every level (a factor
// that replaces the intercept), so no level is dropped.
SM_INLINE int onehot_col(std::int32_t code, int ref_level) {
  if (ref_level == 0) {
    return code - 1;
  }
  if (code == ref_level) {
    return -1;
  }
  return code < ref_level ? (code - 1) : (code - 2);
}

// Number of one-hot columns for a factor with n_levels levels.
SM_INLINE int onehot_width(int n_levels, int ref_level) {
  return ref_level == 0 ? n_levels : (n_levels - 1);
}

// One variable of a general 3+-way interaction term. A numeric part borrows
// its columns (each `n_rows` long); a factor part borrows 1-based codes in
// [1, n_levels] and either a row-major n_levels x n_contrast_cols contrast
// matrix or, when `contrasts` is empty, one-hot coding with `ref_level`
// dropped (0 keeps every level).
struct InteractionPart {
  std::vector<const double*> columns;
  const std::int32_t* codes = nullptr;
  int n_levels = 0;
  int ref_level = 1;
  std::vector<double> contrasts;
  int n_contrast_cols = 0;

  bool is_factor() const {
    return codes != nullptr;
  }

  int width() const {
    if (!is_factor()) {
      return static_cast<int>(columns.size());
    }
    return contrasts.empty() ? onehot_width(n_levels, ref_level) : n_contrast_cols;
  }

  // Value of local column `c` at source row `row`.
  SM_INLINE double value(std::size_t row, int c) const {
    if (!is_factor()) {
      return columns[static_cast<std::size_t>(c)][row];
    }
    const std::int32_t code = codes[row];
    if (contrasts.empty()) {
      return onehot_col(code, ref_level) == c ? 1.0 : 0.0;
    }
    return contrasts[static_cast<std::size_t>(code - 1) *
                         static_cast<std::size_t>(n_contrast_cols) +
                     static_cast<std::size_t>(c)];
  }
};

// Number of columns of a general interaction term: the product of parts' widths.
inline int interaction_width(const std::vector<InteractionPart>& parts) {
  if (parts.empty()) {
    fail("internal: an interaction term needs at least one part");
  }
  if (parts.size() > static_cast<std::size_t>(kMaxInteractionParts)) {
    fail("An interaction term may combine at most %d variables.", kMaxInteractionParts);
  }
  long long width = 1;
  for (const InteractionPart& part : parts) {
    const int part_width = part.width();
    if (part_width < 0) {
      fail("internal: negative interaction part width");
    }
    width *= part_width;
    if (width > std::numeric_limits<int>::max()) {
      fail("An interaction term has more than %d model-matrix columns.",
           std::numeric_limits<int>::max());
    }
  }
  return static_cast<int>(width);
}

// One structured block of design-matrix columns. All pointers are borrowed
// zero-copy views owned by the caller (or by OwnedDesignData when compressed).
struct DesignBlock {
  BlockKind kind = BlockKind::kDense;
  int col_offset = 0;  // Starting column index in [0, p)
  int n_cols = 0;      // Number of model-matrix columns contributed by this block
  int term_index = 0;  // 0 for intercept, 1..n_terms for formula terms

  // kDense / kCatNum / kNumNum numeric column views (each of length n_rows).
  std::vector<const double*> num_cols;
  // Secondary numeric columns for kNumNum (paired with num_cols, length = n_cols).
  std::vector<const double*> num_cols_b;

  // Primary categorical factor (1-based codes in [1, n_levels], length n_rows).
  const std::int32_t* cat_codes = nullptr;
  int n_levels = 0;
  int ref_level = 1;  // 1-based dropped level for treatment coding; 0 = full indicators
  // Optional row-major contrast matrix of size n_levels * cat_ncols.
  // When empty, fast 1-hot treatment/full indicator indexing is used directly.
  std::vector<double> contrasts;
  int cat_ncols = 0;

  // Secondary categorical factor for kCatCat (1-based codes in [1, n_levels_b]).
  const std::int32_t* cat_codes_b = nullptr;
  int n_levels_b = 0;
  int ref_level_b = 1;
  std::vector<double> contrasts_b;
  int cat_ncols_b = 0;

  // Column layout for kCatNum: true => factor varies fastest (nj * c_width + c),
  // false => numeric columns vary fastest (c * n_num + nj), matching R's M:f order.
  bool cat_fastest = true;

  // Unexpanded parts for streaming kInteraction blocks (first part varies fastest).
  std::vector<InteractionPart> interaction_parts;

  bool is_fast_onehot() const {
    return contrasts.empty();
  }
  bool is_fast_onehot_b() const {
    return contrasts_b.empty();
  }

  SM_INLINE int catnum_local_col(int nj, int c, int c_width, int n_num) const {
    return cat_fastest ? (nj * c_width + c) : (c * n_num + nj);
  }

  // Model-matrix columns per level of the primary and secondary factor.
  SM_INLINE int cat_width() const {
    return is_fast_onehot() ? onehot_width(n_levels, ref_level) : cat_ncols;
  }
  SM_INLINE int cat_width_b() const {
    return is_fast_onehot_b() ? onehot_width(n_levels_b, ref_level_b) : cat_ncols_b;
  }

  // Map 1-based code to 0-based active column index, or -1 if reference level.
  SM_INLINE int code_to_col(std::int32_t code) const {
    return onehot_col(code, ref_level);
  }

  SM_INLINE int code_to_col_b(std::int32_t code) const {
    return onehot_col(code, ref_level_b);
  }
};

struct DesignMatrix {
  std::size_t n_rows = 0;
  int n_cols = 0;
  int n_terms = 0;
  bool has_intercept = false;
  int intercept_col = -1;
  std::vector<DesignBlock> blocks;
};

namespace detail {

// Inverse of onehot_col() for a retained column.
SM_INLINE int onehot_level_code(int col, int ref_level) {
  return col + 1 + (ref_level > 0 && col >= ref_level - 1);
}

enum class DesignRowUse { kMaterialize, kDotProduct, kStandardError };

template <DesignRowUse Use, class Scaled>
inline void visit_interaction_general(const std::vector<InteractionPart>& parts, std::size_t row,
                                      std::size_t p, int col_acc, int stride, double prod_acc,
                                      const Scaled& scaled) {
  const InteractionPart& part = parts[p];
  const int w = part.width();
  const bool last = (p + 1 == parts.size());
  if (part.is_factor() && part.contrasts.empty()) {
    if constexpr (Use != DesignRowUse::kMaterialize) {
      const int active = onehot_col(part.codes[row], part.ref_level);
      if (active < 0) {
        return;
      }
      const double next_val = (p == 0) ? 1.0 : prod_acc;
      const int next_col = col_acc + active * stride;
      if (last) {
        scaled(next_col, next_val);
      } else {
        visit_interaction_general<Use>(parts, row, p + 1, next_col, stride * w, next_val, scaled);
      }
      return;
    }
  }
  for (int c = 0; c < w; ++c) {
    const double v = part.value(row, c);
    if constexpr (Use != DesignRowUse::kMaterialize) {
      if (v == 0.0) {
        continue;
      }
    }
    const double next_val = (p == 0) ? v : (prod_acc * v);
    const int next_col = col_acc + c * stride;
    if (last) {
      scaled(next_col, next_val);
    } else {
      visit_interaction_general<Use>(parts, row, p + 1, next_col, stride * w, next_val, scaled);
    }
  }
}

template <DesignRowUse Use, class Unit, class Scaled>
SM_INLINE void visit_interaction_row(const std::vector<InteractionPart>& parts, std::size_t row,
                                     const Unit& unit, const Scaled& scaled) {
  if (parts.empty()) {
    return;
  }
  if constexpr (Use != DesignRowUse::kMaterialize) {
    bool all_onehot = true;
    int num_idx = -1;
    int num_count = 0;
    int num_stride = 1;
    int base_col = 0;
    int stride = 1;
    for (std::size_t p = 0; p < parts.size(); ++p) {
      const InteractionPart& part = parts[p];
      const int w = part.width();
      if (part.is_factor()) {
        if (!part.contrasts.empty()) {
          all_onehot = false;
          break;
        }
        const int active = onehot_col(part.codes[row], part.ref_level);
        if (active < 0) {
          return;
        }
        base_col += active * stride;
      } else {
        ++num_count;
        if (num_count > 1) {
          all_onehot = false;
          break;
        }
        num_idx = static_cast<int>(p);
        num_stride = stride;
      }
      stride *= w;
    }
    if (all_onehot) {
      if (num_count == 0) {
        unit(base_col);
      } else {
        const auto& cols = parts[static_cast<std::size_t>(num_idx)].columns;
        const int nw = static_cast<int>(cols.size());
        for (int j = 0; j < nw; ++j) {
          scaled(base_col + j * num_stride, cols[static_cast<std::size_t>(j)][row]);
        }
      }
      return;
    }
  }
  visit_interaction_general<Use>(parts, row, 0, 0, 1, 1.0, scaled);
}

// Visit columns in arithmetic order, distinguishing structural ones from
// scaled entries. Materialization preserves explicit zeros, including signs.
template <DesignRowUse Use, class Unit, class Scaled, class ContrastRow = std::nullptr_t>
SM_INLINE void visit_design_block_row(const DesignBlock& blk, std::size_t row, const Unit& unit,
                                      const Scaled& scaled,
                                      const ContrastRow& contrast_row = nullptr) {
  switch (blk.kind) {
    case BlockKind::kIntercept:
      unit(0);
      break;
    case BlockKind::kDense: {
      const int width =
          Use == DesignRowUse::kMaterialize ? blk.n_cols : static_cast<int>(blk.num_cols.size());
      for (int col = 0; col < width; ++col) {
        scaled(col, blk.num_cols[static_cast<std::size_t>(col)][row]);
      }
      break;
    }
    case BlockKind::kCategorical: {
      const auto code = blk.cat_codes[row];
      if (blk.is_fast_onehot()) {
        const int col = blk.code_to_col(code);
        if (col >= 0) {
          unit(col);
        }
      } else {
        const int width = blk.cat_ncols;
        const double* values = blk.contrasts.data() + static_cast<std::size_t>(code - 1) * width;
        if constexpr (Use == DesignRowUse::kMaterialize) {
          contrast_row(values, width);
        } else {
          for (int col = 0; col < width; ++col) {
            scaled(col, values[col]);
          }
        }
      }
      break;
    }
    case BlockKind::kCatNum: {
      const auto code = blk.cat_codes[row];
      const int width = blk.cat_width();
      const int num_cols = static_cast<int>(blk.num_cols.size());
      const int num_stride = blk.cat_fastest ? width : 1;
      const int cat_stride = blk.cat_fastest ? 1 : num_cols;
      if (blk.is_fast_onehot()) {
        const int col = blk.code_to_col(code);
        if (col >= 0) {
          const int start = col * cat_stride;
          for (int j = 0; j < num_cols; ++j) {
            scaled(start + j * num_stride, blk.num_cols[static_cast<std::size_t>(j)][row]);
          }
        }
      } else {
        const double* values = blk.contrasts.data() + static_cast<std::size_t>(code - 1) * width;
        for (int j = 0; j < num_cols; ++j) {
          const double x = blk.num_cols[static_cast<std::size_t>(j)][row];
          if constexpr (Use == DesignRowUse::kStandardError) {
            if (x == 0.0) {
              continue;
            }
          }
          const int start = j * num_stride;
          for (int col = 0; col < width; ++col) {
            scaled(start + col * cat_stride, x * values[col]);
          }
        }
      }
      break;
    }
    case BlockKind::kCatCat: {
      const auto code_a = blk.cat_codes[row];
      const auto code_b = blk.cat_codes_b[row];
      const int width_a = blk.cat_width();
      const int width_b = blk.cat_width_b();
      const bool onehot_a = blk.is_fast_onehot();
      const bool onehot_b = blk.is_fast_onehot_b();
      if (onehot_a && onehot_b) {
        const int col_a = blk.code_to_col(code_a);
        const int col_b = blk.code_to_col_b(code_b);
        if (col_a >= 0 && col_b >= 0) {
          unit(col_b * width_a + col_a);
        }
      } else {
        const int active_a = onehot_a ? blk.code_to_col(code_a) : -1;
        const int active_b = onehot_b ? blk.code_to_col_b(code_b) : -1;
        const double* values_a =
            onehot_a ? nullptr
                     : blk.contrasts.data() + static_cast<std::size_t>(code_a - 1) * width_a;
        const double* values_b =
            onehot_b ? nullptr
                     : blk.contrasts_b.data() + static_cast<std::size_t>(code_b - 1) * width_b;
        for (int col_b = 0; col_b < width_b; ++col_b) {
          const double scale_b = onehot_b ? (active_b == col_b ? 1.0 : 0.0) : values_b[col_b];
          if constexpr (Use != DesignRowUse::kMaterialize) {
            if (scale_b == 0.0) {
              continue;
            }
          }
          for (int col_a = 0; col_a < width_a; ++col_a) {
            const double scale_a = onehot_a ? (active_a == col_a ? 1.0 : 0.0) : values_a[col_a];
            scaled(col_b * width_a + col_a, scale_a * scale_b);
          }
        }
      }
      break;
    }
    case BlockKind::kNumNum: {
      const int width =
          Use == DesignRowUse::kMaterialize ? blk.n_cols : static_cast<int>(blk.num_cols.size());
      for (int col = 0; col < width; ++col) {
        scaled(col, blk.num_cols[static_cast<std::size_t>(col)][row] *
                        blk.num_cols_b[static_cast<std::size_t>(col)][row]);
      }
      break;
    }
    case BlockKind::kInteraction: {
      visit_interaction_row<Use>(blk.interaction_parts, row, unit, scaled);
      break;
    }
  }
}

template <class T, class Predicate>
SM_INLINE std::size_t first_invalid_value(const T* values, std::size_t size,
                                          const Predicate& valid) {
  // Fixed-size reductions vectorise with strict floating-point flags.
  constexpr std::size_t kScanRows = 64;
  const std::size_t full_end = size - size % kScanRows;
  std::size_t first = 0;
  for (; first < full_end; first += kScanRows) {
    bool all_valid = true;
    for (std::size_t row = 0; row < kScanRows; ++row) {
      all_valid &= valid(values[first + row]);
    }
    if (!all_valid) {
      break;
    }
  }
  for (; first < size; ++first) {
    if (!valid(values[first])) {
      break;
    }
  }
  return first;
}

SM_INLINE std::size_t first_nonfinite(const double* values, std::size_t size) {
  return first_invalid_value(values, size, [](double value) { return std::isfinite(value); });
}

inline void validate_glm_vector(const double* values, std::size_t size, const char* name,
                                int threads) {
  if (values == nullptr) {
    return;
  }
  const int team =
      std::max(1, std::min(threads, size < 65536 ? 1 : static_cast<int>(size / 32768)));
  // Each worker finds its first non-finite value; the least wins. for_static()
  // runs a team of one in the calling thread.
  std::vector<std::size_t> t_bad(static_cast<std::size_t>(team), size);
  smkov::threading::for_static(team, size, [&](int tid, std::size_t beg, std::size_t end) {
    const std::size_t rel = first_nonfinite(values + beg, end - beg);
    if (rel != (end - beg)) {
      t_bad[static_cast<std::size_t>(tid)] = beg + rel;
    }
  });
  std::size_t best = size;
  for (std::size_t b : t_bad) {
    best = std::min(best, b);
  }
  if (best != size) {
    fail("`%s` must be finite at observation %.0f.", name, static_cast<double>(best + 1));
  }
}

inline int validate_factor_meta(const std::int32_t* codes, int levels, int reference,
                                const std::vector<double>& contrasts, int contrast_width) {
  if (codes == nullptr || levels < 1 || levels == std::numeric_limits<int>::max()) {
    fail("internal: invalid GLM factor pointer or level count.");
  }
  int width = contrast_width;
  if (contrasts.empty()) {
    if (reference < 0 || reference > levels) {
      fail("GLM factor reference level must be between 0 and %d.", levels);
    }
    width = levels - (reference != 0);
  } else {
    // Contrast indexing in the CPU and OpenCL kernels uses signed int offsets.
    if (width < 1 || width > std::numeric_limits<int>::max() / levels ||
        contrasts.size() != static_cast<std::size_t>(levels) * width) {
      fail("internal: GLM contrast matrix size mismatch.");
    }
    if (first_nonfinite(contrasts.data(), contrasts.size()) != contrasts.size()) {
      fail("GLM contrast matrix must contain finite values.");
    }
  }
  return width;
}

inline void validate_block_width(int width, int factor_width, std::size_t other_width) {
  if (factor_width < 1 || width % factor_width != 0 ||
      static_cast<std::size_t>(width / factor_width) != other_width) {
    fail("internal: GLM factor block width mismatch.");
  }
}

// Validate caller-owned views before passing them into the row kernels.
// Deduplicates shared column pointers and runs parallel scans for large N while
// reporting the exact first failing column/row deterministically.
inline void validate_design(const DesignMatrix& dm, int threads = 1) {
  if (dm.n_rows == 0 ||
      dm.n_rows >
          static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(double)) {
    fail("GLM design matrix row count must be positive and fit within the addressable range.");
  }
  if (dm.n_cols < 1) {
    fail("GLM design matrix must have at least one column.");
  }
  if (dm.has_intercept && (dm.intercept_col < 0 || dm.intercept_col >= dm.n_cols)) {
    fail("GLM design intercept column must index an existing column.");
  }

  struct NumCheck {
    const double* ptr = nullptr;
    int col_1based = 1;
  };
  struct CatCheck {
    const std::int32_t* ptr = nullptr;
    int levels = 0;
  };
  std::vector<NumCheck> num_checks;
  std::vector<CatCheck> cat_checks;

  auto add_num = [&](const double* ptr, int col_1based) {
    if (ptr == nullptr) {
      fail("internal: null numeric pointer in a GLM design block.");
    }
    for (const auto& c : num_checks) {
      if (c.ptr == ptr) {
        return;
      }
    }
    num_checks.push_back(NumCheck{ptr, col_1based});
  };
  auto add_cat = [&](const std::int32_t* ptr, int levels) {
    for (const auto& c : cat_checks) {
      if (c.ptr == ptr && c.levels == levels) {
        return;
      }
    }
    cat_checks.push_back(CatCheck{ptr, levels});
  };

  int total_cols = 0;
  for (const DesignBlock& block : dm.blocks) {
    if (block.n_cols < 1 || block.col_offset != total_cols ||
        block.n_cols > dm.n_cols - total_cols) {
      fail("internal: GLM design block has inconsistent column offset/width.");
    }
    const auto width = static_cast<std::size_t>(block.n_cols);
    switch (block.kind) {
      case BlockKind::kIntercept:
        if (width != 1) {
          fail("internal: intercept block must have width 1.");
        }
        break;
      case BlockKind::kDense:
      case BlockKind::kNumNum:
        if (block.num_cols.size() != width ||
            (block.kind == BlockKind::kNumNum && block.num_cols_b.size() != width)) {
          fail("internal: GLM numeric pointer count mismatch.");
        }
        for (std::size_t j = 0; j < block.num_cols.size(); ++j) {
          add_num(block.num_cols[j], block.col_offset + static_cast<int>(j) + 1);
        }
        if (block.kind == BlockKind::kNumNum) {
          for (std::size_t j = 0; j < block.num_cols_b.size(); ++j) {
            add_num(block.num_cols_b[j], block.col_offset + static_cast<int>(j) + 1);
          }
        }
        break;
      case BlockKind::kCategorical:
      case BlockKind::kCatNum:
      case BlockKind::kCatCat: {
        const int factor_width = validate_factor_meta(
            block.cat_codes, block.n_levels, block.ref_level, block.contrasts, block.cat_ncols);
        std::size_t other_width = 1;
        if (block.kind == BlockKind::kCatNum) {
          other_width = block.num_cols.size();
        } else if (block.kind == BlockKind::kCatCat) {
          other_width = static_cast<std::size_t>(
              validate_factor_meta(block.cat_codes_b, block.n_levels_b, block.ref_level_b,
                                   block.contrasts_b, block.cat_ncols_b));
        }
        validate_block_width(block.n_cols, factor_width, other_width);
        add_cat(block.cat_codes, block.n_levels);
        if (block.kind == BlockKind::kCatCat) {
          add_cat(block.cat_codes_b, block.n_levels_b);
        } else if (block.kind == BlockKind::kCatNum) {
          for (std::size_t j = 0; j < block.num_cols.size(); ++j) {
            add_num(block.num_cols[j], block.col_offset + static_cast<int>(j) + 1);
          }
        }
        break;
      }
      case BlockKind::kInteraction: {
        const int iwidth = interaction_width(block.interaction_parts);
        if (iwidth != block.n_cols) {
          fail("internal: GLM interaction block width mismatch.");
        }
        for (const InteractionPart& part : block.interaction_parts) {
          if (part.is_factor()) {
            validate_factor_meta(part.codes, part.n_levels, part.ref_level, part.contrasts,
                                 part.n_contrast_cols);
            add_cat(part.codes, part.n_levels);
          } else {
            if (part.columns.empty()) {
              fail("internal: GLM interaction numeric part must have at least one column.");
            }
            for (const double* ptr : part.columns) {
              add_num(ptr, block.col_offset + 1);
            }
          }
        }
        break;
      }
      default:
        fail("internal: unknown GLM design block kind.");
    }
    total_cols += block.n_cols;
  }
  if (total_cols != dm.n_cols) {
    fail("internal: GLM design matrix total column count mismatch (%d vs %d).", total_cols,
         dm.n_cols);
  }

  const std::size_t rows = dm.n_rows;
  const int team =
      std::max(1, std::min(threads, rows < 65536 ? 1 : static_cast<int>(rows / 32768)));

  // Each worker finds the first invalid row of every column; the least wins,
  // so the first bad column and its first bad row are reported on any team.
  std::vector<std::vector<std::size_t>> t_num(static_cast<std::size_t>(team),
                                              std::vector<std::size_t>(num_checks.size(), rows));
  std::vector<std::vector<std::size_t>> t_cat(static_cast<std::size_t>(team),
                                              std::vector<std::size_t>(cat_checks.size(), rows));

  smkov::threading::for_static(team, rows, [&](int tid, std::size_t beg, std::size_t end) {
    const std::size_t cnt = end - beg;
    auto& my_num = t_num[static_cast<std::size_t>(tid)];
    for (std::size_t j = 0; j < num_checks.size(); ++j) {
      const std::size_t rel = first_nonfinite(num_checks[j].ptr + beg, cnt);
      if (rel != cnt) {
        my_num[j] = beg + rel;
      }
    }
    auto& my_cat = t_cat[static_cast<std::size_t>(tid)];
    for (std::size_t j = 0; j < cat_checks.size(); ++j) {
      const int levels = cat_checks[j].levels;
      const std::size_t rel =
          first_invalid_value(cat_checks[j].ptr + beg, cnt, [levels](std::int32_t code) {
            return static_cast<std::uint32_t>(code) - 1u < static_cast<std::uint32_t>(levels);
          });
      if (rel != cnt) {
        my_cat[j] = beg + rel;
      }
    }
  });

  for (std::size_t j = 0; j < num_checks.size(); ++j) {
    std::size_t best = rows;
    for (int t = 0; t < team; ++t) {
      best = std::min(best, t_num[static_cast<std::size_t>(t)][j]);
    }
    if (best != rows) {
      fail("Design matrix contains non-finite value at row %.0f, column %d.",
           static_cast<double>(best + 1), num_checks[j].col_1based);
    }
  }
  for (std::size_t j = 0; j < cat_checks.size(); ++j) {
    std::size_t best = rows;
    for (int t = 0; t < team; ++t) {
      best = std::min(best, t_cat[static_cast<std::size_t>(t)][j]);
    }
    if (best != rows) {
      fail("Factor code out of range [1, %d] at row %.0f (got %d).", cat_checks[j].levels,
           static_cast<double>(best + 1), static_cast<int>(cat_checks[j].ptr[best]));
    }
  }
}

// Pre-built per-beta lookup plan for fast L1-blocked linear predictor evaluation.
// Hoists all categorical/interaction LUTs out of tile loops, merges main effects
// into small 2D CatCat LUTs, groups CatNum scales sharing the same factor codes,
// and fuses non-zero dense columns into 4-way SIMD passes.
struct EtaPlan {
  double intercept_val = 0.0;
  std::vector<const double*> dense_ptrs;
  std::vector<double> dense_betas;
  std::vector<const double*> nn_a;
  std::vector<const double*> nn_b;
  std::vector<double> nn_betas;

  struct CatLut {
    const std::int32_t* codes = nullptr;
    int n_levels = 0;
    std::vector<double> lut;  // 0-based level index [0..n_levels)
  };
  struct CatCatLut {
    const std::int32_t* codes_a = nullptr;
    const std::int32_t* codes_b = nullptr;
    int n_levels_a = 0;
    int n_levels_b = 0;
    std::vector<double> lut;  // [lb * n_levels_a + la]
  };
  struct CatNumGroup {
    const std::int32_t* codes = nullptr;
    int n_levels = 0;
    std::vector<const double*> scales;
    std::vector<double> luts;  // [lv * scales.size() + s]
  };

  std::vector<CatLut> cat_luts;
  std::vector<CatCatLut> catcat_luts;
  std::vector<CatNumGroup> catnum_groups;
  std::vector<std::size_t> large_catcat_blocks;
  std::vector<std::size_t> interaction_blocks;
};

inline EtaPlan build_eta_plan(const DesignMatrix& dm, const double* beta) {
  constexpr int kMaxCatCatLut = 4096;
  EtaPlan ep;
  std::vector<EtaPlan::CatLut> raw_cats;

  auto eval_cat_level = [](const DesignBlock& blk, const double* bptr, int lv) -> double {
    if (blk.is_fast_onehot()) {
      const int c = blk.code_to_col(lv);
      return c >= 0 ? bptr[c] : 0.0;
    }
    double acc = 0.0;
    const double* crow = blk.contrasts.data() + static_cast<std::size_t>(lv - 1) * blk.cat_ncols;
    for (int k = 0; k < blk.cat_ncols; ++k) {
      acc += crow[k] * bptr[k];
    }
    return acc;
  };

  for (std::size_t bi = 0; bi < dm.blocks.size(); ++bi) {
    const DesignBlock& blk = dm.blocks[bi];
    const double* bptr = beta + blk.col_offset;
    switch (blk.kind) {
      case BlockKind::kIntercept:
        ep.intercept_val += bptr[0];
        break;
      case BlockKind::kDense:
        for (int j = 0; j < blk.n_cols; ++j) {
          if (bptr[j] != 0.0) {
            ep.dense_ptrs.push_back(blk.num_cols[static_cast<std::size_t>(j)]);
            ep.dense_betas.push_back(bptr[j]);
          }
        }
        break;
      case BlockKind::kNumNum:
        for (int j = 0; j < blk.n_cols; ++j) {
          if (bptr[j] != 0.0) {
            ep.nn_a.push_back(blk.num_cols[static_cast<std::size_t>(j)]);
            ep.nn_b.push_back(blk.num_cols_b[static_cast<std::size_t>(j)]);
            ep.nn_betas.push_back(bptr[j]);
          }
        }
        break;
      case BlockKind::kCategorical: {
        bool any_nz = false;
        std::vector<double> lut(static_cast<std::size_t>(blk.n_levels), 0.0);
        for (int lv = 1; lv <= blk.n_levels; ++lv) {
          const double v = eval_cat_level(blk, bptr, lv);
          lut[static_cast<std::size_t>(lv - 1)] = v;
          if (v != 0.0) {
            any_nz = true;
          }
        }
        if (any_nz) {
          bool merged = false;
          for (auto& existing : raw_cats) {
            if (existing.codes == blk.cat_codes && existing.n_levels == blk.n_levels) {
              for (int lv = 0; lv < blk.n_levels; ++lv) {
                existing.lut[static_cast<std::size_t>(lv)] += lut[static_cast<std::size_t>(lv)];
              }
              merged = true;
              break;
            }
          }
          if (!merged) {
            raw_cats.push_back(EtaPlan::CatLut{blk.cat_codes, blk.n_levels, std::move(lut)});
          }
        }
        break;
      }
      case BlockKind::kCatNum: {
        const int n_num = static_cast<int>(blk.num_cols.size());
        const int c_width = blk.cat_width();
        for (int nj = 0; nj < n_num; ++nj) {
          bool any_nz = false;
          std::vector<double> lut(static_cast<std::size_t>(blk.n_levels), 0.0);
          if (blk.is_fast_onehot()) {
            for (int lv = 1; lv <= blk.n_levels; ++lv) {
              const int c = blk.code_to_col(lv);
              const double v = c >= 0 ? bptr[blk.catnum_local_col(nj, c, c_width, n_num)] : 0.0;
              lut[static_cast<std::size_t>(lv - 1)] = v;
              if (v != 0.0) {
                any_nz = true;
              }
            }
          } else {
            for (int lv = 1; lv <= blk.n_levels; ++lv) {
              double acc = 0.0;
              const double* crow =
                  blk.contrasts.data() + static_cast<std::size_t>(lv - 1) * blk.cat_ncols;
              for (int k = 0; k < blk.cat_ncols; ++k) {
                acc += crow[k] * bptr[blk.catnum_local_col(nj, k, c_width, n_num)];
              }
              lut[static_cast<std::size_t>(lv - 1)] = acc;
              if (acc != 0.0) {
                any_nz = true;
              }
            }
          }
          if (!any_nz) {
            continue;
          }
          EtaPlan::CatNumGroup* grp = nullptr;
          for (auto& g : ep.catnum_groups) {
            if (g.codes == blk.cat_codes && g.n_levels == blk.n_levels) {
              grp = &g;
              break;
            }
          }
          if (grp == nullptr) {
            ep.catnum_groups.push_back(EtaPlan::CatNumGroup{blk.cat_codes, blk.n_levels, {}, {}});
            grp = &ep.catnum_groups.back();
          }
          const std::size_t old_s = grp->scales.size();
          const std::size_t new_s = old_s + 1;
          grp->scales.push_back(blk.num_cols[static_cast<std::size_t>(nj)]);
          std::vector<double> next_luts(static_cast<std::size_t>(blk.n_levels) * new_s, 0.0);
          for (int lv = 0; lv < blk.n_levels; ++lv) {
            for (std::size_t s = 0; s < old_s; ++s) {
              next_luts[static_cast<std::size_t>(lv) * new_s + s] =
                  grp->luts[static_cast<std::size_t>(lv) * old_s + s];
            }
            next_luts[static_cast<std::size_t>(lv) * new_s + old_s] =
                lut[static_cast<std::size_t>(lv)];
          }
          grp->luts.swap(next_luts);
        }
        break;
      }
      case BlockKind::kCatCat: {
        const std::size_t cells =
            static_cast<std::size_t>(blk.n_levels) * static_cast<std::size_t>(blk.n_levels_b);
        if (cells > static_cast<std::size_t>(kMaxCatCatLut)) {
          ep.large_catcat_blocks.push_back(bi);
          break;
        }
        const int wa = blk.cat_width();
        const int wb = blk.cat_width_b();
        std::vector<double> lut(cells, 0.0);
        bool any_nz = false;
        for (int lb = 0; lb < blk.n_levels_b; ++lb) {
          for (int la = 0; la < blk.n_levels; ++la) {
            double val = 0.0;
            if (blk.is_fast_onehot() && blk.is_fast_onehot_b()) {
              const int ia = blk.code_to_col(la + 1);
              const int ib = blk.code_to_col_b(lb + 1);
              if (ia >= 0 && ib >= 0) {
                val = bptr[ib * wa + ia];
              }
            } else {
              for (int kb = 0; kb < wb; ++kb) {
                const double vb = blk.is_fast_onehot_b()
                                      ? (blk.code_to_col_b(lb + 1) == kb ? 1.0 : 0.0)
                                      : blk.contrasts_b[static_cast<std::size_t>(lb) * wb + kb];
                if (vb == 0.0) {
                  continue;
                }
                for (int ka = 0; ka < wa; ++ka) {
                  const double va = blk.is_fast_onehot()
                                        ? (blk.code_to_col(la + 1) == ka ? 1.0 : 0.0)
                                        : blk.contrasts[static_cast<std::size_t>(la) * wa + ka];
                  val += va * vb * bptr[kb * wa + ka];
                }
              }
            }
            lut[static_cast<std::size_t>(lb) * blk.n_levels + la] = val;
            if (val != 0.0) {
              any_nz = true;
            }
          }
        }
        if (any_nz) {
          ep.catcat_luts.push_back(EtaPlan::CatCatLut{blk.cat_codes, blk.cat_codes_b, blk.n_levels,
                                                      blk.n_levels_b, std::move(lut)});
        }
        break;
      }
      case BlockKind::kInteraction: {
        bool any_nz = false;
        for (int j = 0; j < blk.n_cols; ++j) {
          if (bptr[j] != 0.0) {
            any_nz = true;
            break;
          }
        }
        if (any_nz) {
          ep.interaction_blocks.push_back(bi);
        }
        break;
      }
    }
  }

  // Fold any 1D categorical LUT into a 2D CatCat LUT sharing the same codes pointer.
  for (auto& cl : raw_cats) {
    bool folded = false;
    for (auto& ccl : ep.catcat_luts) {
      if (cl.codes == ccl.codes_a && cl.n_levels == ccl.n_levels_a) {
        for (int lb = 0; lb < ccl.n_levels_b; ++lb) {
          for (int la = 0; la < ccl.n_levels_a; ++la) {
            ccl.lut[static_cast<std::size_t>(lb) * ccl.n_levels_a + la] +=
                cl.lut[static_cast<std::size_t>(la)];
          }
        }
        folded = true;
        break;
      }
      if (cl.codes == ccl.codes_b && cl.n_levels == ccl.n_levels_b) {
        for (int lb = 0; lb < ccl.n_levels_b; ++lb) {
          const double vb = cl.lut[static_cast<std::size_t>(lb)];
          for (int la = 0; la < ccl.n_levels_a; ++la) {
            ccl.lut[static_cast<std::size_t>(lb) * ccl.n_levels_a + la] += vb;
          }
        }
        folded = true;
        break;
      }
    }
    if (!folded) {
      ep.cat_luts.push_back(std::move(cl));
    }
  }

  return ep;
}

template <int W>
SM_INLINE void compute_eta_planned(const DesignMatrix& dm, const EtaPlan& ep,
                                   const double* __restrict__ beta,
                                   const double* __restrict__ offset, std::size_t row_beg,
                                   int count, double* __restrict__ eta) {
  const double b0 = ep.intercept_val;
  if (offset != nullptr) {
    const double* __restrict__ off = offset + row_beg;
    if (b0 == 0.0) {
      std::memcpy(eta, off, static_cast<std::size_t>(count) * sizeof(double));
    } else {
      int i = 0;
#if SM_HAVE_SIMD
      if constexpr (W >= 2) {
        using P = smkov::simd::pack<W>;
        const P vb0(b0);
        for (; i + W <= count; i += W) {
          (P::load(off + i) + vb0).store(eta + i);
        }
      }
#endif
      for (; i < count; ++i) {
        eta[i] = off[i] + b0;
      }
    }
  } else {
    std::fill_n(eta, count, b0);
  }

  // 4-way fused SIMD dense linear combination.
  const std::size_t nd = ep.dense_ptrs.size();
  std::size_t j = 0;
  for (; j + 4 <= nd; j += 4) {
    const double* __restrict__ c0 = ep.dense_ptrs[j] + row_beg;
    const double* __restrict__ c1 = ep.dense_ptrs[j + 1] + row_beg;
    const double* __restrict__ c2 = ep.dense_ptrs[j + 2] + row_beg;
    const double* __restrict__ c3 = ep.dense_ptrs[j + 3] + row_beg;
    const double b_0 = ep.dense_betas[j];
    const double b_1 = ep.dense_betas[j + 1];
    const double b_2 = ep.dense_betas[j + 2];
    const double b_3 = ep.dense_betas[j + 3];
    int i = 0;
#if SM_HAVE_SIMD
    if constexpr (W >= 2) {
      using P = smkov::simd::pack<W>;
      const P v0(b_0);
      const P v1(b_1);
      const P v2(b_2);
      const P v3(b_3);
      for (; i + W <= count; i += W) {
        P e = P::load(eta + i);
        e += P::load(c0 + i) * v0;
        e += P::load(c1 + i) * v1;
        e += P::load(c2 + i) * v2;
        e += P::load(c3 + i) * v3;
        e.store(eta + i);
      }
    }
#endif
    for (; i < count; ++i) {
      eta[i] += c0[i] * b_0 + c1[i] * b_1 + c2[i] * b_2 + c3[i] * b_3;
    }
  }
  for (; j < nd; ++j) {
    const double* __restrict__ c0 = ep.dense_ptrs[j] + row_beg;
    const double b_0 = ep.dense_betas[j];
    int i = 0;
#if SM_HAVE_SIMD
    if constexpr (W >= 2) {
      using P = smkov::simd::pack<W>;
      const P v0(b_0);
      for (; i + W <= count; i += W) {
        (P::load(eta + i) + P::load(c0 + i) * v0).store(eta + i);
      }
    }
#endif
    for (; i < count; ++i) {
      eta[i] += c0[i] * b_0;
    }
  }

  for (std::size_t k = 0; k < ep.nn_a.size(); ++k) {
    const double* __restrict__ ca = ep.nn_a[k] + row_beg;
    const double* __restrict__ cb = ep.nn_b[k] + row_beg;
    const double bk = ep.nn_betas[k];
    int i = 0;
#if SM_HAVE_SIMD
    if constexpr (W >= 2) {
      using P = smkov::simd::pack<W>;
      const P vb(bk);
      for (; i + W <= count; i += W) {
        (P::load(eta + i) + P::load(ca + i) * P::load(cb + i) * vb).store(eta + i);
      }
    }
#endif
    for (; i < count; ++i) {
      eta[i] += ca[i] * cb[i] * bk;
    }
  }

  for (const auto& cl : ep.cat_luts) {
    const std::int32_t* __restrict__ codes = cl.codes + row_beg;
    const double* __restrict__ lut = cl.lut.data();
    for (int i = 0; i < count; ++i) {
      eta[i] += lut[codes[i] - 1];
    }
  }

  for (const auto& ccl : ep.catcat_luts) {
    const std::int32_t* __restrict__ ca = ccl.codes_a + row_beg;
    const std::int32_t* __restrict__ cb = ccl.codes_b + row_beg;
    const double* __restrict__ lut = ccl.lut.data();
    const int na = ccl.n_levels_a;
    for (int i = 0; i < count; ++i) {
      eta[i] += lut[(cb[i] - 1) * na + (ca[i] - 1)];
    }
  }

  for (const auto& grp : ep.catnum_groups) {
    const std::int32_t* __restrict__ codes = grp.codes + row_beg;
    const double* __restrict__ luts = grp.luts.data();
    const std::size_t ns = grp.scales.size();
    if (ns == 1) {
      const double* __restrict__ sc0 = grp.scales[0] + row_beg;
      for (int i = 0; i < count; ++i) {
        eta[i] += sc0[i] * luts[codes[i] - 1];
      }
    } else {
      const double* sc_stack[32];
      std::vector<const double*> sc_heap;
      const double** sptrs = sc_stack;
      if (ns > 32) {
        sc_heap.resize(ns);
        sptrs = sc_heap.data();
      }
      for (std::size_t s = 0; s < ns; ++s) {
        sptrs[s] = grp.scales[s] + row_beg;
      }
      for (int i = 0; i < count; ++i) {
        const double* lrow = luts + static_cast<std::size_t>(codes[i] - 1) * ns;
        double acc = 0.0;
        for (std::size_t s = 0; s < ns; ++s) {
          acc += sptrs[s][i] * lrow[s];
        }
        eta[i] += acc;
      }
    }
  }

  for (std::size_t bi : ep.large_catcat_blocks) {
    const DesignBlock& blk = dm.blocks[bi];
    const double* bptr = beta + blk.col_offset;
    const std::int32_t* ca = blk.cat_codes + row_beg;
    const std::int32_t* cb = blk.cat_codes_b + row_beg;
    const int wa = blk.cat_width();
    const int wb = blk.cat_width_b();
    if (blk.is_fast_onehot() && blk.is_fast_onehot_b()) {
      for (int i = 0; i < count; ++i) {
        const int ia = blk.code_to_col(ca[i]);
        const int ib = blk.code_to_col_b(cb[i]);
        if (ia >= 0 && ib >= 0) {
          eta[i] += bptr[ib * wa + ia];
        }
      }
    } else {
      for (int i = 0; i < count; ++i) {
        const int la = ca[i] - 1;
        const int lb = cb[i] - 1;
        double acc = 0.0;
        for (int kb = 0; kb < wb; ++kb) {
          const double vb = blk.is_fast_onehot_b()
                                ? (blk.code_to_col_b(cb[i]) == kb ? 1.0 : 0.0)
                                : blk.contrasts_b[static_cast<std::size_t>(lb) * wb + kb];
          if (vb == 0.0) {
            continue;
          }
          for (int ka = 0; ka < wa; ++ka) {
            const double va = blk.is_fast_onehot()
                                  ? (blk.code_to_col(ca[i]) == ka ? 1.0 : 0.0)
                                  : blk.contrasts[static_cast<std::size_t>(la) * wa + ka];
            acc += va * vb * bptr[kb * wa + ka];
          }
        }
        eta[i] += acc;
      }
    }
  }

  for (std::size_t bi : ep.interaction_blocks) {
    const DesignBlock& blk = dm.blocks[bi];
    const double* __restrict__ bptr = beta + blk.col_offset;
    const auto& parts = blk.interaction_parts;
    bool all_onehot = true;
    int n_fac = 0;
    const std::int32_t* f_codes[kMaxInteractionParts];
    int f_ref[kMaxInteractionParts];
    int f_stride[kMaxInteractionParts];
    int num_idx = -1;
    int num_count = 0;
    int num_stride = 1;
    int stride = 1;
    for (std::size_t p = 0; p < parts.size(); ++p) {
      const InteractionPart& part = parts[p];
      const int w = part.width();
      if (part.is_factor()) {
        if (!part.contrasts.empty()) {
          all_onehot = false;
          break;
        }
        f_codes[n_fac] = part.codes + row_beg;
        f_ref[n_fac] = part.ref_level;
        f_stride[n_fac] = stride;
        ++n_fac;
      } else {
        ++num_count;
        if (num_count > 1) {
          all_onehot = false;
          break;
        }
        num_idx = static_cast<int>(p);
        num_stride = stride;
      }
      stride *= w;
    }
    if (all_onehot && num_count == 0) {
      for (int i = 0; i < count; ++i) {
        int col = 0;
        bool active = true;
        for (int f = 0; f < n_fac; ++f) {
          const int c = onehot_col(f_codes[f][i], f_ref[f]);
          if (c < 0) {
            active = false;
            break;
          }
          col += c * f_stride[f];
        }
        if (active) {
          eta[i] += bptr[col];
        }
      }
    } else if (all_onehot && num_count == 1) {
      const auto& cols = parts[static_cast<std::size_t>(num_idx)].columns;
      const int nw = static_cast<int>(cols.size());
      if (nw == 1) {
        const double* __restrict__ x0 = cols[0] + row_beg;
        for (int i = 0; i < count; ++i) {
          int col = 0;
          bool active = true;
          for (int f = 0; f < n_fac; ++f) {
            const int c = onehot_col(f_codes[f][i], f_ref[f]);
            if (c < 0) {
              active = false;
              break;
            }
            col += c * f_stride[f];
          }
          if (active) {
            eta[i] += x0[i] * bptr[col];
          }
        }
      } else {
        for (int i = 0; i < count; ++i) {
          int col = 0;
          bool active = true;
          for (int f = 0; f < n_fac; ++f) {
            const int c = onehot_col(f_codes[f][i], f_ref[f]);
            if (c < 0) {
              active = false;
              break;
            }
            col += c * f_stride[f];
          }
          if (active) {
            double acc = 0.0;
            const std::size_t r = row_beg + static_cast<std::size_t>(i);
            for (int j = 0; j < nw; ++j) {
              acc += cols[static_cast<std::size_t>(j)][r] * bptr[col + j * num_stride];
            }
            eta[i] += acc;
          }
        }
      }
    } else {
      for (int i = 0; i < count; ++i) {
        double acc = 0.0;
        visit_interaction_row<DesignRowUse::kDotProduct>(
            parts, row_beg + static_cast<std::size_t>(i), [&](int col) { acc += bptr[col]; },
            [&](int col, double x) { acc += x * bptr[col]; });
        eta[i] += acc;
      }
    }
  }
}

// ---- exact sufficient-statistics row compression ----------------------------

struct OwnedDesignData {
  DesignMatrix design;
  std::vector<std::vector<double>> num_storage;
  std::vector<std::vector<std::int32_t>> cat_storage;
  std::vector<double> y;
  std::vector<double> prior_w;
  std::vector<double> offset;
  bool has_offset = false;
  bool compressed = false;
  double deviance_const = 0.0;
};

SM_INLINE std::uint64_t mix64(std::uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}

SM_INLINE std::uint64_t hash_double(double v) {
  if (v == 0.0) {
    v = 0.0;  // Canonicalise -0.0 and +0.0.
  }
  std::uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return mix64(bits);
}

// Collect unique underlying raw numeric and categorical columns referenced by dm
// so row equality and compression never duplicate shared pointer views.
struct UniqueColumns {
  std::vector<const double*> num_ptrs;
  std::vector<const std::int32_t*> cat_ptrs;

  int add_num(const double* p) {
    for (std::size_t i = 0; i < num_ptrs.size(); ++i) {
      if (num_ptrs[i] == p) {
        return static_cast<int>(i);
      }
    }
    num_ptrs.push_back(p);
    return static_cast<int>(num_ptrs.size() - 1);
  }

  int add_cat(const std::int32_t* p) {
    for (std::size_t i = 0; i < cat_ptrs.size(); ++i) {
      if (cat_ptrs[i] == p) {
        return static_cast<int>(i);
      }
    }
    cat_ptrs.push_back(p);
    return static_cast<int>(cat_ptrs.size() - 1);
  }
};

inline UniqueColumns collect_unique_columns(const DesignMatrix& dm) {
  UniqueColumns cols;
  for (const DesignBlock& blk : dm.blocks) {
    for (const double* p : blk.num_cols) {
      cols.add_num(p);
    }
    for (const double* p : blk.num_cols_b) {
      cols.add_num(p);
    }
    if (blk.cat_codes != nullptr) {
      cols.add_cat(blk.cat_codes);
    }
    if (blk.cat_codes_b != nullptr) {
      cols.add_cat(blk.cat_codes_b);
    }
  }
  return cols;
}

inline std::uint64_t hash_row(const UniqueColumns& cols, const double* offset, bool include_offset,
                              std::size_t row) {
  std::uint64_t h = 0x9e3779b97f4a7c15ULL;
  for (std::size_t j = 0; j < cols.cat_ptrs.size(); ++j) {
    h = mix64(h ^ (static_cast<std::uint64_t>(cols.cat_ptrs[j][row]) + 0x9e3779b97f4a7c15ULL));
  }
  for (std::size_t j = 0; j < cols.num_ptrs.size(); ++j) {
    h = mix64(h ^ hash_double(cols.num_ptrs[j][row]));
  }
  if (include_offset && offset != nullptr) {
    h = mix64(h ^ hash_double(offset[row]));
  }
  return h;
}

inline bool rows_equal(const UniqueColumns& cols, const double* offset, bool include_offset,
                       std::size_t r1, std::size_t r2) {
  for (std::size_t j = 0; j < cols.cat_ptrs.size(); ++j) {
    if (cols.cat_ptrs[j][r1] != cols.cat_ptrs[j][r2]) {
      return false;
    }
  }
  for (std::size_t j = 0; j < cols.num_ptrs.size(); ++j) {
    if (cols.num_ptrs[j][r1] != cols.num_ptrs[j][r2]) {
      return false;
    }
  }
  if (include_offset && offset != nullptr && offset[r1] != offset[r2]) {
    return false;
  }
  return true;
}

// Attempt exact sufficient-statistics row compression.
// Returns true and fills `out` when compression yields a worthwhile reduction
// (or when `force == true` and any duplicates exist).
//
// Mathematical exactness:
//  - For any exponential-family GLM with identical covariates x and identical
//    offset o across rows i in group g, the log-likelihood, score, and Hessian
//    depend on the group only through W_g = sum(pw_i) and Y_g = sum(pw_i y_i) / W_g.
//    (NegBin with estimate_theta is skipped because the theta profile MLE needs
//    individual y_i counts in lgamma(y_i + theta).)
//  - For Poisson/QuasiPoisson with log link and ARBITRARY offsets o_i, writing
//    E_i = exp(o_i), the score and Hessian depend only on Y_sum = sum(pw_i y_i)
//    and E_sum = sum(pw_i E_i), giving an exact 1-row equivalent with pw = 1,
//    y = Y_sum, offset = log(E_sum)!
inline bool try_compress_rows(const DesignMatrix& dm, const double* y, const double* prior_w,
                              const double* offset, const FamilySpec& spec, bool force,
                              OwnedDesignData& out) {
  if (dm.n_rows < 256) {
    return false;
  }
  if (spec.family == FamilyKind::kNegBinomial && spec.estimate_theta) {
    return false;
  }
  const bool poisson_log_offset =
      offset != nullptr &&
      (spec.family == FamilyKind::kPoisson || spec.family == FamilyKind::kQuasiPoisson) &&
      spec.link == LinkKind::kLog;
  const bool include_offset_in_key = (offset != nullptr) && !poisson_log_offset;

  const UniqueColumns cols = collect_unique_columns(dm);

  // Fast 4096-row probe to avoid hashing overhead on fully continuous unique data.
  // Because of the birthday paradox, a dataset with 10,000 unique cells out of
  // 1,000,000 rows has ~82% unique rows in a 4,096-row sample, whereas truly
  // continuous unique data has ~100% unique rows. Accepting whenever collisions
  // reach >= 5% catches large actuarial tables while rejecting continuous data
  // in < 0.1 ms.
  if (!force) {
    const std::size_t probe_n = std::min<std::size_t>(dm.n_rows, 4096);
    const std::size_t probe_cap = 8192;
    std::vector<std::size_t> ptab(probe_cap, std::numeric_limits<std::size_t>::max());
    std::size_t probe_uniq = 0;
    const std::size_t step = dm.n_rows / probe_n;
    for (std::size_t k = 0; k < probe_n; ++k) {
      const std::size_t row = k * step;
      const std::uint64_t h = hash_row(cols, offset, include_offset_in_key, row);
      std::size_t slot = static_cast<std::size_t>(h) & (probe_cap - 1);
      bool found = false;
      while (ptab[slot] != std::numeric_limits<std::size_t>::max()) {
        if (rows_equal(cols, offset, include_offset_in_key, ptab[slot], row)) {
          found = true;
          break;
        }
        slot = (slot + 1) & (probe_cap - 1);
      }
      if (!found) {
        ptab[slot] = row;
        ++probe_uniq;
      }
    }
    if (probe_uniq * 100 > probe_n * 95) {
      return false;
    }
  }

  // Build full open-addressed hash table of unique covariate patterns.
  std::size_t cap = 1024;
  const std::size_t max_uniq =
      force ? dm.n_rows : std::max<std::size_t>(64, (dm.n_rows * 70) / 100);
  std::vector<std::uint32_t> table(cap, 0xffffffffu);
  std::vector<std::size_t> rep_row;
  std::vector<double> sum_w;
  std::vector<double> sum_wy;
  std::vector<double> sum_wexp;
  rep_row.reserve(std::min<std::size_t>(dm.n_rows, 65536));
  sum_w.reserve(rep_row.capacity());
  sum_wy.reserve(rep_row.capacity());
  if (poisson_log_offset) {
    sum_wexp.reserve(rep_row.capacity());
  }

  auto rehash = [&](std::size_t new_cap) {
    std::vector<std::uint32_t> next(new_cap, 0xffffffffu);
    const std::size_t mask = new_cap - 1;
    for (std::size_t gid = 0; gid < rep_row.size(); ++gid) {
      const std::uint64_t h = hash_row(cols, offset, include_offset_in_key, rep_row[gid]);
      std::size_t slot = static_cast<std::size_t>(h) & mask;
      while (next[slot] != 0xffffffffu) {
        slot = (slot + 1) & mask;
      }
      next[slot] = static_cast<std::uint32_t>(gid);
    }
    table.swap(next);
    cap = new_cap;
  };

  const double mu_ref =
      (spec.family == FamilyKind::kBinomial || spec.family == FamilyKind::kQuasiBinomial ||
       (spec.family == FamilyKind::kQuasi && spec.quasi_var_kind == 1))
          ? 0.5
          : 1.0;
  double dev_full_ref = 0.0;

  for (std::size_t i = 0; i < dm.n_rows; ++i) {
    const double wi = prior_w != nullptr ? prior_w[i] : 1.0;
    if (wi <= 0.0) {
      continue;
    }
    const std::uint64_t h = hash_row(cols, offset, include_offset_in_key, i);
    std::size_t slot = static_cast<std::size_t>(h) & (cap - 1);
    std::uint32_t gid = 0xffffffffu;
    while (table[slot] != 0xffffffffu) {
      const std::uint32_t cand = table[slot];
      if (rows_equal(cols, offset, include_offset_in_key, rep_row[cand], i)) {
        gid = cand;
        break;
      }
      slot = (slot + 1) & (cap - 1);
    }
    const double exp_off = poisson_log_offset ? smkov::math::exp(offset[i]) : 0.0;
    if (gid == 0xffffffffu) {
      if (rep_row.size() >= max_uniq) {
        return false;
      }
      if ((rep_row.size() + 1) * 10 >= cap * 7) {
        rehash(cap * 2);
        slot = static_cast<std::size_t>(h) & (cap - 1);
        while (table[slot] != 0xffffffffu) {
          slot = (slot + 1) & (cap - 1);
        }
      }
      gid = static_cast<std::uint32_t>(rep_row.size());
      table[slot] = gid;
      rep_row.push_back(i);
      sum_w.push_back(wi);
      sum_wy.push_back(wi * y[i]);
      if (poisson_log_offset) {
        sum_wexp.push_back(wi * exp_off);
      }
    } else {
      sum_w[gid] += wi;
      sum_wy[gid] += wi * y[i];
      if (poisson_log_offset) {
        sum_wexp[gid] += wi * exp_off;
      }
    }
    dev_full_ref += wi * unit_deviance(spec, y[i], poisson_log_offset ? exp_off : mu_ref);
  }

  const std::size_t m = rep_row.size();
  if (m == 0 || m >= dm.n_rows) {
    return false;
  }

  // Materialise compressed columns (size m << n_rows).
  out.num_storage.resize(cols.num_ptrs.size());
  for (std::size_t j = 0; j < cols.num_ptrs.size(); ++j) {
    out.num_storage[j].resize(m);
    const double* src = cols.num_ptrs[j];
    double* dst = out.num_storage[j].data();
    for (std::size_t g = 0; g < m; ++g) {
      dst[g] = src[rep_row[g]];
    }
  }
  out.cat_storage.resize(cols.cat_ptrs.size());
  for (std::size_t j = 0; j < cols.cat_ptrs.size(); ++j) {
    out.cat_storage[j].resize(m);
    const std::int32_t* src = cols.cat_ptrs[j];
    std::int32_t* dst = out.cat_storage[j].data();
    for (std::size_t g = 0; g < m; ++g) {
      dst[g] = src[rep_row[g]];
    }
  }

  out.y.resize(m);
  out.prior_w.resize(m);
  out.has_offset = (offset != nullptr);
  if (out.has_offset) {
    out.offset.resize(m);
  }

  if (poisson_log_offset) {
    for (std::size_t g = 0; g < m; ++g) {
      out.prior_w[g] = 1.0;
      out.y[g] = sum_wy[g];
      out.offset[g] = std::log(std::max(sum_wexp[g], kMachEps));
    }
  } else {
    for (std::size_t g = 0; g < m; ++g) {
      out.prior_w[g] = sum_w[g];
      out.y[g] = sum_wy[g] / sum_w[g];
      if (out.has_offset) {
        out.offset[g] = offset[rep_row[g]];
      }
    }
  }

  // Exact deviance offset: sum_i pw_i * d(y_i, mu_0) - sum_g pw_g * d(y_g, mu_0)
  // is mathematically independent of mu for every exponential-family GLM!
  // `dev_full_ref` was accumulated in the first pass above (reusing exp(offset[i])).
  double dev_comp_ref = 0.0;
  if (poisson_log_offset) {
    for (std::size_t g = 0; g < m; ++g) {
      dev_comp_ref += unit_deviance(spec, out.y[g], sum_wexp[g]);
    }
  } else {
    for (std::size_t g = 0; g < m; ++g) {
      dev_comp_ref += out.prior_w[g] * unit_deviance(spec, out.y[g], mu_ref);
    }
  }
  out.deviance_const = dev_full_ref - dev_comp_ref;

  out.design = dm;
  out.design.n_rows = m;
  for (DesignBlock& blk : out.design.blocks) {
    for (const double*& p : blk.num_cols) {
      const int idx = static_cast<int>(std::find(cols.num_ptrs.begin(), cols.num_ptrs.end(), p) -
                                       cols.num_ptrs.begin());
      p = out.num_storage[static_cast<std::size_t>(idx)].data();
    }
    for (const double*& p : blk.num_cols_b) {
      const int idx = static_cast<int>(std::find(cols.num_ptrs.begin(), cols.num_ptrs.end(), p) -
                                       cols.num_ptrs.begin());
      p = out.num_storage[static_cast<std::size_t>(idx)].data();
    }
    if (blk.cat_codes != nullptr) {
      const int idx =
          static_cast<int>(std::find(cols.cat_ptrs.begin(), cols.cat_ptrs.end(), blk.cat_codes) -
                           cols.cat_ptrs.begin());
      blk.cat_codes = out.cat_storage[static_cast<std::size_t>(idx)].data();
    }
    if (blk.cat_codes_b != nullptr) {
      const int idx =
          static_cast<int>(std::find(cols.cat_ptrs.begin(), cols.cat_ptrs.end(), blk.cat_codes_b) -
                           cols.cat_ptrs.begin());
      blk.cat_codes_b = out.cat_storage[static_cast<std::size_t>(idx)].data();
    }
  }
  out.compressed = true;
  return true;
}

// Conditional zero-overhead centring of ill-centred dense numeric columns and
// exact power-of-2 column scaling of extreme-magnitude numeric columns.
// Normal well-scaled, well-centred designs pay only a 256-row strided probe and
// allocate nothing.
struct CentredDesignData {
  DesignMatrix design;
  std::vector<std::vector<double>> shifted_cols;
  std::vector<double> col_shifts;
  std::vector<double> col_scales;
  bool has_shifts = false;
  bool has_scales = false;
  bool active = false;
};

inline bool is_unit_intercept_column(const DesignMatrix& dm, int intercept_col) {
  for (const DesignBlock& blk : dm.blocks) {
    if (intercept_col < blk.col_offset || intercept_col >= blk.col_offset + blk.n_cols) {
      continue;
    }
    if (blk.kind == BlockKind::kIntercept) {
      return true;
    }
    if (blk.kind == BlockKind::kDense) {
      const double* col = blk.num_cols[static_cast<std::size_t>(intercept_col - blk.col_offset)];
      for (std::size_t i = 0; i < dm.n_rows; ++i) {
        if (col[i] != 1.0) {
          return false;
        }
      }
      return true;
    }
    return false;
  }
  return false;
}

inline double extreme_power2_scale(double max_abs) {
  constexpr double kScaleHi = 1e8;
  constexpr double kScaleLo = 1e-8;
  if (!(max_abs > 0.0) || !std::isfinite(max_abs)) {
    return 1.0;
  }
  if (max_abs <= kScaleHi && max_abs >= kScaleLo) {
    return 1.0;
  }
  int exp2 = 0;
  (void)std::frexp(max_abs, &exp2);
  const double s = std::ldexp(1.0, -exp2);
  return (std::isfinite(s) && s > 0.0) ? s : 1.0;
}

inline double column_max_abs(const double* src, const double* prior_w, std::size_t n,
                             int threads = 1) {
  const int team = threading::memory_team(threads, n);
  if (team <= 1) {
    double max_abs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      if (prior_w != nullptr && prior_w[i] <= 0.0) {
        continue;
      }
      const double a = std::fabs(src[i]);
      if (a > max_abs) {
        max_abs = a;
      }
    }
    return max_abs;
  }
  std::vector<double> partial(static_cast<std::size_t>(team), 0.0);
  threading::for_static(team, n, [&](int tid, std::size_t beg, std::size_t end) {
    double loc = 0.0;
    for (std::size_t i = beg; i < end; ++i) {
      if (prior_w != nullptr && prior_w[i] <= 0.0) {
        continue;
      }
      const double a = std::fabs(src[i]);
      if (a > loc) {
        loc = a;
      }
    }
    partial[static_cast<std::size_t>(tid)] = loc;
  });
  return *std::max_element(partial.begin(), partial.end());
}

inline bool maybe_centre_dense_columns(const DesignMatrix& dm, const double* prior_w,
                                       bool intercept_penalised, CentredDesignData& out,
                                       bool force_full_scan = false, int threads = 1) {
  out.active = false;
  out.has_shifts = false;
  out.has_scales = false;
  out.col_shifts.clear();
  out.col_scales.clear();
  out.shifted_cols.clear();
  if (dm.n_rows < 1 || dm.n_cols < 1) {
    return false;
  }

  constexpr double kShiftToSdThreshold = 100.0;
  const std::size_t n = dm.n_rows;
  const std::size_t probe_n = std::min<std::size_t>(n, 256);
  const std::size_t stride = std::max<std::size_t>(1, n / probe_n);
  const bool can_centre_any = dm.has_intercept && dm.intercept_col >= 0 &&
                              dm.intercept_col < dm.n_cols && !intercept_penalised && n >= 2;

  struct DenseCandidate {
    std::size_t block_idx = 0;
    int local_col = 0;
    int global_col = 0;
    bool want_centre = false;
    bool want_scale = false;
    double probe_mean = 0.0;
  };
  struct ScaleTarget {
    std::size_t block_idx = 0;
    int local_col = 0;
    bool second_num = false;
    int interaction_part = -1;
  };
  std::vector<DenseCandidate> dense_cands;
  std::vector<ScaleTarget> scale_targets;

  auto probe_col = [&](const double* col, bool check_centre, bool& want_centre, bool& want_scale,
                       double& probe_mean_out) {
    want_centre = false;
    want_scale = false;
    probe_mean_out = 0.0;
    double p_max = 0.0;
    std::size_t cnt = 0;
    if (force_full_scan) {
      p_max = column_max_abs(col, prior_w, n);
      cnt = n;
    } else {
      for (std::size_t i = 0; i < n && cnt < probe_n; i += stride) {
        if (prior_w != nullptr && prior_w[i] <= 0.0) {
          continue;
        }
        ++cnt;
        const double a = std::fabs(col[i]);
        if (a > p_max) {
          p_max = a;
        }
      }
    }
    if (cnt == 0 || !(p_max > 0.0)) {
      return;
    }
    if (extreme_power2_scale(p_max) != 1.0) {
      want_scale = true;
    }
    if (!check_centre || cnt < 2) {
      return;
    }
    // Scale by an exact power of 2 before Welford so |x| ~ 1e200 never overflows m2.
    int exp2 = 0;
    (void)std::frexp(p_max, &exp2);
    const double s_probe = std::ldexp(1.0, -exp2);
    double mean = 0.0;
    double m2 = 0.0;
    std::size_t k = 0;
    for (std::size_t i = 0; i < n && k < probe_n; i += stride) {
      if (prior_w != nullptr && prior_w[i] <= 0.0) {
        continue;
      }
      ++k;
      const double x = col[i] * s_probe;
      const double delta = x - mean;
      mean += delta / static_cast<double>(k);
      m2 += delta * (x - mean);
    }
    if (k < 2) {
      return;
    }
    const double sd = std::sqrt(std::max(0.0, m2 / static_cast<double>(k - 1)));
    if (std::fabs(mean) > kShiftToSdThreshold * sd && std::fabs(mean) > 0.0) {
      want_centre = true;
      probe_mean_out = std::ldexp(mean, exp2);
    }
  };

  bool any_centre_cand = false;
  for (std::size_t bi = 0; bi < dm.blocks.size(); ++bi) {
    const DesignBlock& blk = dm.blocks[bi];
    if (blk.kind == BlockKind::kDense) {
      for (int j = 0; j < blk.n_cols; ++j) {
        const int col_idx = blk.col_offset + j;
        if (col_idx == dm.intercept_col) {
          continue;
        }
        bool wc = false;
        bool ws = false;
        double pm = 0.0;
        probe_col(blk.num_cols[static_cast<std::size_t>(j)], can_centre_any, wc, ws, pm);
        if (wc || ws) {
          dense_cands.push_back(DenseCandidate{bi, j, col_idx, wc, ws, pm});
          if (wc) {
            any_centre_cand = true;
          }
        }
      }
    } else if (blk.kind == BlockKind::kCatNum) {
      for (int nj = 0; nj < static_cast<int>(blk.num_cols.size()); ++nj) {
        bool wc = false;
        bool ws = false;
        double pm = 0.0;
        probe_col(blk.num_cols[static_cast<std::size_t>(nj)], false, wc, ws, pm);
        if (ws) {
          scale_targets.push_back(ScaleTarget{bi, nj, false, -1});
        }
      }
    } else if (blk.kind == BlockKind::kNumNum) {
      for (int j = 0; j < blk.n_cols; ++j) {
        bool wc = false;
        bool ws_a = false;
        bool ws_b = false;
        double pm = 0.0;
        probe_col(blk.num_cols[static_cast<std::size_t>(j)], false, wc, ws_a, pm);
        probe_col(blk.num_cols_b[static_cast<std::size_t>(j)], false, wc, ws_b, pm);
        if (ws_a) {
          scale_targets.push_back(ScaleTarget{bi, j, false, -1});
        }
        if (ws_b) {
          scale_targets.push_back(ScaleTarget{bi, j, true, -1});
        }
      }
    } else if (blk.kind == BlockKind::kInteraction) {
      for (int pi = 0; pi < static_cast<int>(blk.interaction_parts.size()); ++pi) {
        const InteractionPart& part = blk.interaction_parts[static_cast<std::size_t>(pi)];
        if (part.is_factor()) {
          continue;
        }
        for (int cj = 0; cj < static_cast<int>(part.columns.size()); ++cj) {
          bool wc = false;
          bool ws = false;
          double pm = 0.0;
          probe_col(part.columns[static_cast<std::size_t>(cj)], false, wc, ws, pm);
          if (ws) {
            scale_targets.push_back(ScaleTarget{bi, cj, false, pi});
          }
        }
      }
    }
  }

  if (dense_cands.empty() && scale_targets.empty()) {
    return false;
  }

  const bool unit_intercept =
      any_centre_cand ? is_unit_intercept_column(dm, dm.intercept_col) : false;

  out.design = dm;
  out.col_shifts.assign(static_cast<std::size_t>(dm.n_cols), 0.0);
  out.col_scales.assign(static_cast<std::size_t>(dm.n_cols), 1.0);

  struct ScaledPtrCache {
    const double* raw = nullptr;
    const double* scaled = nullptr;
    double factor = 1.0;
  };
  std::vector<ScaledPtrCache> scaled_cache;

  auto get_or_scale_ptr = [&](const double* src, double& factor_out) -> const double* {
    for (const auto& entry : scaled_cache) {
      if (entry.raw == src) {
        factor_out = entry.factor;
        return entry.scaled;
      }
    }
    const double full_max = column_max_abs(src, prior_w, n, threads);
    const double s = extreme_power2_scale(full_max);
    if (s == 1.0) {
      scaled_cache.push_back(ScaledPtrCache{src, src, 1.0});
      factor_out = 1.0;
      return src;
    }
    out.shifted_cols.push_back(threading::make_zeros(n, threads));
    double* dst = out.shifted_cols.back().data();
    const int team = threading::memory_team(threads, n);
    threading::for_static(team, n, [&](int, std::size_t beg, std::size_t end) {
      for (std::size_t i = beg; i < end; ++i) {
        dst[i] = src[i] * s;
      }
    });
    scaled_cache.push_back(ScaledPtrCache{src, dst, s});
    factor_out = s;
    return dst;
  };

  for (const DenseCandidate& cand : dense_cands) {
    const double* src =
        dm.blocks[cand.block_idx].num_cols[static_cast<std::size_t>(cand.local_col)];
    bool did_centre = false;
    if (cand.want_centre && unit_intercept) {
      const double full_max = column_max_abs(src, prior_w, n, threads);
      int exp2 = 0;
      (void)std::frexp(full_max > 0.0 ? full_max : 1.0, &exp2);
      const double s_norm = std::ldexp(1.0, -exp2);
      const double m0 = cand.probe_mean * s_norm;
      double sw = 0.0;
      double s_d = 0.0;
      double s_d2 = 0.0;
      const int team = threading::memory_team(threads, n);
      if (team <= 1) {
        for (std::size_t i = 0; i < n; ++i) {
          const double wi = prior_w != nullptr ? prior_w[i] : 1.0;
          if (wi <= 0.0) {
            continue;
          }
          const double d = src[i] * s_norm - m0;
          sw += wi;
          s_d += wi * d;
          s_d2 += wi * d * d;
        }
      } else {
        std::vector<double> p_sw(static_cast<std::size_t>(team), 0.0);
        std::vector<double> p_sd(static_cast<std::size_t>(team), 0.0);
        std::vector<double> p_sd2(static_cast<std::size_t>(team), 0.0);
        threading::for_static(team, n, [&](int tid, std::size_t beg, std::size_t end) {
          double l_sw = 0.0, l_sd = 0.0, l_sd2 = 0.0;
          for (std::size_t i = beg; i < end; ++i) {
            const double wi = prior_w != nullptr ? prior_w[i] : 1.0;
            if (wi <= 0.0) {
              continue;
            }
            const double d = src[i] * s_norm - m0;
            l_sw += wi;
            l_sd += wi * d;
            l_sd2 += wi * d * d;
          }
          p_sw[static_cast<std::size_t>(tid)] = l_sw;
          p_sd[static_cast<std::size_t>(tid)] = l_sd;
          p_sd2[static_cast<std::size_t>(tid)] = l_sd2;
        });
        for (int t = 0; t < team; ++t) {
          sw += p_sw[static_cast<std::size_t>(t)];
          s_d += p_sd[static_cast<std::size_t>(t)];
          s_d2 += p_sd2[static_cast<std::size_t>(t)];
        }
      }
      if (sw > 0.0) {
        const double mean_off = s_d / sw;
        const double scaled_mean = m0 + mean_off;
        const double scaled_var = std::max(0.0, s_d2 / sw - mean_off * mean_off);
        const double scaled_sd = std::sqrt(scaled_var);
        const double full_mean = std::ldexp(scaled_mean, exp2);
        if (std::isfinite(full_mean) && std::fabs(scaled_mean) > kShiftToSdThreshold * scaled_sd &&
            full_mean != 0.0) {
          out.shifted_cols.push_back(threading::make_zeros(n, threads));
          double* dst = out.shifted_cols.back().data();
          double post_max = 0.0;
          if (team <= 1) {
            for (std::size_t i = 0; i < n; ++i) {
              const double v = src[i] - full_mean;
              dst[i] = v;
              if (prior_w == nullptr || prior_w[i] > 0.0) {
                const double a = std::fabs(v);
                if (a > post_max) {
                  post_max = a;
                }
              }
            }
          } else {
            std::vector<double> p_max(static_cast<std::size_t>(team), 0.0);
            threading::for_static(team, n, [&](int tid, std::size_t beg, std::size_t end) {
              double lmax = 0.0;
              for (std::size_t i = beg; i < end; ++i) {
                const double v = src[i] - full_mean;
                dst[i] = v;
                if (prior_w == nullptr || prior_w[i] > 0.0) {
                  const double a = std::fabs(v);
                  if (a > lmax) {
                    lmax = a;
                  }
                }
              }
              p_max[static_cast<std::size_t>(tid)] = lmax;
            });
            post_max = *std::max_element(p_max.begin(), p_max.end());
          }
          out.col_shifts[static_cast<std::size_t>(cand.global_col)] = full_mean;
          out.has_shifts = true;
          const double s_post = extreme_power2_scale(post_max);
          if (s_post != 1.0) {
            threading::for_static(team, n, [&](int, std::size_t beg, std::size_t end) {
              for (std::size_t i = beg; i < end; ++i) {
                dst[i] *= s_post;
              }
            });
            out.col_scales[static_cast<std::size_t>(cand.global_col)] = s_post;
            out.has_scales = true;
          }
          out.design.blocks[cand.block_idx].num_cols[static_cast<std::size_t>(cand.local_col)] =
              dst;
          out.active = true;
          did_centre = true;
        }
      }
    }
    if (!did_centre && cand.want_scale) {
      double s = 1.0;
      const double* ptr = get_or_scale_ptr(src, s);
      if (s != 1.0) {
        out.design.blocks[cand.block_idx].num_cols[static_cast<std::size_t>(cand.local_col)] = ptr;
        out.col_scales[static_cast<std::size_t>(cand.global_col)] = s;
        out.has_scales = true;
        out.active = true;
      }
    }
  }

  for (const ScaleTarget& tgt : scale_targets) {
    DesignBlock& blk = out.design.blocks[tgt.block_idx];
    if (blk.kind == BlockKind::kCatNum) {
      const double* src =
          dm.blocks[tgt.block_idx].num_cols[static_cast<std::size_t>(tgt.local_col)];
      double s = 1.0;
      const double* ptr = get_or_scale_ptr(src, s);
      if (s != 1.0) {
        blk.num_cols[static_cast<std::size_t>(tgt.local_col)] = ptr;
        const int cw = blk.cat_width();
        const int n_num = static_cast<int>(blk.num_cols.size());
        for (int c = 0; c < cw; ++c) {
          const int gcol = blk.col_offset + blk.catnum_local_col(tgt.local_col, c, cw, n_num);
          out.col_scales[static_cast<std::size_t>(gcol)] = s;
        }
        out.has_scales = true;
        out.active = true;
      }
    } else if (blk.kind == BlockKind::kNumNum) {
      const double* src =
          tgt.second_num
              ? dm.blocks[tgt.block_idx].num_cols_b[static_cast<std::size_t>(tgt.local_col)]
              : dm.blocks[tgt.block_idx].num_cols[static_cast<std::size_t>(tgt.local_col)];
      double s = 1.0;
      const double* ptr = get_or_scale_ptr(src, s);
      if (s != 1.0) {
        const int gcol = blk.col_offset + tgt.local_col;
        const double next_scale = out.col_scales[static_cast<std::size_t>(gcol)] * s;
        if (std::isfinite(next_scale) && next_scale > 0.0) {
          if (tgt.second_num) {
            blk.num_cols_b[static_cast<std::size_t>(tgt.local_col)] = ptr;
          } else {
            blk.num_cols[static_cast<std::size_t>(tgt.local_col)] = ptr;
          }
          out.col_scales[static_cast<std::size_t>(gcol)] = next_scale;
          out.has_scales = true;
          out.active = true;
        }
      }
    } else if (blk.kind == BlockKind::kInteraction && tgt.interaction_part >= 0) {
      const int pi = tgt.interaction_part;
      const double* src = dm.blocks[tgt.block_idx]
                              .interaction_parts[static_cast<std::size_t>(pi)]
                              .columns[static_cast<std::size_t>(tgt.local_col)];
      double s = 1.0;
      const double* ptr = get_or_scale_ptr(src, s);
      if (s != 1.0) {
        int stride_m = 1;
        for (int q = 0; q < pi; ++q) {
          stride_m *= blk.interaction_parts[static_cast<std::size_t>(q)].width();
        }
        const int w_m = blk.interaction_parts[static_cast<std::size_t>(pi)].width();
        bool all_valid = true;
        for (int lc = 0; lc < blk.n_cols; ++lc) {
          if ((lc / stride_m) % w_m == tgt.local_col) {
            const double next_scale =
                out.col_scales[static_cast<std::size_t>(blk.col_offset + lc)] * s;
            if (!std::isfinite(next_scale) || !(next_scale > 0.0)) {
              all_valid = false;
              break;
            }
          }
        }
        if (all_valid) {
          blk.interaction_parts[static_cast<std::size_t>(pi)]
              .columns[static_cast<std::size_t>(tgt.local_col)] = ptr;
          for (int lc = 0; lc < blk.n_cols; ++lc) {
            if ((lc / stride_m) % w_m == tgt.local_col) {
              out.col_scales[static_cast<std::size_t>(blk.col_offset + lc)] *= s;
            }
          }
          out.has_scales = true;
          out.active = true;
        }
      }
    }
  }

  return out.active;
}

}  // namespace detail

// Detect whether a column-major (n_levels x n_cols) contrast matrix is exact
// standard treatment coding (one all-zero reference row, identity on the
// remaining n_levels - 1 rows). Returns the 0-based reference row index if so,
// or -1 otherwise.
inline int classify_treatment_contrast(const double* col_major_mat, int n_levels, int n_cols) {
  if (col_major_mat == nullptr || n_levels < 2 || n_cols != n_levels - 1) {
    return -1;
  }
  int zero_row = -1;
  for (int r = 0; r < n_levels; ++r) {
    double row_abs = 0.0;
    for (int c = 0; c < n_cols; ++c) {
      row_abs += std::fabs(col_major_mat[static_cast<std::size_t>(c) * n_levels + r]);
    }
    if (row_abs == 0.0) {
      if (zero_row >= 0) {
        return -1;
      }
      zero_row = r;
    }
  }
  if (zero_row < 0) {
    return -1;
  }
  int sub_row = 0;
  for (int r = 0; r < n_levels; ++r) {
    if (r == zero_row) {
      continue;
    }
    for (int c = 0; c < n_cols; ++c) {
      const double v = col_major_mat[static_cast<std::size_t>(c) * n_levels + r];
      const double expected = (sub_row == c) ? 1.0 : 0.0;
      if (v != expected) {
        return -1;
      }
    }
    ++sub_row;
  }
  return zero_row;
}

}  // namespace glm
}  // namespace smkov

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

#endif  // SMKOV_GLM_DESIGN_H
