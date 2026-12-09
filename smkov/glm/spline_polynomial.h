// Piecewise polynomial form of spline basis columns for expression lowering.

#ifndef SMKOV_DETAIL_GLM_SPLINE_POLYNOMIAL_H
#define SMKOV_DETAIL_GLM_SPLINE_POLYNOMIAL_H

#include <limits>

#include <smkov/glm/prep_design.h>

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

#endif  // SMKOV_DETAIL_GLM_SPLINE_POLYNOMIAL_H
