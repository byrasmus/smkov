// Spline derivatives and natural-basis projection for polynomial lowering.

#ifndef SMKOV_GLM_DETAIL_GLM_PREP_DESIGN_H
#define SMKOV_GLM_DETAIL_GLM_PREP_DESIGN_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include <smkov/glm/prep.h>

namespace smkov {
namespace glm {

namespace detail {

// Evaluate the `ord` non-zero B-spline derivatives of order `deriv` (0 <= deriv < ord)
// at scalar `x` on knot vector `aknots[0..m-1]`. Returns starting column index `col0`.
inline int eval_deboor_deriv_scratch(const double* aknots, int m, int ord, int deriv, double x,
                                     double* out, double* scratch) {
  int curs = ord;
  if (x >= aknots[m - ord]) {
    curs = m - ord;
  } else {
    int lo = ord;
    int hi = m - ord;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (aknots[mid] <= x) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    curs = lo;
  }

  const int r0 = ord - deriv;
  double* b = scratch;
  double* deltal = b + ord;
  double* deltar = deltal + ord;
  double* next_b = deltar + ord;
  b[0] = 1.0;
  for (int r = 1; r < r0; ++r) {
    deltar[r - 1] = aknots[curs + r - 1] - x;
    deltal[r - 1] = x - aknots[curs - r];
    double saved = 0.0;
    for (int j = 0; j < r; ++j) {
      const double denom = deltar[j] + deltal[r - 1 - j];
      const double term = denom != 0.0 ? b[j] / denom : 0.0;
      b[j] = saved + deltar[j] * term;
      saved = deltal[r - 1 - j] * term;
    }
    b[r] = saved;
  }

  for (int k = r0 + 1; k <= ord; ++k) {
    const double scale = static_cast<double>(k - 1);
    for (int j = 0; j < k; ++j) {
      double val = 0.0;
      if (j > 0) {
        const double denom = aknots[curs + j - 1] - aknots[curs - k + j];
        if (denom != 0.0) {
          val += b[j - 1] / denom;
        }
      }
      if (j < k - 1) {
        const double denom = aknots[curs + j] - aknots[curs - k + j + 1];
        if (denom != 0.0) {
          val -= b[j] / denom;
        }
      }
      next_b[j] = scale * val;
    }
    for (int j = 0; j < k; ++j) {
      b[j] = next_b[j];
    }
  }

  for (int j = 0; j < ord; ++j) {
    out[j] = b[j];
  }
  return curs - ord;
}

inline int eval_deboor_deriv(const double* aknots, int m, int ord, int deriv, double x,
                             double* out) {
  if (ord < 1 || deriv < 0 || deriv >= ord || ord > m / 2) {
    fail("internal: invalid arguments to eval_deboor_deriv().");
  }
  if (ord <= kMaxSplineOrd) {
    double scratch[4 * kMaxSplineOrd];
    return eval_deboor_deriv_scratch(aknots, m, ord, deriv, x, out, scratch);
  }
  std::vector<double> scratch(4 * static_cast<std::size_t>(ord));
  return eval_deboor_deriv_scratch(aknots, m, ord, deriv, x, out, scratch.data());
}

inline std::vector<double> make_augmented_knots(const double* iknots, int n_iknots, double b_lo,
                                                double b_hi, int ord) {
  std::vector<double> aknots;
  aknots.reserve(static_cast<std::size_t>(2 * ord + n_iknots));
  for (int i = 0; i < ord; ++i) {
    aknots.push_back(b_lo);
    aknots.push_back(b_hi);
  }
  for (int i = 0; i < n_iknots; ++i) {
    aknots.push_back(iknots[i]);
  }
  std::sort(aknots.begin(), aknots.end());
  return aknots;
}

// Compute the K x (K - 2) natural-spline QR nullspace projection matching R's
// `t(qr.qty(qr(t(const)), diag(K)))[, -(1:2)]` using LINPACK dqrdc2 Householder
// reflection signs so basis columns and coefficients agree with splines::ns().
inline void natural_spline_qr_projection(const double* c0, const double* c1, int k,
                                         std::vector<double>& proj_row_major) {
  if (k < 3) {
    fail("internal: natural spline requires at least 3 raw basis columns.");
  }
  // Column 0 of A = c0, column 1 of A = c1 (both length k).
  std::vector<double> v0(c0, c0 + k);
  std::vector<double> a1(c1, c1 + k);

  double nrm0 = 0.0;
  for (int i = 0; i < k; ++i) {
    nrm0 += v0[static_cast<std::size_t>(i)] * v0[static_cast<std::size_t>(i)];
  }
  nrm0 = std::sqrt(nrm0);
  if (!(nrm0 > 0.0)) {
    fail("internal: degenerate natural spline boundary constraint.");
  }
  const double alpha0 = (v0[0] < 0.0) ? -nrm0 : nrm0;
  for (int i = 0; i < k; ++i) {
    v0[static_cast<std::size_t>(i)] /= alpha0;
  }
  v0[0] += 1.0;
  const double tau0 = v0[0];

  // Apply H0 to a1.
  double dot01 = 0.0;
  for (int i = 0; i < k; ++i) {
    dot01 += v0[static_cast<std::size_t>(i)] * a1[static_cast<std::size_t>(i)];
  }
  const double s01 = -dot01 / tau0;
  for (int i = 0; i < k; ++i) {
    a1[static_cast<std::size_t>(i)] += s01 * v0[static_cast<std::size_t>(i)];
  }

  // Householder vector v1 on rows 1..k-1 of a1.
  std::vector<double> v1(static_cast<std::size_t>(k - 1));
  double nrm1 = 0.0;
  for (int i = 1; i < k; ++i) {
    const double val = a1[static_cast<std::size_t>(i)];
    v1[static_cast<std::size_t>(i - 1)] = val;
    nrm1 += val * val;
  }
  nrm1 = std::sqrt(nrm1);
  if (!(nrm1 > 0.0)) {
    fail("internal: rank-deficient natural spline boundary constraints.");
  }
  const double alpha1 = (v1[0] < 0.0) ? -nrm1 : nrm1;
  for (int i = 0; i < k - 1; ++i) {
    v1[static_cast<std::size_t>(i)] /= alpha1;
  }
  v1[0] += 1.0;
  const double tau1 = v1[0];

  // Column c of Q[:, 2..k-1] is H0 * H1 * e_{c + 2}.
  const int ncol_out = k - 2;
  proj_row_major.assign(static_cast<std::size_t>(k) * static_cast<std::size_t>(ncol_out), 0.0);
  std::vector<double> col(static_cast<std::size_t>(k), 0.0);
  for (int c = 0; c < ncol_out; ++c) {
    std::fill(col.begin(), col.end(), 0.0);
    col[static_cast<std::size_t>(c + 2)] = 1.0;
    // Apply H1 on rows 1..k-1:
    const double s1 = -v1[static_cast<std::size_t>(c + 1)] / tau1;
    for (int i = 1; i < k; ++i) {
      col[static_cast<std::size_t>(i)] += s1 * v1[static_cast<std::size_t>(i - 1)];
    }
    // Apply H0 on rows 0..k-1:
    double d0 = 0.0;
    for (int i = 0; i < k; ++i) {
      d0 += v0[static_cast<std::size_t>(i)] * col[static_cast<std::size_t>(i)];
    }
    const double s0 = -d0 / tau0;
    for (int i = 0; i < k; ++i) {
      col[static_cast<std::size_t>(i)] += s0 * v0[static_cast<std::size_t>(i)];
    }
    for (int i = 0; i < k; ++i) {
      proj_row_major[static_cast<std::size_t>(i) * ncol_out + c] = col[static_cast<std::size_t>(i)];
    }
  }
}

inline std::vector<double> natural_spline_projection(const std::vector<double>& aknots, double b_lo,
                                                     double b_hi, int shift) {
  const int m = static_cast<int>(aknots.size());
  const int n_raw = m - 4;
  const int k = n_raw - shift;
  const int ncol_out = k - 2;
  if (ncol_out < 1) {
    fail("internal: natural spline basis has zero columns.");
  }

  // Second derivatives at b_lo and b_hi.
  std::vector<double> c_lo(static_cast<std::size_t>(k), 0.0);
  std::vector<double> c_hi(static_cast<std::size_t>(k), 0.0);
  double b[4];
  const int col_lo = detail::eval_deboor_deriv(aknots.data(), m, 4, 2, b_lo, b);
  for (int j = 0; j < 4; ++j) {
    const int idx = col_lo + j - shift;
    if (idx >= 0 && idx < k) {
      c_lo[static_cast<std::size_t>(idx)] = b[j];
    }
  }
  const int col_hi = detail::eval_deboor_deriv(aknots.data(), m, 4, 2, b_hi, b);
  for (int j = 0; j < 4; ++j) {
    const int idx = col_hi + j - shift;
    if (idx >= 0 && idx < k) {
      c_hi[static_cast<std::size_t>(idx)] = b[j];
    }
  }

  std::vector<double> proj_eff;
  detail::natural_spline_qr_projection(c_lo.data(), c_hi.data(), k, proj_eff);

  std::vector<double> proj(static_cast<std::size_t>(n_raw) * static_cast<std::size_t>(ncol_out),
                           0.0);
  for (int r = 0; r < k; ++r) {
    std::copy_n(proj_eff.data() + static_cast<std::size_t>(r) * ncol_out, ncol_out,
                proj.data() + static_cast<std::size_t>(r + shift) * ncol_out);
  }
  return proj;
}

inline void projected_spline_derivative(const std::vector<double>& aknots,
                                        const std::vector<double>& projection, int columns,
                                        double pivot, int derivative, double* output) {
  double values[4];
  const int first = eval_deboor_deriv(aknots.data(), static_cast<int>(aknots.size()), 4, derivative,
                                      pivot, values);
  for (int j = 0; j < 4; ++j) {
    const double* row = projection.data() + static_cast<std::size_t>(first + j) * columns;
    for (int col = 0; col < columns; ++col) {
      output[col] += values[j] * row[col];
    }
  }
}

inline std::vector<double> bspline_taylor(const std::vector<double>& knots, int order, int shift,
                                          double pivot) {
  const int knot_count = static_cast<int>(knots.size());
  const int columns = knot_count - order - shift;
  std::vector<double> coefficients(static_cast<std::size_t>(order) * columns, 0.0);
  std::vector<double> values(static_cast<std::size_t>(order));
  double inverse_factorial = 1.0;
  for (int derivative = 0; derivative < order; ++derivative) {
    if (derivative > 1) {
      inverse_factorial /= static_cast<double>(derivative);
    }
    const int first =
        eval_deboor_deriv(knots.data(), knot_count, order, derivative, pivot, values.data()) -
        shift;
    for (int j = std::max(0, -first); j < order; ++j) {
      coefficients[static_cast<std::size_t>(derivative) * columns + first + j] =
          values[j] * inverse_factorial;
    }
  }
  return coefficients;
}

}  // namespace detail

}  // namespace glm
}  // namespace smkov

#endif  // SMKOV_GLM_DETAIL_GLM_PREP_DESIGN_H
