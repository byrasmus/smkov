// Stable P x P linear algebra for GLM IRLS, rank detection, and L1/L2 penalties.
//
// Implements diagonal equilibration, complete-pivoted Cholesky factorisation
// with exact rank-deficiency detection and Jacobi symmetric SVD fallback for
// borderline numerical rank, Householder QR factor uncentring, damped fallback
// for ill-conditioned steps, and active-set cyclic coordinate descent for
// proximal Newton L1/L2 (Elastic Net) regularisation.

#ifndef SMKOV_GLM_LINALG_H
#define SMKOV_GLM_LINALG_H

#include <smkov/base/parallel.h>
#include <smkov/base/simd.h>
#include <smkov/cpu/plugin.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

namespace smkov::glm::detail {

// Keep multiplication order for callers that previously accumulated src * scale.
template <int W, bool ScaleFirst = true>
SM_INLINE void axpy_row(double* __restrict__ dst, const double* __restrict__ src, double scale,
                        int size) {
  int col = 0;
#if SM_HAVE_SIMD
  if constexpr (W >= 2) {
    using Pack = smkov::simd::pack<W>;
    const Pack packed_scale(scale);
    for (; col + W <= size; col += W) {
      const Pack values = Pack::load(src + col);
      const Pack scaled = ScaleFirst ? packed_scale * values : values * packed_scale;
      (Pack::load(dst + col) + scaled).store(dst + col);
    }
  }
#endif
  for (; col < size; ++col) {
    dst[col] += ScaleFirst ? scale * src[col] : src[col] * scale;
  }
}

}  // namespace smkov::glm::detail

namespace smkov {
namespace glm {
namespace detail {

struct PivotedCholResult {
  int p = 0;
  int rank = 0;
  // Upper-triangular factor R stored row-major in a p x p buffer.
  // Only the leading rank rows are used, with R^T R = P^T H P over those rows.
  std::vector<double> r_mat;
  // 0-based column permutation: pivot[k] is the original column placed at k.
  std::vector<int> pivot;
  bool needed_damping = false;
  bool used_svd_fallback = false;
  bool had_nonfinite = false;
  // Equilibrated conditioning diagnostics populated by pivoted_cholesky() at zero cost:
  // used by run_irls_driver() to detect when normal equations H = X^T W X lose digits
  // and switch to streaming Tall-Skinny QR (kappa(X) instead of kappa(X)^2).
  int n_nonzero_cols = 0;
  double min_eq_pivot = 1.0;
  double max_rejected_eq_pivot = 0.0;
  // Cached equilibrated eigendecomposition when used_svd_fallback is true so
  // the linear solve reuses it without a second O(p^3) decomposition.
  std::vector<double> svd_scale;
  std::vector<double> svd_evals;
  std::vector<double> svd_evecs;
};

// Reconstruct the unpermuted Gram matrix from the active rows of the QR factor.
inline void reconstruct_gram(const PivotedCholResult& chol, double* gram) {
  const int p = chol.p;
  std::fill_n(gram, static_cast<std::size_t>(p) * p, 0.0);
  for (int row = 0; row < chol.rank; ++row) {
    const double* r = chol.r_mat.data() + static_cast<std::size_t>(row) * p;
    for (int i = row; i < p; ++i) {
      const auto original_i = static_cast<std::size_t>(chol.pivot[static_cast<std::size_t>(i)]);
      for (int j = i; j < p; ++j) {
        const auto original_j = static_cast<std::size_t>(chol.pivot[static_cast<std::size_t>(j)]);
        gram[original_i * p + original_j] += r[i] * r[j];
        if (original_i != original_j) {
          gram[original_j * p + original_i] += r[i] * r[j];
        }
      }
    }
  }
}

// Symmetric eigendecomposition via Householder tridiagonalisation (tred2) and
// implicit Wilkinson-shift QL (tql2), O(p^3). Returns eigenvalues in `evals`
// (length p) and orthonormal eigenvectors as columns of `evecs` (row-major p x p:
// column k is evecs[i * p + k]), satisfying A = V diag(evals) V^T.
inline void symmetric_tridiag_eigen(const double* a_sym, int p, std::vector<double>& evals,
                                    std::vector<double>& evecs) {
  const auto pp = static_cast<std::size_t>(p);
  evals.assign(pp, 0.0);
  evecs.assign(a_sym, a_sym + pp * pp);
  if (p <= 0) {
    return;
  }
  if (p == 1) {
    evals[0] = evecs[0];
    evecs[0] = 1.0;
    return;
  }

  std::vector<double> e(pp, 0.0);

  // 1. Householder reduction of symmetric matrix to tridiagonal form.
  for (int i = p - 1; i > 0; --i) {
    const int l = i - 1;
    double h = 0.0;
    double scale = 0.0;
    if (l > 0) {
      for (int k = 0; k <= l; ++k) {
        scale += std::fabs(evecs[static_cast<std::size_t>(i) * pp + k]);
      }
      if (scale == 0.0) {
        e[static_cast<std::size_t>(i)] = evecs[static_cast<std::size_t>(i) * pp + l];
      } else {
        const double inv_scale = 1.0 / scale;
        for (int k = 0; k <= l; ++k) {
          evecs[static_cast<std::size_t>(i) * pp + k] *= inv_scale;
          const double v = evecs[static_cast<std::size_t>(i) * pp + k];
          h += v * v;
        }
        double f = evecs[static_cast<std::size_t>(i) * pp + l];
        double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
        e[static_cast<std::size_t>(i)] = scale * g;
        h -= f * g;
        evecs[static_cast<std::size_t>(i) * pp + l] = f - g;
        f = 0.0;
        const double inv_h = 1.0 / h;
        for (int j = 0; j <= l; ++j) {
          evecs[static_cast<std::size_t>(j) * pp + i] =
              evecs[static_cast<std::size_t>(i) * pp + j] * inv_h;
          g = 0.0;
          for (int k = 0; k <= j; ++k) {
            g += evecs[static_cast<std::size_t>(j) * pp + k] *
                 evecs[static_cast<std::size_t>(i) * pp + k];
          }
          for (int k = j + 1; k <= l; ++k) {
            g += evecs[static_cast<std::size_t>(k) * pp + j] *
                 evecs[static_cast<std::size_t>(i) * pp + k];
          }
          e[static_cast<std::size_t>(j)] = g * inv_h;
          f += e[static_cast<std::size_t>(j)] * evecs[static_cast<std::size_t>(i) * pp + j];
        }
        const double hh = f / (h + h);
        for (int j = 0; j <= l; ++j) {
          f = evecs[static_cast<std::size_t>(i) * pp + j];
          g = e[static_cast<std::size_t>(j)] - hh * f;
          e[static_cast<std::size_t>(j)] = g;
          for (int k = 0; k <= j; ++k) {
            evecs[static_cast<std::size_t>(j) * pp + k] -=
                (f * e[static_cast<std::size_t>(k)] +
                 g * evecs[static_cast<std::size_t>(i) * pp + k]);
          }
        }
      }
    } else {
      e[static_cast<std::size_t>(i)] = evecs[static_cast<std::size_t>(i) * pp + l];
    }
    evals[static_cast<std::size_t>(i)] = h;
  }
  evals[0] = 0.0;
  e[0] = 0.0;

  // 2. Accumulate orthogonal Householder transformations into `evecs`.
  for (int i = 0; i < p; ++i) {
    if (evals[static_cast<std::size_t>(i)] != 0.0) {
      for (int j = 0; j < i; ++j) {
        double g = 0.0;
        for (int k = 0; k < i; ++k) {
          g += evecs[static_cast<std::size_t>(i) * pp + k] *
               evecs[static_cast<std::size_t>(k) * pp + j];
        }
        for (int k = 0; k < i; ++k) {
          evecs[static_cast<std::size_t>(k) * pp + j] -=
              g * evecs[static_cast<std::size_t>(k) * pp + i];
        }
      }
    }
    evals[static_cast<std::size_t>(i)] = evecs[static_cast<std::size_t>(i) * pp + i];
    evecs[static_cast<std::size_t>(i) * pp + i] = 1.0;
    for (int j = 0; j < i; ++j) {
      evecs[static_cast<std::size_t>(j) * pp + i] = 0.0;
      evecs[static_cast<std::size_t>(i) * pp + j] = 0.0;
    }
  }

  // 3. Implicit Wilkinson-shift QL algorithm on tridiagonal (evals, e).
  for (int i = 1; i < p; ++i) {
    e[static_cast<std::size_t>(i - 1)] = e[static_cast<std::size_t>(i)];
  }
  e[pp - 1] = 0.0;

  constexpr double kEps = 2.2204460492503131e-16;
  double f = 0.0;
  double tst1 = 0.0;
  for (int l = 0; l < p; ++l) {
    tst1 = std::max(tst1, std::fabs(evals[static_cast<std::size_t>(l)]) +
                              std::fabs(e[static_cast<std::size_t>(l)]));
    int m = l;
    while (m < p - 1 && std::fabs(e[static_cast<std::size_t>(m)]) > kEps * tst1) {
      ++m;
    }
    if (m > l) {
      int iter = 0;
      do {
        if (++iter > 50) {
          break;
        }
        double g = evals[static_cast<std::size_t>(l)];
        double p_val =
            (evals[static_cast<std::size_t>(l + 1)] - g) / (2.0 * e[static_cast<std::size_t>(l)]);
        double r = std::hypot(p_val, 1.0);
        if (p_val < 0.0) {
          r = -r;
        }
        evals[static_cast<std::size_t>(l)] = e[static_cast<std::size_t>(l)] / (p_val + r);
        evals[static_cast<std::size_t>(l + 1)] = e[static_cast<std::size_t>(l)] * (p_val + r);
        const double dl1 = evals[static_cast<std::size_t>(l + 1)];
        double h = g - evals[static_cast<std::size_t>(l)];
        for (int i = l + 2; i < p; ++i) {
          evals[static_cast<std::size_t>(i)] -= h;
        }
        f += h;

        // Implicit QL transformation.
        p_val = evals[static_cast<std::size_t>(m)];
        double c = 1.0;
        double c2 = 1.0;
        double c3 = 1.0;
        const double el1 = e[static_cast<std::size_t>(l + 1)];
        double s = 0.0;
        double s2 = 0.0;
        for (int i = m - 1; i >= l; --i) {
          c3 = c2;
          c2 = c;
          s2 = s;
          g = c * e[static_cast<std::size_t>(i)];
          h = c * p_val;
          r = std::hypot(p_val, e[static_cast<std::size_t>(i)]);
          e[static_cast<std::size_t>(i + 1)] = s * r;
          s = e[static_cast<std::size_t>(i)] / r;
          c = p_val / r;
          p_val = c * evals[static_cast<std::size_t>(i)] - s * g;
          evals[static_cast<std::size_t>(i + 1)] =
              h + s * (c * g + s * evals[static_cast<std::size_t>(i)]);
          for (int k = 0; k < p; ++k) {
            double* row = evecs.data() + static_cast<std::size_t>(k) * pp;
            const double z1 = row[i + 1];
            const double z0 = row[i];
            row[i + 1] = s * z0 + c * z1;
            row[i] = c * z0 - s * z1;
          }
        }
        p_val = -s * s2 * c3 * el1 * e[static_cast<std::size_t>(l)] / dl1;
        e[static_cast<std::size_t>(l)] = s * p_val;
        evals[static_cast<std::size_t>(l)] = c * p_val;
      } while (std::fabs(e[static_cast<std::size_t>(l)]) > kEps * tst1);
    }
    evals[static_cast<std::size_t>(l)] += f;
    e[static_cast<std::size_t>(l)] = 0.0;
  }
}

// Minimum-norm truncated-SVD solve using a cached equilibrated eigendecomposition.
inline int solve_cached_svd(const PivotedCholResult& chol, const double* rhs, double tol,
                            double* delta_out) {
  const int p = chol.p;
  std::fill_n(delta_out, p, 0.0);
  if (p <= 0 || chol.svd_evals.size() != static_cast<std::size_t>(p)) {
    return 0;
  }
  const auto pp = static_cast<std::size_t>(p);
  std::vector<double> rhs_eq(pp, 0.0);
  for (int i = 0; i < p; ++i) {
    const double si = chol.svd_scale[static_cast<std::size_t>(i)];
    if (si > 0.0) {
      rhs_eq[static_cast<std::size_t>(i)] = rhs[i] / si;
    }
  }
  double max_eval = 0.0;
  for (int k = 0; k < p; ++k) {
    const double lam = chol.svd_evals[static_cast<std::size_t>(k)];
    if (lam > max_eval && std::isfinite(lam)) {
      max_eval = lam;
    }
  }
  if (max_eval <= 0.0) {
    return 0;
  }
  const double cutoff = tol * std::max(1.0, max_eval);
  int svd_rank = 0;
  std::vector<double> sol_eq(pp, 0.0);
  for (int k = 0; k < p; ++k) {
    const double lam = chol.svd_evals[static_cast<std::size_t>(k)];
    if (lam <= cutoff || !std::isfinite(lam)) {
      continue;
    }
    ++svd_rank;
    double proj = 0.0;
    for (int i = 0; i < p; ++i) {
      proj += chol.svd_evecs[static_cast<std::size_t>(i) * pp + k] *
              rhs_eq[static_cast<std::size_t>(i)];
    }
    const double coeff = proj / lam;
    for (int i = 0; i < p; ++i) {
      sol_eq[static_cast<std::size_t>(i)] +=
          coeff * chol.svd_evecs[static_cast<std::size_t>(i) * pp + k];
    }
  }
  for (int i = 0; i < p; ++i) {
    const double si = chol.svd_scale[static_cast<std::size_t>(i)];
    if (si > 0.0) {
      delta_out[i] = sol_eq[static_cast<std::size_t>(i)] / si;
    }
  }
  return svd_rank;
}

// Minimum-norm truncated-SVD (symmetric eigendecomposition) solve for H * delta = rhs
// in equilibrated coordinates. Used only as a fallback when Cholesky encounters
// borderline numerical rank or a non-finite step.
inline int solve_symmetric_svd(const double* h_mat, const double* rhs, int p, double tol,
                               double* delta_out) {
  std::fill_n(delta_out, p, 0.0);
  if (p <= 0) {
    return 0;
  }
  const auto pp = static_cast<std::size_t>(p);
  std::vector<double> scale(pp, 0.0);
  double max_diag = 0.0;
  for (int j = 0; j < p; ++j) {
    const double d = h_mat[static_cast<std::size_t>(j) * pp + j];
    if (d > max_diag && std::isfinite(d)) {
      max_diag = d;
    }
  }
  if (max_diag <= 0.0 || !std::isfinite(max_diag)) {
    return 0;
  }
  // Equilibrate each positive diagonal column independently so extreme scale
  // differences across columns never mask valid smaller-scale predictors.
  for (int j = 0; j < p; ++j) {
    const double d = h_mat[static_cast<std::size_t>(j) * pp + j];
    if (d > 0.0 && std::isfinite(d)) {
      scale[static_cast<std::size_t>(j)] = std::sqrt(d);
    }
  }

  std::vector<double> a_mat(pp * pp, 0.0);
  std::vector<double> rhs_eq(pp, 0.0);
  for (int i = 0; i < p; ++i) {
    const double si = scale[static_cast<std::size_t>(i)];
    if (si <= 0.0) {
      continue;
    }
    a_mat[static_cast<std::size_t>(i) * pp + i] = 1.0;
    rhs_eq[static_cast<std::size_t>(i)] = rhs[i] / si;
    for (int j = i + 1; j < p; ++j) {
      const double sj = scale[static_cast<std::size_t>(j)];
      if (sj <= 0.0) {
        continue;
      }
      const double val = (h_mat[static_cast<std::size_t>(i) * pp + j] / si) / sj;
      a_mat[static_cast<std::size_t>(i) * pp + j] = val;
      a_mat[static_cast<std::size_t>(j) * pp + i] = val;
    }
  }

  std::vector<double> evals;
  std::vector<double> evecs;
  symmetric_tridiag_eigen(a_mat.data(), p, evals, evecs);

  double max_eval = 0.0;
  for (int k = 0; k < p; ++k) {
    if (evals[static_cast<std::size_t>(k)] > max_eval &&
        std::isfinite(evals[static_cast<std::size_t>(k)])) {
      max_eval = evals[static_cast<std::size_t>(k)];
    }
  }
  if (max_eval <= 0.0) {
    return 0;
  }
  const double cutoff = tol * std::max(1.0, max_eval);
  int svd_rank = 0;
  std::vector<double> sol_eq(pp, 0.0);
  for (int k = 0; k < p; ++k) {
    const double lam = evals[static_cast<std::size_t>(k)];
    if (lam <= cutoff || !std::isfinite(lam)) {
      continue;
    }
    ++svd_rank;
    double proj = 0.0;
    for (int i = 0; i < p; ++i) {
      proj += evecs[static_cast<std::size_t>(i) * pp + k] * rhs_eq[static_cast<std::size_t>(i)];
    }
    const double coeff = proj / lam;
    for (int i = 0; i < p; ++i) {
      sol_eq[static_cast<std::size_t>(i)] += coeff * evecs[static_cast<std::size_t>(i) * pp + k];
    }
  }
  for (int i = 0; i < p; ++i) {
    const double si = scale[static_cast<std::size_t>(i)];
    if (si > 0.0) {
      delta_out[i] = sol_eq[static_cast<std::size_t>(i)] / si;
    }
  }
  return svd_rank;
}

// Cache-friendly column-major dot helpers for pivoted_cholesky (contiguously walks r = 0..k-1).
#if SM_HAVE_SIMD
template <int W>
SM_INLINE double chol_hsum(const smkov::simd::pack<W>& v) {
  alignas(64) double lanes[W];
  v.store(lanes);
  double total = 0.0;
  for (int i = 0; i < W; ++i) {
    total += lanes[i];
  }
  return total;
}
#endif

template <int W>
SM_INLINE double chol_dot_simd(const double* __restrict__ a, const double* __restrict__ b, int k) {
  int r = 0;
  double sum = 0.0;
#if SM_HAVE_SIMD
  if constexpr (W > 1) {
    using Pack = smkov::simd::pack<W>;
    Pack acc0(0.0);
    Pack acc1(0.0);
    for (; r + 2 * W <= k; r += 2 * W) {
      acc0 = acc0 + Pack::load(a + r) * Pack::load(b + r);
      acc1 = acc1 + Pack::load(a + r + W) * Pack::load(b + r + W);
    }
    for (; r + W <= k; r += W) {
      acc0 = acc0 + Pack::load(a + r) * Pack::load(b + r);
    }
    sum = chol_hsum<W>(acc0 + acc1);
  }
#endif
  for (; r < k; ++r) {
    sum += a[r] * b[r];
  }
  return sum;
}

template <int W>
SM_INLINE void chol_update_block(const double* __restrict__ a_row, const double* __restrict__ rk,
                                 double* __restrict__ r_col, const int* __restrict__ pivot,
                                 double* __restrict__ diag_rem, int p, int k, int j_beg, int j_end,
                                 double inv_r_kk) {
  int j = j_beg;
#if SM_HAVE_SIMD
  if constexpr (W > 1) {
    using Pack = smkov::simd::pack<W>;
    for (; j + 4 <= j_end; j += 4) {
      const double* c0 = r_col + static_cast<std::size_t>(j + 0) * p;
      const double* c1 = r_col + static_cast<std::size_t>(j + 1) * p;
      const double* c2 = r_col + static_cast<std::size_t>(j + 2) * p;
      const double* c3 = r_col + static_cast<std::size_t>(j + 3) * p;
      Pack s0(0.0), s1(0.0), s2(0.0), s3(0.0);
      int r = 0;
      for (; r + W <= k; r += W) {
        const Pack rv = Pack::load(rk + r);
        s0 = s0 + rv * Pack::load(c0 + r);
        s1 = s1 + rv * Pack::load(c1 + r);
        s2 = s2 + rv * Pack::load(c2 + r);
        s3 = s3 + rv * Pack::load(c3 + r);
      }
      double d0 = chol_hsum<W>(s0);
      double d1 = chol_hsum<W>(s1);
      double d2 = chol_hsum<W>(s2);
      double d3 = chol_hsum<W>(s3);
      for (; r < k; ++r) {
        const double rv = rk[r];
        d0 += rv * c0[r];
        d1 += rv * c1[r];
        d2 += rv * c2[r];
        d3 += rv * c3[r];
      }
      const double ds[4] = {d0, d1, d2, d3};
      for (int m = 0; m < 4; ++m) {
        const int jm = j + m;
        const int pj = pivot[jm];
        const double r_kj = (a_row[pj] - ds[m]) * inv_r_kk;
        r_col[static_cast<std::size_t>(jm) * p + k] = r_kj;
        diag_rem[pj] -= r_kj * r_kj;
      }
    }
  }
#endif
  for (; j < j_end; ++j) {
    const int pj = pivot[j];
    const double* cj = r_col + static_cast<std::size_t>(j) * p;
    const double dot = chol_dot_simd<W>(rk, cj, k);
    const double r_kj = (a_row[pj] - dot) * inv_r_kk;
    r_col[static_cast<std::size_t>(j) * p + k] = r_kj;
    diag_rem[pj] -= r_kj * r_kj;
  }
}

#if SM_HAVE_SIMD && SM_X86_AVX512_DISPATCH
__attribute__((target("avx512f,avx512dq,avx512vl,fma"))) inline void chol_update_block_avx512(
    const double* __restrict__ a_row, const double* __restrict__ rk, double* __restrict__ r_col,
    const int* __restrict__ pivot, double* __restrict__ diag_rem, int p, int k, int j_beg,
    int j_end, double inv_r_kk) {
  chol_update_block<8>(a_row, rk, r_col, pivot, diag_rem, p, k, j_beg, j_end, inv_r_kk);
}
#endif

#if SM_HAVE_SIMD && SM_X86_DISPATCH
__attribute__((target("avx2,fma"))) inline void chol_update_block_avx2(
    const double* __restrict__ a_row, const double* __restrict__ rk, double* __restrict__ r_col,
    const int* __restrict__ pivot, double* __restrict__ diag_rem, int p, int k, int j_beg,
    int j_end, double inv_r_kk) {
  chol_update_block<4>(a_row, rk, r_col, pivot, diag_rem, p, k, j_beg, j_end, inv_r_kk);
}
#endif

inline bool equilibrate_gram(const double* h_mat, int p, double ridge_add, PivotedCholResult& res,
                             std::vector<double>& scale, std::vector<double>& a_mat,
                             std::vector<double>& diag_rem) {
  scale.assign(static_cast<std::size_t>(p), 0.0);
  double max_diag = 0.0;
  int n_nonzero = 0;
  for (int j = 0; j < p; ++j) {
    const double d = h_mat[static_cast<std::size_t>(j) * p + j] + ridge_add;
    if (!std::isfinite(d)) {
      res.had_nonfinite = true;
      return false;
    }
    if (d > max_diag) {
      max_diag = d;
    }
    if (d > 0.0) {
      scale[static_cast<std::size_t>(j)] = std::sqrt(d);
      ++n_nonzero;
    }
  }
  if (max_diag <= 0.0) {
    return false;
  }
  res.n_nonzero_cols = n_nonzero;

  a_mat.assign(static_cast<std::size_t>(p) * static_cast<std::size_t>(p), 0.0);
  diag_rem.assign(static_cast<std::size_t>(p), 0.0);
  for (int i = 0; i < p; ++i) {
    const double si = scale[static_cast<std::size_t>(i)];
    if (si <= 0.0) {
      continue;
    }
    a_mat[static_cast<std::size_t>(i) * p + i] = 1.0;
    diag_rem[static_cast<std::size_t>(i)] = 1.0;
    for (int j = i + 1; j < p; ++j) {
      const double sj = scale[static_cast<std::size_t>(j)];
      if (sj <= 0.0) {
        continue;
      }
      const double raw = h_mat[static_cast<std::size_t>(i) * p + j];
      const double val = (raw / si) / sj;
      if (!std::isfinite(val)) {
        res.had_nonfinite = true;
        return false;
      }
      a_mat[static_cast<std::size_t>(i) * p + j] = val;
      a_mat[static_cast<std::size_t>(j) * p + i] = val;
    }
  }
  return true;
}

inline void unscale_cholesky_r(PivotedCholResult& res, const std::vector<double>& scale,
                               const std::vector<double>& r_col, int p) {
  for (int j = 0; j < p; ++j) {
    const int pj = res.pivot[static_cast<std::size_t>(j)];
    const double sj = scale[static_cast<std::size_t>(pj)];
    const double* cj = r_col.data() + static_cast<std::size_t>(j) * p;
    const int i_end = std::min(res.rank, j + 1);
    for (int i = 0; i < i_end; ++i) {
      res.r_mat[static_cast<std::size_t>(i) * p + j] = cj[i] * sj;
    }
  }
}

// Complete-pivoted Cholesky on equilibrated symmetric PSD matrix H (p x p,
// row-major, upper triangle read). Columns with zero or linearly dependent
// diagonal after equilibration are pushed to the tail and excluded from rank.
// When any pivot falls in the borderline band around `tol`, symmetric Jacobi
// eigendecomposition verifies the numerical rank at zero cost on normal fits.
inline PivotedCholResult pivoted_cholesky(const double* h_mat, int p, double tol = 1e-11,
                                          double ridge_add = 0.0) {
  PivotedCholResult res;
  res.p = p;
  res.rank = 0;
  res.r_mat.assign(static_cast<std::size_t>(p) * static_cast<std::size_t>(p), 0.0);
  res.pivot.resize(static_cast<std::size_t>(p));
  std::iota(res.pivot.begin(), res.pivot.end(), 0);

  if (p <= 0) {
    return res;
  }

  std::vector<double> scale;
  std::vector<double> a_mat;
  std::vector<double> diag_rem;
  if (!equilibrate_gram(h_mat, p, ridge_add, res, scale, a_mat, diag_rem)) {
    return res;
  }

  // Working upper-triangular factor in column-major order: r_col[j * p + r] = R_eq(r, j).
  // Contiguous columns enable SIMD 4-column dot products and contiguous pivot swaps.
  std::vector<double> r_col(static_cast<std::size_t>(p) * static_cast<std::size_t>(p), 0.0);
  double min_accepted = std::numeric_limits<double>::infinity();
  double max_rejected = 0.0;
#if SM_HAVE_SIMD && SM_X86_AVX512_DISPATCH
  const bool use_avx512 = smkov::detail::cpu_has_avx512();
#endif
#if SM_HAVE_SIMD && SM_X86_DISPATCH
  const bool use_avx2 = smkov::detail::cpu_has_avx2_fma();
#endif
  const int chol_threads = (p >= 256) ? std::max(1, smkov::threading::max_threads()) : 1;

  for (int k = 0; k < p; ++k) {
    int best = k;
    double best_val = diag_rem[static_cast<std::size_t>(res.pivot[static_cast<std::size_t>(k)])];
    for (int j = k + 1; j < p; ++j) {
      const double cand =
          diag_rem[static_cast<std::size_t>(res.pivot[static_cast<std::size_t>(j)])];
      if (cand > best_val) {
        best_val = cand;
        best = j;
      }
    }
    if (best_val <= tol || !std::isfinite(best_val)) {
      if (std::isfinite(best_val) && best_val > max_rejected) {
        max_rejected = best_val;
      }
      break;
    }
    if (best_val < min_accepted) {
      min_accepted = best_val;
    }
    if (best != k) {
      std::swap(res.pivot[static_cast<std::size_t>(k)], res.pivot[static_cast<std::size_t>(best)]);
      if (k > 0) {
        std::swap_ranges(r_col.data() + static_cast<std::size_t>(k) * p,
                         r_col.data() + static_cast<std::size_t>(k) * p + k,
                         r_col.data() + static_cast<std::size_t>(best) * p);
      }
    }

    const int pk = res.pivot[static_cast<std::size_t>(k)];
    const double r_kk = std::sqrt(best_val);
    double* rk = r_col.data() + static_cast<std::size_t>(k) * p;
    rk[k] = r_kk;
    const double inv_r_kk = 1.0 / r_kk;
    const double* a_row = a_mat.data() + static_cast<std::size_t>(pk) * p;
    const int rem = p - (k + 1);
    if (rem > 0) {
      auto run_range = [&](int j_beg, int j_end) {
#if SM_HAVE_SIMD && SM_X86_AVX512_DISPATCH
        if (use_avx512) {
          chol_update_block_avx512(a_row, rk, r_col.data(), res.pivot.data(), diag_rem.data(), p, k,
                                   j_beg, j_end, inv_r_kk);
          return;
        }
#endif
#if SM_HAVE_SIMD && SM_X86_DISPATCH
        if (use_avx2) {
          chol_update_block_avx2(a_row, rk, r_col.data(), res.pivot.data(), diag_rem.data(), p, k,
                                 j_beg, j_end, inv_r_kk);
          return;
        }
#endif
        chol_update_block<SM_NATIVE_WIDTH>(a_row, rk, r_col.data(), res.pivot.data(),
                                           diag_rem.data(), p, k, j_beg, j_end, inv_r_kk);
      };
      if (chol_threads > 1 && rem >= 128 && k >= 64) {
        const int team = std::min(chol_threads, rem / 32);
        smkov::threading::for_static(
            team, rem, [&](int, int beg, int end) { run_range(k + 1 + beg, k + 1 + end); });
      } else {
        run_range(k + 1, p);
      }
    }
    res.rank = k + 1;
  }

  res.min_eq_pivot = std::isfinite(min_accepted) ? min_accepted : 0.0;
  res.max_rejected_eq_pivot = max_rejected;

  // Borderline-rank SVD verification: triggers only when a pivot lands near
  // `tol` (0 ns overhead on well-conditioned or clearly collinear designs).
  if (ridge_add == 0.0 && tol > 0.0 && p >= 2 && p <= 512) {
    const double ambig_lo = tol * 1e-3;
    const double ambig_hi = std::min(1e-4, tol * 1e3);
    if (min_accepted <= ambig_hi || max_rejected > ambig_lo) {
      std::vector<double> evals;
      std::vector<double> evecs;
      symmetric_tridiag_eigen(a_mat.data(), p, evals, evecs);
      double max_eval = 0.0;
      for (int k = 0; k < p; ++k) {
        if (evals[static_cast<std::size_t>(k)] > max_eval &&
            std::isfinite(evals[static_cast<std::size_t>(k)])) {
          max_eval = evals[static_cast<std::size_t>(k)];
        }
      }
      if (max_eval > 0.0) {
        const double cutoff = tol * std::max(1.0, max_eval);
        int svd_rank = 0;
        double min_eval_kept = std::numeric_limits<double>::infinity();
        double max_eval_rej = 0.0;
        for (int k = 0; k < p; ++k) {
          const double ev = evals[static_cast<std::size_t>(k)];
          if (!std::isfinite(ev)) {
            continue;
          }
          if (ev > cutoff) {
            ++svd_rank;
            min_eval_kept = std::min(min_eval_kept, ev / max_eval);
          } else if (ev > 0.0) {
            max_eval_rej = std::max(max_eval_rej, ev / max_eval);
          }
        }
        if (std::isfinite(min_eval_kept)) {
          res.min_eq_pivot = std::min(res.min_eq_pivot, min_eval_kept);
        }
        res.max_rejected_eq_pivot = std::max(res.max_rejected_eq_pivot, max_eval_rej);
        res.used_svd_fallback = true;
        res.svd_scale = scale;
        res.svd_evals = std::move(evals);
        res.svd_evecs = std::move(evecs);
        if (svd_rank < res.rank) {
          res.rank = svd_rank;
        }
      }
    }
  }

  unscale_cholesky_r(res, scale, r_col, p);
  return res;
}

// Left-to-right LINPACK dqrdc2-order Cholesky on equilibrated symmetric PSD matrix H.
// Preserves formula order of active columns while rotating zero/collinear columns to the
// back, keeping trailing R_12 exact for uncentring and aliased-effect projection.
inline PivotedCholResult dqrdc2_cholesky(const double* h_mat, int p, double tol = 1e-11,
                                         double ridge_add = 0.0) {
  PivotedCholResult res;
  res.p = p;
  res.rank = 0;
  res.r_mat.assign(static_cast<std::size_t>(p) * static_cast<std::size_t>(p), 0.0);
  res.pivot.resize(static_cast<std::size_t>(p));
  std::iota(res.pivot.begin(), res.pivot.end(), 0);

  if (p <= 0) {
    return res;
  }

  std::vector<double> scale;
  std::vector<double> a_mat;
  std::vector<double> diag_rem;
  if (!equilibrate_gram(h_mat, p, ridge_add, res, scale, a_mat, diag_rem)) {
    return res;
  }

  std::vector<double> r_col(static_cast<std::size_t>(p) * static_cast<std::size_t>(p), 0.0);
  std::vector<double> tmp_col(static_cast<std::size_t>(p), 0.0);
  double min_accepted = std::numeric_limits<double>::infinity();
  double max_rejected = 0.0;
#if SM_HAVE_SIMD && SM_X86_AVX512_DISPATCH
  const bool use_avx512 = smkov::detail::cpu_has_avx512();
#endif
#if SM_HAVE_SIMD && SM_X86_DISPATCH
  const bool use_avx2 = smkov::detail::cpu_has_avx2_fma();
#endif
  const int chol_threads = (p >= 256) ? std::max(1, smkov::threading::max_threads()) : 1;

  int k_rem = p;
  for (int k = 0; k < k_rem; ++k) {
    while (k < k_rem) {
      const int pk = res.pivot[static_cast<std::size_t>(k)];
      const double d = diag_rem[static_cast<std::size_t>(pk)];
      if (scale[static_cast<std::size_t>(pk)] > 0.0 && std::isfinite(d) && d > tol) {
        if (d < min_accepted) {
          min_accepted = d;
        }
        break;
      }
      if (std::isfinite(d) && d > 0.0 && d > max_rejected) {
        max_rejected = d;
      }
      const int dropped_piv = res.pivot[static_cast<std::size_t>(k)];
      for (int j = k; j < p - 1; ++j) {
        res.pivot[static_cast<std::size_t>(j)] = res.pivot[static_cast<std::size_t>(j + 1)];
      }
      res.pivot[static_cast<std::size_t>(p - 1)] = dropped_piv;
      if (k > 0) {
        std::memcpy(tmp_col.data(), r_col.data() + static_cast<std::size_t>(k) * p,
                    static_cast<std::size_t>(k) * sizeof(double));
        for (int j = k; j < p - 1; ++j) {
          std::memcpy(r_col.data() + static_cast<std::size_t>(j) * p,
                      r_col.data() + static_cast<std::size_t>(j + 1) * p,
                      static_cast<std::size_t>(k) * sizeof(double));
        }
        std::memcpy(r_col.data() + static_cast<std::size_t>(p - 1) * p, tmp_col.data(),
                    static_cast<std::size_t>(k) * sizeof(double));
      }
      --k_rem;
    }
    if (k >= k_rem) {
      break;
    }

    const int pk = res.pivot[static_cast<std::size_t>(k)];
    const double r_kk = std::sqrt(diag_rem[static_cast<std::size_t>(pk)]);
    double* rk = r_col.data() + static_cast<std::size_t>(k) * p;
    rk[k] = r_kk;
    const double inv_r_kk = 1.0 / r_kk;
    const double* a_row = a_mat.data() + static_cast<std::size_t>(pk) * p;
    const int rem = p - (k + 1);
    if (rem > 0) {
      auto run_range = [&](int j_beg, int j_end) {
#if SM_HAVE_SIMD && SM_X86_AVX512_DISPATCH
        if (use_avx512) {
          chol_update_block_avx512(a_row, rk, r_col.data(), res.pivot.data(), diag_rem.data(), p, k,
                                   j_beg, j_end, inv_r_kk);
          return;
        }
#endif
#if SM_HAVE_SIMD && SM_X86_DISPATCH
        if (use_avx2) {
          chol_update_block_avx2(a_row, rk, r_col.data(), res.pivot.data(), diag_rem.data(), p, k,
                                 j_beg, j_end, inv_r_kk);
          return;
        }
#endif
        chol_update_block<SM_NATIVE_WIDTH>(a_row, rk, r_col.data(), res.pivot.data(),
                                           diag_rem.data(), p, k, j_beg, j_end, inv_r_kk);
      };
      if (chol_threads > 1 && rem >= 128 && k >= 64) {
        const int team = std::min(chol_threads, rem / 32);
        smkov::threading::for_static(
            team, rem, [&](int, int beg, int end) { run_range(k + 1 + beg, k + 1 + end); });
      } else {
        run_range(k + 1, p);
      }
    }
    res.rank = k + 1;
  }

  res.min_eq_pivot = std::isfinite(min_accepted) ? min_accepted : 0.0;
  res.max_rejected_eq_pivot = max_rejected;
  unscale_cholesky_r(res, scale, r_col, p);
  return res;
}

// Transform an upper-triangular factor R_cent (from centred columns x_j - c_j)
// back into original column coordinates without squaring the condition number.
// Keeps the active column set pivot[0..rank-1] and aliased set pivot[rank..p-1]
// intact via Householder QR with column pivoting inside the active block.
inline void uncentre_r_factor(PivotedCholResult& chol, int intercept_col,
                              const std::vector<double>& col_shifts) {
  const int p = chol.p;
  const int r = chol.rank;
  if (r <= 0 || p <= 0 || intercept_col < 0 || intercept_col >= p) {
    return;
  }
  int pos_int = -1;
  for (int k = 0; k < p; ++k) {
    if (chol.pivot[static_cast<std::size_t>(k)] == intercept_col) {
      pos_int = k;
      break;
    }
  }
  if (pos_int < 0) {
    return;
  }

  const auto pp = static_cast<std::size_t>(p);
  const auto rr = static_cast<std::size_t>(r);
  // Build M = R_cent * P_cent^T * T^{-1} * P_cent (size r x p):
  // for any shifted column j, M[:, k] = R_cent[:, k] + c_j * R_cent[:, pos_int].
  std::vector<double> m_mat(rr * pp, 0.0);
  for (int i = 0; i < r; ++i) {
    for (int k = 0; k < p; ++k) {
      m_mat[static_cast<std::size_t>(i) * pp + k] =
          chol.r_mat[static_cast<std::size_t>(i) * pp + k];
    }
  }
  for (int k = 0; k < p; ++k) {
    const int orig_col = chol.pivot[static_cast<std::size_t>(k)];
    const double shift = col_shifts[static_cast<std::size_t>(orig_col)];
    if (shift == 0.0 || orig_col == intercept_col) {
      continue;
    }
    for (int i = 0; i < r; ++i) {
      m_mat[static_cast<std::size_t>(i) * pp + k] +=
          shift * chol.r_mat[static_cast<std::size_t>(i) * pp + pos_int];
    }
  }

  // Overflow-safe column 2-norm helper for Householder QR uncentring.
  auto col_norm = [&](int row_beg, int col_idx) -> double {
    double max_a = 0.0;
    for (int i = row_beg; i < r; ++i) {
      const double a = std::fabs(m_mat[static_cast<std::size_t>(i) * pp + col_idx]);
      if (a > max_a) {
        max_a = a;
      }
    }
    if (!(max_a > 0.0)) {
      return 0.0;
    }
    const double inv_m = 1.0 / max_a;
    double s = 0.0;
    for (int i = row_beg; i < r; ++i) {
      const double v = m_mat[static_cast<std::size_t>(i) * pp + col_idx] * inv_m;
      s += v * v;
    }
    return max_a * std::sqrt(s);
  };

  // Householder QR with column pivoting within the leading r active columns.
  std::vector<double> col_nrm(rr, 0.0);
  for (int k = 0; k < r; ++k) {
    col_nrm[static_cast<std::size_t>(k)] = col_norm(0, k);
  }

  std::vector<double> house_v(rr, 0.0);
  for (int k = 0; k < r; ++k) {
    int best = k;
    double best_n = col_nrm[static_cast<std::size_t>(k)];
    for (int j = k + 1; j < r; ++j) {
      if (col_nrm[static_cast<std::size_t>(j)] > best_n) {
        best_n = col_nrm[static_cast<std::size_t>(j)];
        best = j;
      }
    }
    if (best != k) {
      std::swap(chol.pivot[static_cast<std::size_t>(k)],
                chol.pivot[static_cast<std::size_t>(best)]);
      std::swap(col_nrm[static_cast<std::size_t>(k)], col_nrm[static_cast<std::size_t>(best)]);
      for (int i = 0; i < r; ++i) {
        std::swap(m_mat[static_cast<std::size_t>(i) * pp + k],
                  m_mat[static_cast<std::size_t>(i) * pp + best]);
      }
    }

    double max_a = 0.0;
    for (int i = k; i < r; ++i) {
      const double a = std::fabs(m_mat[static_cast<std::size_t>(i) * pp + k]);
      if (a > max_a) {
        max_a = a;
      }
    }
    if (!(max_a > 0.0)) {
      continue;
    }
    const double inv_m = 1.0 / max_a;
    double scaled_n2 = 0.0;
    for (int i = k; i < r; ++i) {
      const double v = m_mat[static_cast<std::size_t>(i) * pp + k] * inv_m;
      scaled_n2 += v * v;
    }
    const double norm_x = std::sqrt(scaled_n2);
    const double x0 = m_mat[static_cast<std::size_t>(k) * pp + k] * inv_m;
    // Choose sign so R[k, k] >= 0 while avoiding cancellation in v0 = x0 - sign * norm_x.
    const double alpha = (x0 >= 0.0) ? -norm_x : norm_x;
    const double v0 = x0 - alpha;
    double v_norm2 = v0 * v0;
    house_v[static_cast<std::size_t>(k)] = v0;
    for (int i = k + 1; i < r; ++i) {
      const double vi = m_mat[static_cast<std::size_t>(i) * pp + k] * inv_m;
      house_v[static_cast<std::size_t>(i)] = vi;
      v_norm2 += vi * vi;
    }
    if (v_norm2 > 0.0) {
      const double beta_h = 2.0 / v_norm2;
      for (int j = k; j < p; ++j) {
        double dot = 0.0;
        for (int i = k; i < r; ++i) {
          dot += house_v[static_cast<std::size_t>(i)] * m_mat[static_cast<std::size_t>(i) * pp + j];
        }
        const double factor = beta_h * dot;
        for (int i = k; i < r; ++i) {
          m_mat[static_cast<std::size_t>(i) * pp + j] -=
              factor * house_v[static_cast<std::size_t>(i)];
        }
      }
    }
    // Flip row k sign if R[k, k] < 0 so R maintains positive diagonal convention.
    if (m_mat[static_cast<std::size_t>(k) * pp + k] < 0.0) {
      for (int j = k; j < p; ++j) {
        m_mat[static_cast<std::size_t>(k) * pp + j] = -m_mat[static_cast<std::size_t>(k) * pp + j];
      }
    }
    for (int i = k + 1; i < r; ++i) {
      m_mat[static_cast<std::size_t>(i) * pp + k] = 0.0;
    }
    // Recompute trailing column norms cleanly (avoids cancellation drift).
    for (int j = k + 1; j < r; ++j) {
      col_nrm[static_cast<std::size_t>(j)] = col_norm(k + 1, j);
    }
  }

  std::fill(chol.r_mat.begin(), chol.r_mat.end(), 0.0);
  for (int i = 0; i < r; ++i) {
    for (int j = i; j < p; ++j) {
      chol.r_mat[static_cast<std::size_t>(i) * pp + j] =
          m_mat[static_cast<std::size_t>(i) * pp + j];
    }
  }
}

// Solve (P^T H P) delta_piv = P^T rhs using the rank x rank leading R block.
// Unpivots solution back into original column order; aliased columns get 0.0.
inline void solve_pivoted_chol(const PivotedCholResult& chol, const double* rhs,
                               double* delta_out) {
  const int p = chol.p;
  const int r = chol.rank;
  std::fill_n(delta_out, p, 0.0);
  if (r <= 0) {
    return;
  }

  std::vector<double> tmp(static_cast<std::size_t>(r), 0.0);
  // Forward solve: R^T tmp = P^T rhs.
  for (int i = 0; i < r; ++i) {
    double sum = rhs[chol.pivot[static_cast<std::size_t>(i)]];
    for (int k = 0; k < i; ++k) {
      sum -= chol.r_mat[static_cast<std::size_t>(k) * p + i] * tmp[static_cast<std::size_t>(k)];
    }
    tmp[static_cast<std::size_t>(i)] = sum / chol.r_mat[static_cast<std::size_t>(i) * p + i];
  }

  // Back solve: R x = tmp.
  for (int i = r - 1; i >= 0; --i) {
    double sum = tmp[static_cast<std::size_t>(i)];
    for (int j = i + 1; j < r; ++j) {
      sum -= chol.r_mat[static_cast<std::size_t>(i) * p + j] * tmp[static_cast<std::size_t>(j)];
    }
    tmp[static_cast<std::size_t>(i)] = sum / chol.r_mat[static_cast<std::size_t>(i) * p + i];
  }

  for (int i = 0; i < r; ++i) {
    delta_out[chol.pivot[static_cast<std::size_t>(i)]] = tmp[static_cast<std::size_t>(i)];
  }
}

// Compute x^T (R^T R)^{-1} x = ||R^{-T} x_piv||_2^2 for a single covariate row x.
SM_INLINE double quadform_inv_r(const double* r_mat, const int* pivot, int p, int rank,
                                const double* x_row, double* scratch) {
  if (rank <= 0) {
    return 0.0;
  }
  double norm2 = 0.0;
  for (int i = 0; i < rank; ++i) {
    double sum = x_row[pivot[i]];
    for (int k = 0; k < i; ++k) {
      sum -= r_mat[static_cast<std::size_t>(k) * p + i] * scratch[k];
    }
    const double u = sum / r_mat[static_cast<std::size_t>(i) * p + i];
    scratch[i] = u;
    norm2 += u * u;
  }
  return norm2;
}

SM_INLINE double soft_threshold(double z, double gamma) {
  if (z > gamma) {
    return z - gamma;
  }
  if (z < -gamma) {
    return z + gamma;
  }
  return 0.0;
}

struct ElasticNetCdScratch {
  std::vector<double> b;
  std::vector<double> r_vec;
  std::vector<int> active;
};

// Shared active-set cyclic coordinate descent on a full symmetric P x P Hessian.
// Minimises 0.5 * (b - b0)^T H (b - b0) - g^T (b - b0)
//           + 0.5 * sum_j l2[j] * b[j]^2 + sum_j l1[j] * |b[j]|
// and writes the Newton step delta = b_new - b0 to delta_out.
inline void solve_elastic_net_cd_sym(const double* h_sym, const double* g_vec,
                                     const double* beta_cur, const double* l1_pen,
                                     const double* l2_pen, int p, double* delta_out,
                                     ElasticNetCdScratch& scratch, int max_cd_iter = 2000,
                                     double cd_tol = 1e-10) {
  const auto p_sz = static_cast<std::size_t>(p);
  scratch.b.assign(beta_cur, beta_cur + p);
  // Maintain r_vec = H * (b - beta_cur) - g; initially r_vec = -g.
  scratch.r_vec.resize(p_sz);
  for (int i = 0; i < p; ++i) {
    scratch.r_vec[static_cast<std::size_t>(i)] = -g_vec[i];
  }
  scratch.active.assign(p_sz, 1);

  double* b = scratch.b.data();
  double* r_vec = scratch.r_vec.data();
  int* active = scratch.active.data();

  auto sweep = [&](bool active_only) -> double {
    double max_diff = 0.0;
    for (int j = 0; j < p; ++j) {
      if (active_only && !active[static_cast<std::size_t>(j)]) {
        continue;
      }
      const double h_jj = h_sym[static_cast<std::size_t>(j) * p + j];
      const double denom = h_jj + l2_pen[j];
      const double old_b = b[static_cast<std::size_t>(j)];
      if (denom <= 1e-30) {
        if (l1_pen[j] > 0.0) {
          const double z = h_jj * old_b - r_vec[static_cast<std::size_t>(j)];
          if (std::fabs(z) <= l1_pen[j]) {
            if (old_b != 0.0) {
              b[static_cast<std::size_t>(j)] = 0.0;
              const double* col_j = h_sym + static_cast<std::size_t>(j) * p;
              for (int i = 0; i < p; ++i) {
                r_vec[static_cast<std::size_t>(i)] -= col_j[i] * old_b;
              }
            }
            active[static_cast<std::size_t>(j)] = 0;
          }
        }
        continue;
      }
      // Partial derivative w.r.t. b_j excluding diagonal term h_jj * b_j:
      // grad_j = r_vec[j] + l2[j] * old_b => z = h_jj * old_b - r_vec[j]
      const double z = h_jj * old_b - r_vec[static_cast<std::size_t>(j)];
      const double new_b = soft_threshold(z, l1_pen[j]) / denom;
      const double diff = new_b - old_b;
      if (diff != 0.0) {
        b[static_cast<std::size_t>(j)] = new_b;
        const double* col_j = h_sym + static_cast<std::size_t>(j) * p;
        for (int i = 0; i < p; ++i) {
          r_vec[static_cast<std::size_t>(i)] += col_j[i] * diff;
        }
        const double scale_diff = std::fabs(diff) * std::sqrt(denom);
        if (scale_diff > max_diff) {
          max_diff = scale_diff;
        }
      }
      active[static_cast<std::size_t>(j)] = (new_b != 0.0 || l1_pen[j] == 0.0) ? 1 : 0;
    }
    return max_diff;
  };

  for (int iter = 0; iter < max_cd_iter; ++iter) {
    const double d_act = sweep(true);
    if (d_act < cd_tol) {
      const double d_full = sweep(false);
      if (d_full < cd_tol) {
        break;
      }
    }
  }

  for (int j = 0; j < p; ++j) {
    delta_out[j] = b[static_cast<std::size_t>(j)] - beta_cur[j];
  }
}

// Symmetrise upper-triangular H in place and solve the Elastic Net CD subproblem
// reusing caller-owned scratch buffers across IRLS iterations.
inline void solve_elastic_net_cd_inplace(double* h_mat, const double* g_vec, const double* beta_cur,
                                         const double* l1_pen, const double* l2_pen, int p,
                                         double* delta_out, ElasticNetCdScratch& scratch,
                                         int max_cd_iter = 2000, double cd_tol = 1e-10) {
  for (int i = 0; i < p; ++i) {
    for (int j = i + 1; j < p; ++j) {
      h_mat[static_cast<std::size_t>(j) * p + i] = h_mat[static_cast<std::size_t>(i) * p + j];
    }
  }
  solve_elastic_net_cd_sym(h_mat, g_vec, beta_cur, l1_pen, l2_pen, p, delta_out, scratch,
                           max_cd_iter, cd_tol);
}

// Convenience wrapper accepting a const upper-triangular H.
inline void solve_elastic_net_cd(const double* h_mat, const double* g_vec, const double* beta_cur,
                                 const double* l1_pen, const double* l2_pen, int p,
                                 double* delta_out, int max_cd_iter = 2000, double cd_tol = 1e-10) {
  std::vector<double> h_sym(static_cast<std::size_t>(p) * static_cast<std::size_t>(p), 0.0);
  for (int i = 0; i < p; ++i) {
    h_sym[static_cast<std::size_t>(i) * p + i] = h_mat[static_cast<std::size_t>(i) * p + i];
    for (int j = i + 1; j < p; ++j) {
      const double v = h_mat[static_cast<std::size_t>(i) * p + j];
      h_sym[static_cast<std::size_t>(i) * p + j] = v;
      h_sym[static_cast<std::size_t>(j) * p + i] = v;
    }
  }
  ElasticNetCdScratch scratch;
  solve_elastic_net_cd_sym(h_sym.data(), g_vec, beta_cur, l1_pen, l2_pen, p, delta_out, scratch,
                           max_cd_iter, cd_tol);
}

}  // namespace detail
}  // namespace glm
}  // namespace smkov

#endif  // SMKOV_GLM_LINALG_H
