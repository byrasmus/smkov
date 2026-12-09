// Streaming Tall-Skinny Householder QR (TSQR) for ill-conditioned GLM IRLS steps.
//
// Activated automatically by run_irls_driver() when the equilibrated Gram matrix
// H = X^T W X exhibits severe ill-conditioning (kappa(H) > 1e10, i.e., kappa(X) > 1e5)
// or numerical rank loss. Operates directly on tiles of the structured DesignMatrix
// with O(team * P^2) workspace (never materialising an N x P matrix), achieving
// kappa(X) backward stability matching thin QR (stats::glm / LAPACK DGEQP3).

#ifndef SMKOV_GLM_DETAIL_GLM_TSQR_H
#define SMKOV_GLM_DETAIL_GLM_TSQR_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include <smkov/glm/irls_sweep.h>
#include <smkov/glm/vector.h>

namespace smkov {
namespace glm {
namespace detail {

// Decide whether an equilibrated Gram Cholesky result indicates enough digit loss
// in H = X^T W X to warrant switching to streaming Tall-Skinny QR (kappa(X)).
// Returns false (zero overhead) on all well-conditioned full-rank designs, and
// ignores trivially zero columns (empty factor cells with H_jj == 0).
inline bool should_trigger_tsqr(const PivotedCholResult& chol, int p) {
  constexpr int kMaxTsqrCols = 2048;
  if (p < 2 || p > kMaxTsqrCols) {
    return false;
  }
  if (chol.had_nonfinite) {
    return true;
  }
  if (chol.n_nonzero_cols < 2) {
    return false;
  }
  // Any non-zero column dropped as numerically rank-deficient (could be true
  // collinearity or kappa(X) >= 1e6 where Gram squaring collapsed the smallest
  // singular value below rank_tol).
  if (chol.rank < chol.n_nonzero_cols) {
    return true;
  }
  // Gram condition number kappa(H) > 1e10 => kappa(X) > 1e5 (>= 10 of 16 digits
  // lost in normal equations).
  if (chol.min_eq_pivot > 0.0 && chol.min_eq_pivot < 1e-10) {
    return true;
  }
  if (chol.max_rejected_eq_pivot > 1e-14) {
    return true;
  }
  return false;
}

// Overflow- and underflow-safe Euclidean norm of column `col` over rows [row_beg, m).
SM_INLINE double tsqr_col_norm(const double* buf, int row_beg, int m, int stride, int col) {
  double max_a = 0.0;
  for (int i = row_beg; i < m; ++i) {
    const double a =
        std::fabs(buf[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + col]);
    if (a > max_a) {
      max_a = a;
    }
  }
  if (!(max_a > 0.0) || !std::isfinite(max_a)) {
    return max_a;
  }
  const double inv_m = 1.0 / max_a;
  double s2 = 0.0;
  for (int i = row_beg; i < m; ++i) {
    const double v =
        buf[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + col] * inv_m;
    s2 += v * v;
  }
  return max_a * std::sqrt(s2);
}

template <int W>
SM_INLINE void tsqr_scale_row(double* __restrict__ dst, double scale, int len) {
  int j = 0;
#if SM_HAVE_SIMD
  if constexpr (W >= 2) {
    using P = smkov::simd::pack<W>;
    const P sv(scale);
    for (; j + W <= len; j += W) {
      (sv * P::load(dst + j)).store(dst + j);
    }
  }
#endif
  for (; j < len; ++j) {
    dst[j] *= scale;
  }
}

// Rows between the pivot and tail_start are already zero in this column.
template <int W>
SM_INLINE void tsqr_apply_householder_col(double* buf, int pivot, int col, int tail_start, int m,
                                          int stride, double* tmp) {
  double* pivot_row = buf + static_cast<std::size_t>(pivot) * static_cast<std::size_t>(stride);
  double max_tail = 0.0;
  for (int i = tail_start; i < m; ++i) {
    const double a =
        std::fabs(buf[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + col]);
    if (a > max_tail) {
      max_tail = a;
    }
  }
  if (!(max_tail > 0.0) || !std::isfinite(max_tail)) {
    return;
  }
  const double x0_raw = pivot_row[col];
  const double scale = std::max(std::fabs(x0_raw), max_tail);
  const double inv_scale = 1.0 / scale;
  double tail_norm2 = 0.0;
  for (int i = tail_start; i < m; ++i) {
    const double v =
        buf[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + col] * inv_scale;
    tail_norm2 += v * v;
  }
  const double x0 = x0_raw * inv_scale;
  const double norm = std::sqrt(x0 * x0 + tail_norm2);
  const double alpha = (x0 >= 0.0) ? -norm : norm;
  const double v0 = x0 - alpha;
  const double v_norm2 = v0 * v0 + tail_norm2;
  if (!(v_norm2 > 0.0)) {
    return;
  }
  const double beta_h = 2.0 / v_norm2;
  pivot_row[col] = alpha * scale;

  const int rem = stride - (col + 1);
  for (int j = 0; j < rem; ++j) {
    tmp[j] = v0 * pivot_row[col + 1 + j];
  }
  for (int i = tail_start; i < m; ++i) {
    const double* row = buf + static_cast<std::size_t>(i) * static_cast<std::size_t>(stride);
    const double vi = row[col] * inv_scale;
    if (vi != 0.0) {
      axpy_row<W>(tmp, row + col + 1, vi, rem);
    }
  }
  tsqr_scale_row<W>(tmp, -beta_h, rem);
  axpy_row<W>(pivot_row + col + 1, tmp, v0, rem);
  for (int i = tail_start; i < m; ++i) {
    double* row = buf + static_cast<std::size_t>(i) * static_cast<std::size_t>(stride);
    const double vi = row[col] * inv_scale;
    if (vi != 0.0) {
      axpy_row<W>(row + col + 1, tmp, vi, rem);
      row[col] = 0.0;
    }
  }
}

// In-place dense Householder QR on rows [row0, m) and columns [col0, p) of a
// row-major matrix with stride `stride = p + 1` (column p is the RHS vector).
// Returns the new number of upper-triangular rows min(m, p).
template <int W>
SM_INLINE int tsqr_reduce_dense(double* buf, int row0, int m, int col0, int p, int stride,
                                double* tmp) {
  const int k_end = std::min(m, p);
  for (int k = row0; k < k_end; ++k) {
    const int col = col0 + (k - row0);
    if (col >= p) {
      break;
    }
    tsqr_apply_householder_col<W>(buf, k, col, k + 1, m, stride, tmp);
  }
  return std::min(m, p);
}

// Structure-exploiting LAPACK-style TSQR reduction of stacked [R_upper(n_top); B(m - n_top)]
// where rows [0, n_top) are already upper triangular in columns [0, p).
// Preserves the upper-triangular invariant in rows [0, new_top) with half the work of dense QR.
template <int W>
SM_INLINE int tsqr_reduce_upper_plus_block(double* buf, int n_top, int m, int p, int stride,
                                           double* tmp) {
  if (m <= n_top) {
    return n_top;
  }
  if (n_top == 0) {
    return tsqr_reduce_dense<W>(buf, 0, m, 0, p, stride, tmp);
  }
  for (int k = 0; k < n_top; ++k) {
    tsqr_apply_householder_col<W>(buf, k, k, n_top, m, stride, tmp);
  }
  if (n_top < p) {
    return tsqr_reduce_dense<W>(buf, n_top, m, n_top, p, stride, tmp);
  }
  return n_top;
}

template <int W>
SM_INLINE void sweep_tsqr_range(const DesignMatrix& dm, const EtaPlan* ep, const FamilySpec& spec,
                                const double* beta, const double* init_eta,
                                bool use_default_init_eta, const double* y, const double* pw,
                                const double* offset, std::size_t beg, std::size_t end,
                                std::vector<double>& r_out, int& n_top_out, double& dev_out,
                                bool& valid_out) {
  const int p = dm.n_cols;
  const int stride = p + 1;
  const int max_buf_rows = p + kBlockRows;
  std::vector<double> buf(static_cast<std::size_t>(max_buf_rows) * static_cast<std::size_t>(stride),
                          0.0);
  std::vector<double> tmp(static_cast<std::size_t>(stride), 0.0);
  double eta_buf[kBlockRows];
  double w_buf[kBlockRows];
  double g_buf[kBlockRows];

  int n_top = 0;
  int n_cur = 0;
  double total_dev = 0.0;
  bool all_valid = true;
  const bool use_init_mode = (init_eta != nullptr) || use_default_init_eta;

  for (std::size_t pos = beg; pos < end; pos += kBlockRows) {
    const int cnt = static_cast<int>(std::min<std::size_t>(kBlockRows, end - pos));
    if (init_eta != nullptr) {
      std::memcpy(eta_buf, init_eta + pos, static_cast<std::size_t>(cnt) * sizeof(double));
    } else if (use_default_init_eta) {
      fill_default_init_eta(spec, y + pos, pw != nullptr ? (pw + pos) : nullptr, cnt, eta_buf);
    } else {
      compute_eta_planned<W>(dm, *ep, beta, offset, pos, cnt, eta_buf);
    }

    bool blk_valid = true;
    total_dev += eval_irls_block<W>(spec, eta_buf, y + pos, pw != nullptr ? (pw + pos) : nullptr,
                                    cnt, w_buf, g_buf, blk_valid);
    if (!blk_valid) {
      all_valid = false;
    }

    for (int i = 0; i < cnt; ++i) {
      const double wi = w_buf[i];
      if (!(wi > 0.0) || !std::isfinite(wi)) {
        continue;
      }
      const double si = std::sqrt(wi);
      const std::size_t row = pos + static_cast<std::size_t>(i);
      double* dst = buf.data() + static_cast<std::size_t>(n_cur) * static_cast<std::size_t>(stride);
      extract_design_row(dm, row, dst);
      tsqr_scale_row<W>(dst, si, p);
      if (use_init_mode) {
        const double off_i = (offset != nullptr) ? offset[row] : 0.0;
        dst[p] = si * (eta_buf[i] - off_i) + g_buf[i] / si;
      } else {
        dst[p] = g_buf[i] / si;
      }
      ++n_cur;
      if (n_cur >= max_buf_rows) {
        n_top = tsqr_reduce_upper_plus_block<W>(buf.data(), n_top, n_cur, p, stride, tmp.data());
        n_cur = n_top;
      }
    }
  }

  if (n_cur > n_top) {
    n_top = tsqr_reduce_upper_plus_block<W>(buf.data(), n_top, n_cur, p, stride, tmp.data());
  }

  n_top_out = n_top;
  r_out.assign(buf.begin(),
               buf.begin() + static_cast<std::size_t>(n_top) * static_cast<std::size_t>(stride));
  dev_out = total_dev;
  valid_out = all_valid;
}

#if SM_HAVE_SIMD
SM_FLATTEN inline void sweep_tsqr_base(const DesignMatrix& dm, const EtaPlan* ep,
                                       const FamilySpec& spec, const double* beta,
                                       const double* init_eta, bool use_default_init_eta,
                                       const double* y, const double* pw, const double* offset,
                                       std::size_t beg, std::size_t end, std::vector<double>& r_out,
                                       int& n_top_out, double& dev_out, bool& valid_out) {
  sweep_tsqr_range<SM_NATIVE_WIDTH>(dm, ep, spec, beta, init_eta, use_default_init_eta, y, pw,
                                    offset, beg, end, r_out, n_top_out, dev_out, valid_out);
}
#if SM_X86_DISPATCH
__attribute__((target("avx2,fma"), flatten)) inline void sweep_tsqr_avx2(
    const DesignMatrix& dm, const EtaPlan* ep, const FamilySpec& spec, const double* beta,
    const double* init_eta, bool use_default_init_eta, const double* y, const double* pw,
    const double* offset, std::size_t beg, std::size_t end, std::vector<double>& r_out,
    int& n_top_out, double& dev_out, bool& valid_out) {
  sweep_tsqr_range<4>(dm, ep, spec, beta, init_eta, use_default_init_eta, y, pw, offset, beg, end,
                      r_out, n_top_out, dev_out, valid_out);
}
#endif
#else
inline void sweep_tsqr_base(const DesignMatrix& dm, const EtaPlan* ep, const FamilySpec& spec,
                            const double* beta, const double* init_eta, bool use_default_init_eta,
                            const double* y, const double* pw, const double* offset,
                            std::size_t beg, std::size_t end, std::vector<double>& r_out,
                            int& n_top_out, double& dev_out, bool& valid_out) {
  sweep_tsqr_range<1>(dm, ep, spec, beta, init_eta, use_default_init_eta, y, pw, offset, beg, end,
                      r_out, n_top_out, dev_out, valid_out);
}
#endif

// Column-pivoted Householder QR on the reduced n_top x (p + 1) factor [R_global, rhs_global].
// Solves min ||R_global * x - rhs_global||_2 with kappa(X) stability, returns the
// pivoted upper-triangular factor in `chol_out`, unpivoted solution in `sol_out`,
// exact score vector g_out = R_global^T rhs_global, and Gram diagonal h_diag_out.
inline void pivoted_qr_solve_from_r(std::vector<double>& r_aug, int n_top, int p, double rank_tol,
                                    const std::vector<int>* fixed_zero, PivotedCholResult& chol_out,
                                    double* sol_out, double* g_out, double* h_diag_out) {
  const int stride = p + 1;
  chol_out.p = p;
  chol_out.rank = 0;
  chol_out.r_mat.assign(static_cast<std::size_t>(p) * static_cast<std::size_t>(p), 0.0);
  chol_out.pivot.resize(static_cast<std::size_t>(p));
  std::iota(chol_out.pivot.begin(), chol_out.pivot.end(), 0);
  chol_out.needed_damping = false;
  chol_out.used_svd_fallback = false;
  chol_out.svd_scale.clear();
  chol_out.svd_evals.clear();
  chol_out.svd_evecs.clear();
  std::fill_n(sol_out, p, 0.0);
  std::fill_n(g_out, p, 0.0);
  std::fill_n(h_diag_out, p, 0.0);

  if (p <= 0 || n_top <= 0) {
    return;
  }

  // Zero out explicitly fixed-zero (aliased) columns when polishing.
  if (fixed_zero != nullptr) {
    for (int j = 0; j < p; ++j) {
      if ((*fixed_zero)[static_cast<std::size_t>(j)]) {
        for (int i = 0; i < n_top; ++i) {
          r_aug[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + j] = 0.0;
        }
      }
    }
  }

  // Exact original column norms (overflow-safe) and score g = R^T rhs before pivoting.
  std::vector<double> orig_norm(static_cast<std::size_t>(p), 0.0);
  std::vector<double> rem_norm(static_cast<std::size_t>(p), 0.0);
  int n_nonzero = 0;
  for (int j = 0; j < p; ++j) {
    double gj = 0.0;
    for (int i = 0; i < n_top; ++i) {
      const double v = r_aug[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + j];
      const double b = r_aug[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + p];
      gj += v * b;
    }
    const double nj = tsqr_col_norm(r_aug.data(), 0, n_top, stride, j);
    h_diag_out[j] = nj * nj;
    g_out[j] = gj;
    if (nj > 0.0 && std::isfinite(nj)) {
      orig_norm[static_cast<std::size_t>(j)] = nj;
      rem_norm[static_cast<std::size_t>(j)] = nj;
      ++n_nonzero;
    }
  }
  chol_out.n_nonzero_cols = n_nonzero;
  if (n_nonzero == 0) {
    return;
  }

  // LINPACK dqrdc2 left-to-right column pivoting matching stats::glm.fit():
  // keep columns in formula order unless a column's remaining norm drops to
  // <= qr_tol * orig_norm[j] (or orig_norm[j] == 0), rotating rejected columns
  // to the back while preserving left-to-right order of all other columns.
  const double qr_tol = std::min(1e-7, std::max(rank_tol, 1e-12));
  const int k_max = std::min(n_top, p);
  std::vector<double> house_v(static_cast<std::size_t>(n_top), 0.0);
  double min_ratio = 1.0;
  int k_rem = p;

  for (int k = 0; k < k_max && k < k_rem; ++k) {
    while (k < k_rem) {
      const double on = orig_norm[static_cast<std::size_t>(k)];
      const double rn = rem_norm[static_cast<std::size_t>(k)];
      const double ratio = (on > 0.0) ? (rn / on) : 0.0;
      if (on > 0.0 && std::isfinite(ratio) && ratio > qr_tol) {
        min_ratio = std::min(min_ratio, ratio);
        break;
      }
      if (std::isfinite(ratio) && ratio > 0.0) {
        chol_out.max_rejected_eq_pivot = std::max(chol_out.max_rejected_eq_pivot, ratio * ratio);
      }
      const int dropped_piv = chol_out.pivot[static_cast<std::size_t>(k)];
      const double dropped_on = orig_norm[static_cast<std::size_t>(k)];
      const double dropped_rn = rem_norm[static_cast<std::size_t>(k)];
      for (int j = k; j < p - 1; ++j) {
        chol_out.pivot[static_cast<std::size_t>(j)] =
            chol_out.pivot[static_cast<std::size_t>(j + 1)];
        orig_norm[static_cast<std::size_t>(j)] = orig_norm[static_cast<std::size_t>(j + 1)];
        rem_norm[static_cast<std::size_t>(j)] = rem_norm[static_cast<std::size_t>(j + 1)];
      }
      chol_out.pivot[static_cast<std::size_t>(p - 1)] = dropped_piv;
      orig_norm[static_cast<std::size_t>(p - 1)] = dropped_on;
      rem_norm[static_cast<std::size_t>(p - 1)] = dropped_rn;
      for (int i = 0; i < n_top; ++i) {
        double* row = r_aug.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(stride);
        const double tmp_val = row[k];
        std::memmove(row + k, row + k + 1, static_cast<std::size_t>(p - 1 - k) * sizeof(double));
        row[p - 1] = tmp_val;
      }
      --k_rem;
    }
    if (k >= k_rem) {
      break;
    }

    double max_tail = 0.0;
    for (int i = k + 1; i < n_top; ++i) {
      const double a =
          std::fabs(r_aug[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + k]);
      if (a > max_tail) {
        max_tail = a;
      }
    }
    if (max_tail > 0.0 && std::isfinite(max_tail)) {
      const double x0_raw =
          r_aug[static_cast<std::size_t>(k) * static_cast<std::size_t>(stride) + k];
      const double scale = std::max(std::fabs(x0_raw), max_tail);
      const double inv_scale = 1.0 / scale;
      double tail_norm2 = 0.0;
      for (int i = k + 1; i < n_top; ++i) {
        const double v =
            r_aug[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + k] * inv_scale;
        tail_norm2 += v * v;
      }
      const double x0 = x0_raw * inv_scale;
      const double norm = std::sqrt(x0 * x0 + tail_norm2);
      const double alpha = (x0 >= 0.0) ? -norm : norm;
      const double v0 = x0 - alpha;
      const double v_norm2 = v0 * v0 + tail_norm2;
      if (v_norm2 > 0.0) {
        house_v[static_cast<std::size_t>(k)] = v0;
        for (int i = k + 1; i < n_top; ++i) {
          house_v[static_cast<std::size_t>(i)] =
              r_aug[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + k] * inv_scale;
        }
        const double beta_h = 2.0 / v_norm2;
        r_aug[static_cast<std::size_t>(k) * static_cast<std::size_t>(stride) + k] = alpha * scale;
        for (int i = k + 1; i < n_top; ++i) {
          r_aug[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + k] = 0.0;
        }
        for (int j = k + 1; j <= p; ++j) {
          double dot = 0.0;
          for (int i = k; i < n_top; ++i) {
            dot += house_v[static_cast<std::size_t>(i)] *
                   r_aug[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + j];
          }
          const double factor = beta_h * dot;
          for (int i = k; i < n_top; ++i) {
            r_aug[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + j] -=
                factor * house_v[static_cast<std::size_t>(i)];
          }
        }
      }
    }

    // Positive diagonal convention for R (flipping row k including rhs column p).
    if (r_aug[static_cast<std::size_t>(k) * static_cast<std::size_t>(stride) + k] < 0.0) {
      for (int j = k; j <= p; ++j) {
        r_aug[static_cast<std::size_t>(k) * static_cast<std::size_t>(stride) + j] =
            -r_aug[static_cast<std::size_t>(k) * static_cast<std::size_t>(stride) + j];
      }
    }

    // Recompute trailing column norms directly (avoids downdating cancellation and overflow).
    for (int j = k + 1; j < k_rem; ++j) {
      rem_norm[static_cast<std::size_t>(j)] = tsqr_col_norm(r_aug.data(), k + 1, n_top, stride, j);
    }
    chol_out.rank = k + 1;
  }

  chol_out.min_eq_pivot = (chol_out.rank > 0) ? (min_ratio * min_ratio) : 0.0;

  const int r = chol_out.rank;
  for (int i = 0; i < r; ++i) {
    for (int j = i; j < p; ++j) {
      chol_out.r_mat[static_cast<std::size_t>(i) * static_cast<std::size_t>(p) + j] =
          r_aug[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + j];
    }
  }

  // Back-solve R[0..r-1, 0..r-1] * sol_piv = rhs[0..r-1].
  std::vector<double> sol_piv(static_cast<std::size_t>(std::max(1, r)), 0.0);
  for (int i = r - 1; i >= 0; --i) {
    double sum = r_aug[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + p];
    for (int j = i + 1; j < r; ++j) {
      sum -= r_aug[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + j] *
             sol_piv[static_cast<std::size_t>(j)];
    }
    const double diag = r_aug[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + i];
    sol_piv[static_cast<std::size_t>(i)] = (diag != 0.0) ? (sum / diag) : 0.0;
  }
  for (int k = 0; k < r; ++k) {
    sol_out[chol_out.pivot[static_cast<std::size_t>(k)]] = sol_piv[static_cast<std::size_t>(k)];
  }
}

// Parallel streaming TSQR IRLS pass directly over structured DesignMatrix `dm`.
// Produces exact kappa(X) pivoted R factor, Newton step (or beta_1 when use_init),
// exact score g_out, Gram diagonal h_diag_out, raw deviance, and validity flag.
inline void run_tsqr_irls_pass(const DesignMatrix& dm, const FamilySpec& spec, const double* beta,
                               const double* init_eta, bool use_default_init_eta, const double* y,
                               const double* pw, const double* offset, const double* l2_pen,
                               bool has_l2, double rank_tol, int req_threads,
                               const std::vector<int>* fixed_zero, PivotedCholResult& chol_out,
                               double* sol_out, double* g_out, double* h_diag_out, double& dev_out,
                               bool& valid_out) {
  const int p = dm.n_cols;
  const int stride = p + 1;
  const std::size_t n = dm.n_rows;
  // Cap total TSQR scratch across threads at 64 MiB.
  const std::size_t per_thread_bytes =
      static_cast<std::size_t>(p + kBlockRows) * static_cast<std::size_t>(stride) * sizeof(double);
  constexpr std::size_t kMaxTsqrBytes = 64u * 1024u * 1024u;
  const int max_by_mem =
      std::max(1, static_cast<int>(kMaxTsqrBytes / std::max<std::size_t>(1, per_thread_bytes)));
  const int max_by_rows = (n < 1024) ? 1 : static_cast<int>(n / 512);
  const int team = std::max(1, std::min({req_threads, max_by_mem, max_by_rows}));

  const bool use_init_mode = (init_eta != nullptr) || use_default_init_eta;
  EtaPlan ep;
  const EtaPlan* ep_ptr = nullptr;
  if (!use_init_mode) {
    ep = build_eta_plan(dm, beta);
    ep_ptr = &ep;
  }

  std::vector<std::vector<double>> thread_r(static_cast<std::size_t>(team));
  std::vector<int> thread_top(static_cast<std::size_t>(team), 0);
  std::vector<double> thread_dev(static_cast<std::size_t>(team), 0.0);
  std::vector<char> thread_valid(static_cast<std::size_t>(team), 1);
  const bool avx2 = use_avx2_dispatch();

  smkov::threading::for_static(team, n, [&](int tid, std::size_t beg, std::size_t end) {
    bool v_ok = true;
#if SM_HAVE_SIMD && SM_X86_DISPATCH
    if (avx2) {
      sweep_tsqr_avx2(dm, ep_ptr, spec, beta, init_eta, use_default_init_eta, y, pw, offset, beg,
                      end, thread_r[static_cast<std::size_t>(tid)],
                      thread_top[static_cast<std::size_t>(tid)],
                      thread_dev[static_cast<std::size_t>(tid)], v_ok);
      thread_valid[static_cast<std::size_t>(tid)] = v_ok ? 1 : 0;
      return;
    }
#else
    (void)avx2;
#endif
    sweep_tsqr_base(dm, ep_ptr, spec, beta, init_eta, use_default_init_eta, y, pw, offset, beg, end,
                    thread_r[static_cast<std::size_t>(tid)],
                    thread_top[static_cast<std::size_t>(tid)],
                    thread_dev[static_cast<std::size_t>(tid)], v_ok);
    thread_valid[static_cast<std::size_t>(tid)] = v_ok ? 1 : 0;
  });

  // Merge thread-local upper-triangular factors [R_0; R_1; ...] via Householder QR.
  dev_out = 0.0;
  valid_out = true;
  std::vector<double> merge_buf(static_cast<std::size_t>(2 * p) * static_cast<std::size_t>(stride),
                                0.0);
  std::vector<double> tmp(static_cast<std::size_t>(stride), 0.0);
  int g_top = 0;

  for (int t = 0; t < team; ++t) {
    dev_out += thread_dev[static_cast<std::size_t>(t)];
    if (!thread_valid[static_cast<std::size_t>(t)]) {
      valid_out = false;
    }
    const int tt = thread_top[static_cast<std::size_t>(t)];
    if (tt <= 0) {
      continue;
    }
    std::memcpy(
        merge_buf.data() + static_cast<std::size_t>(g_top) * static_cast<std::size_t>(stride),
        thread_r[static_cast<std::size_t>(t)].data(),
        static_cast<std::size_t>(tt) * static_cast<std::size_t>(stride) * sizeof(double));
    g_top =
        tsqr_reduce_upper_plus_block<1>(merge_buf.data(), g_top, g_top + tt, p, stride, tmp.data());
  }

  // Augment with L2 Ridge rows diag(sqrt(l2_pen)) and RHS -sqrt(l2_pen) * beta.
  if (has_l2 && l2_pen != nullptr) {
    int n_aug = g_top;
    for (int j = 0; j < p; ++j) {
      const double lj = l2_pen[j];
      if (!(lj > 0.0) || !std::isfinite(lj)) {
        continue;
      }
      double* row =
          merge_buf.data() + static_cast<std::size_t>(n_aug) * static_cast<std::size_t>(stride);
      std::fill_n(row, stride, 0.0);
      const double sl = std::sqrt(lj);
      row[j] = sl;
      row[p] = use_init_mode ? 0.0 : (-sl * beta[j]);
      ++n_aug;
    }
    if (n_aug > g_top) {
      g_top =
          tsqr_reduce_upper_plus_block<1>(merge_buf.data(), g_top, n_aug, p, stride, tmp.data());
    }
  }

  std::vector<double> r_final(
      merge_buf.begin(),
      merge_buf.begin() + static_cast<std::size_t>(g_top) * static_cast<std::size_t>(stride));
  pivoted_qr_solve_from_r(r_final, g_top, p, rank_tol, fixed_zero, chol_out, sol_out, g_out,
                          h_diag_out);
}

}  // namespace detail
}  // namespace glm
}  // namespace smkov

#endif  // SMKOV_GLM_DETAIL_GLM_TSQR_H
