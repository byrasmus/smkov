// Streaming GLM prediction on structured design matrix views.

#ifndef SMKOV_GLM_DETAIL_GLM_PREDICT_H
#define SMKOV_GLM_DETAIL_GLM_PREDICT_H

#include <smkov/glm/irls_sweep.h>
#include <smkov/glm/linalg.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace smkov {
namespace glm {

namespace detail {

inline void validate_prediction_qr(const double* r_mat, const int* pivot, int n_cols, int rank) {
  if (rank < 0 || rank > n_cols) {
    fail("GLM prediction rank must be between 0 and the number of design columns.");
  }
  if (r_mat == nullptr || pivot == nullptr) {
    fail("GLM prediction standard errors require the R factor and pivot.");
  }
  for (int i = 0; i < rank; ++i) {
    if (pivot[i] < 0 || pivot[i] >= n_cols) {
      fail("GLM prediction pivot at position %d must be in [0, %d).", i, n_cols);
    }
  }
}

// Compare in size_t before narrowing the useful team size to the caller's int limit.
SM_INLINE int prediction_team(std::size_t rows, std::size_t rows_per_thread, int threads) {
  return static_cast<int>(std::min<std::size_t>(std::max(1, threads),
                                                std::max<std::size_t>(1, rows / rows_per_thread)));
}

// Precomputed R^{-T} mapped into original unpivoted column order (p x rank_pad).
// For any row vector x, u = R^{-T} x_piv = sum_j x[j] * row(j), so ||u||_2^2 matches
// quadform_inv_r() identically while allowing O(nnz(x) * rank) SIMD accumulation.
struct InvRMatrix {
  int p = 0;
  int rank = 0;
  int rank_pad = 0;
  bool valid = false;
  std::vector<double> rows;

  SM_INLINE const double* row(int col) const {
    return rows.data() + static_cast<std::size_t>(col) * static_cast<std::size_t>(rank_pad);
  }
};

inline InvRMatrix build_inv_r_matrix(const double* r_mat, const int* pivot, int p, int rank) {
  InvRMatrix m;
  m.p = p;
  m.rank = rank;
  if (rank == 0) {
    m.rank_pad = 0;
    m.valid = true;
    return m;
  }
  if (p <= 0 || rank < 0 || r_mat == nullptr || pivot == nullptr) {
    return m;
  }
  const int rpad = (rank + 3) & ~3;
  // Cap pre-inverted factor memory at 32 MiB; larger models fall back to per-row solves.
  constexpr std::size_t kMaxInvRElems = 4194304u;
  if (static_cast<std::size_t>(p) > kMaxInvRElems / static_cast<std::size_t>(rpad)) {
    return m;
  }
  for (int i = 0; i < rank; ++i) {
    const double diag = r_mat[static_cast<std::size_t>(i) * static_cast<std::size_t>(p) + i];
    if (!std::isfinite(diag) || diag == 0.0) {
      return m;
    }
  }
  m.rank_pad = rpad;
  m.rows.assign(static_cast<std::size_t>(p) * static_cast<std::size_t>(rpad), 0.0);
  std::vector<double> col_v(static_cast<std::size_t>(rank), 0.0);
  const auto pp = static_cast<std::size_t>(p);
  for (int k = 0; k < rank; ++k) {
    col_v[static_cast<std::size_t>(k)] = 1.0 / r_mat[static_cast<std::size_t>(k) * pp + k];
    for (int i = k + 1; i < rank; ++i) {
      double sum = 0.0;
      for (int j = k; j < i; ++j) {
        sum -= r_mat[static_cast<std::size_t>(j) * pp + i] * col_v[static_cast<std::size_t>(j)];
      }
      col_v[static_cast<std::size_t>(i)] = sum / r_mat[static_cast<std::size_t>(i) * pp + i];
    }
    double* dst =
        m.rows.data() + static_cast<std::size_t>(pivot[k]) * static_cast<std::size_t>(rpad);
    for (int i = k; i < rank; ++i) {
      dst[i] += col_v[static_cast<std::size_t>(i)];
    }
  }
  m.valid = true;
  return m;
}

template <int W>
SM_INLINE void vec_add_unit(double* __restrict__ dst, const double* __restrict__ src, int len) {
  int k = 0;
#if SM_HAVE_SIMD
  if constexpr (W >= 2) {
    using P = smkov::simd::pack<W>;
    for (; k + W <= len; k += W) {
      (P::load(dst + k) + P::load(src + k)).store(dst + k);
    }
  }
#endif
  for (; k < len; ++k) {
    dst[k] += src[k];
  }
}

template <int W>
SM_INLINE double vec_dot_self(const double* __restrict__ u, int len) {
  double total = 0.0;
  int k = 0;
#if SM_HAVE_SIMD
  if constexpr (W >= 2) {
    using P = smkov::simd::pack<W>;
    P acc(0.0);
    for (; k + W <= len; k += W) {
      const P v = P::load(u + k);
      acc += v * v;
    }
    for (int lane = 0; lane < W; ++lane) {
      total += acc[lane];
    }
  }
#endif
  for (; k < len; ++k) {
    total += u[k] * u[k];
  }
  return total;
}

template <int W>
SM_INLINE void accumulate_block_se(const DesignBlock& blk, const InvRMatrix& inv_r, std::size_t row,
                                   double* __restrict__ u) {
  const int rpad = inv_r.rank_pad;
  visit_design_block_row<DesignRowUse::kStandardError>(
      blk, row, [&](int col) { vec_add_unit<W>(u, inv_r.row(blk.col_offset + col), rpad); },
      [&](int col, double value) {
        if (value != 0.0) {
          axpy_row<W>(u, inv_r.row(blk.col_offset + col), value, rpad);
        }
      });
}

SM_INLINE double eval_block_dot_beta(const DesignBlock& blk, const double* beta_clean,
                                     std::size_t row) {
  const double* beta = beta_clean + blk.col_offset;
  double value = 0.0;
  visit_design_block_row<DesignRowUse::kDotProduct>(
      blk, row, [&](int col) { value = beta[col]; },
      [&](int col, double x) { value += x * beta[col]; });
  return value;
}

template <int W>
SM_INLINE void sweep_predict_se_range(const DesignMatrix& dm, const EtaPlan& ep,
                                      const InvRMatrix& inv_r, const std::vector<double>& u_base,
                                      const FamilySpec& spec, const double* beta_clean,
                                      const double* offset, bool response_scale, double disp,
                                      std::size_t beg, std::size_t end, double* fit_out,
                                      double* se_out) {
  const int rpad = inv_r.rank_pad;
  std::vector<double> u_buf(static_cast<std::size_t>(std::max(1, rpad)), 0.0);
  double* u = u_buf.data();
  for (std::size_t pos = beg; pos < end; pos += kBlockRows) {
    const int cnt = static_cast<int>(std::min<std::size_t>(kBlockRows, end - pos));
    compute_eta_planned<W>(dm, ep, beta_clean, offset, pos, cnt, fit_out + pos);
    for (int i = 0; i < cnt; ++i) {
      const std::size_t row = pos + static_cast<std::size_t>(i);
      double qf = 0.0;
      if (rpad > 0) {
        std::memcpy(u, u_base.data(), static_cast<std::size_t>(rpad) * sizeof(double));
        for (const DesignBlock& blk : dm.blocks) {
          if (blk.kind != BlockKind::kIntercept) {
            accumulate_block_se<W>(blk, inv_r, row, u);
          }
        }
        qf = vec_dot_self<W>(u, rpad);
      }
      const double se_eta = std::sqrt(std::max(0.0, qf * disp));
      if (response_scale) {
        const double e = fit_out[row];
        const double mu = link_inv(spec, e);
        fit_out[row] = mu;
        se_out[row] = std::fabs(mu_eta(spec, e, mu)) * se_eta;
      } else {
        se_out[row] = se_eta;
      }
    }
  }
}

struct TermPlan {
  std::vector<int> block_indices;
  double mean_dot_beta = 0.0;
  std::vector<double> u_mean_neg;
};

inline TermPlan build_term_plan(const DesignMatrix& dm, int target_term, const double* beta_clean,
                                const double* col_means, const InvRMatrix& inv_r, bool want_se) {
  TermPlan tp;
  for (int bi = 0; bi < static_cast<int>(dm.blocks.size()); ++bi) {
    if (dm.blocks[static_cast<std::size_t>(bi)].term_index == target_term) {
      tp.block_indices.push_back(bi);
    }
  }
  const int rpad = (want_se && inv_r.valid) ? inv_r.rank_pad : 0;
  if (rpad > 0) {
    tp.u_mean_neg.assign(static_cast<std::size_t>(rpad), 0.0);
  }
  for (int bi : tp.block_indices) {
    const DesignBlock& blk = dm.blocks[static_cast<std::size_t>(bi)];
    for (int j = 0; j < blk.n_cols; ++j) {
      const int c = blk.col_offset + j;
      const double mu_c = (col_means != nullptr) ? col_means[c] : 0.0;
      tp.mean_dot_beta += mu_c * beta_clean[c];
      if (rpad > 0 && mu_c != 0.0) {
        axpy_row<1>(tp.u_mean_neg.data(), inv_r.row(c), -mu_c, rpad);
      }
    }
  }
  return tp;
}

template <int W>
SM_INLINE void sweep_predict_terms_range(const DesignMatrix& dm, const std::vector<TermPlan>& plans,
                                         const double* beta_clean, const double* col_means,
                                         const InvRMatrix& inv_r, const double* r_mat,
                                         const int* pivot, int rank, double disp, bool want_se,
                                         std::size_t beg, std::size_t end, double* fit_out,
                                         double* se_out) {
  const std::size_t n = dm.n_rows;
  const int p = dm.n_cols;
  const int rpad = (want_se && inv_r.valid) ? inv_r.rank_pad : 0;
  std::vector<double> u_buf(static_cast<std::size_t>(std::max(1, rpad)), 0.0);
  std::vector<double> x_row;
  std::vector<double> x_sub;
  std::vector<double> u_fb;
  if (want_se && !inv_r.valid) {
    x_row.assign(static_cast<std::size_t>(p), 0.0);
    x_sub.assign(static_cast<std::size_t>(p), 0.0);
    u_fb.assign(static_cast<std::size_t>(std::max(1, rank)), 0.0);
  }

  for (int ti = 0; ti < static_cast<int>(plans.size()); ++ti) {
    const TermPlan& tp = plans[static_cast<std::size_t>(ti)];
    double* fdst = fit_out + static_cast<std::size_t>(ti) * n;
    double* sdst = want_se ? (se_out + static_cast<std::size_t>(ti) * n) : nullptr;
    if (tp.block_indices.empty()) {
      std::fill(fdst + beg, fdst + end, 0.0);
      if (want_se) {
        std::fill(sdst + beg, sdst + end, 0.0);
      }
      continue;
    }
    const double shift = -tp.mean_dot_beta;
    double* u = u_buf.data();
    for (std::size_t row = beg; row < end; ++row) {
      double val = shift;
      for (int bi : tp.block_indices) {
        val += eval_block_dot_beta(dm.blocks[static_cast<std::size_t>(bi)], beta_clean, row);
      }
      fdst[row] = val;
      if (!want_se) {
        continue;
      }
      if (inv_r.valid) {
        if (rpad > 0) {
          std::memcpy(u, tp.u_mean_neg.data(), static_cast<std::size_t>(rpad) * sizeof(double));
          for (int bi : tp.block_indices) {
            accumulate_block_se<W>(dm.blocks[static_cast<std::size_t>(bi)], inv_r, row, u);
          }
          sdst[row] = std::sqrt(std::max(0.0, vec_dot_self<W>(u, rpad) * disp));
        } else {
          sdst[row] = 0.0;
        }
      } else {
        extract_design_row(dm, row, x_row.data());
        std::fill(x_sub.begin(), x_sub.end(), 0.0);
        for (int bi : tp.block_indices) {
          const DesignBlock& blk = dm.blocks[static_cast<std::size_t>(bi)];
          for (int j = 0; j < blk.n_cols; ++j) {
            const int c = blk.col_offset + j;
            x_sub[static_cast<std::size_t>(c)] =
                x_row[static_cast<std::size_t>(c)] - (col_means != nullptr ? col_means[c] : 0.0);
          }
        }
        const double qf = quadform_inv_r(r_mat, pivot, p, rank, x_sub.data(), u_fb.data());
        sdst[row] = std::sqrt(std::max(0.0, qf * disp));
      }
    }
  }
}

SM_GLM_DISPATCH_FN(void, sweep_predict_se_dispatch, sweep_predict_se_range,
                   (const DesignMatrix& dm, const EtaPlan& ep, const InvRMatrix& inv_r,
                    const std::vector<double>& u_base, const FamilySpec& spec,
                    const double* beta_clean, const double* offset, bool response_scale,
                    double disp, std::size_t beg, std::size_t end, double* fit_out, double* se_out),
                   (dm, ep, inv_r, u_base, spec, beta_clean, offset, response_scale, disp, beg, end,
                    fit_out, se_out))

SM_GLM_DISPATCH_FN(void, sweep_predict_terms_dispatch, sweep_predict_terms_range,
                   (const DesignMatrix& dm, const std::vector<TermPlan>& plans,
                    const double* beta_clean, const double* col_means, const InvRMatrix& inv_r,
                    const double* r_mat, const int* pivot, int rank, double disp, bool want_se,
                    std::size_t beg, std::size_t end, double* fit_out, double* se_out),
                   (dm, plans, beta_clean, col_means, inv_r, r_mat, pivot, rank, disp, want_se, beg,
                    end, fit_out, se_out))

// A fit without residual degrees of freedom has no dispersion estimate. The
// sweeps clamp their variances at zero, which would report NaN as zero error.
inline void mark_unknown_dispersion(double dispersion, double* se_out, std::size_t count) {
  if (std::isnan(dispersion)) {
    std::fill(se_out, se_out + count, dispersion);
  }
}

}  // namespace detail

// Low-memory, zero-copy streaming prediction on arbitrary newdata design views.
// Coefficients have length n_cols, row views have length n_rows, and standard errors
// use an n_cols x n_cols row-major R factor and a zero-based pivot of length n_cols.
inline void predict_glm(const DesignMatrix& dm, const double* beta, const double* offset,
                        const FamilySpec& spec, bool response_scale, const double* r_mat,
                        const int* pivot, int rank, double dispersion, int threads, double* fit_out,
                        double* se_out) {
  const int val_threads = std::max(1, threads);
  detail::validate_family(spec);
  detail::validate_design(dm, val_threads);
  detail::validate_glm_vector(offset, dm.n_rows, "offset", val_threads);
  if (beta == nullptr || fit_out == nullptr) {
    fail("internal: null beta or output pointer in predict_glm().");
  }
  const int p = dm.n_cols;
  const bool want_se = se_out != nullptr;
  if (want_se) {
    detail::validate_prediction_qr(r_mat, pivot, p, rank);
  }
  std::vector<double> beta_clean(static_cast<std::size_t>(p), 0.0);
  for (int j = 0; j < p; ++j) {
    beta_clean[static_cast<std::size_t>(j)] = std::isfinite(beta[j]) ? beta[j] : 0.0;
  }
  const int team = detail::prediction_team(dm.n_rows, 4096, threads);
  const detail::EtaPlan ep = detail::build_eta_plan(dm, beta_clean.data());

  if (!want_se) {
    smkov::threading::for_static(team, dm.n_rows, [&](int, std::size_t beg, std::size_t end) {
      detail::sweep_predict_dispatch(dm, ep, spec, beta_clean.data(), offset, response_scale, beg,
                                     end, fit_out);
    });
    return;
  }

  const double disp = std::max(0.0, dispersion);
  const detail::InvRMatrix inv_r = detail::build_inv_r_matrix(r_mat, pivot, p, rank);
  if (inv_r.valid) {
    std::vector<double> u_base(static_cast<std::size_t>(inv_r.rank_pad), 0.0);
    for (const DesignBlock& blk : dm.blocks) {
      if (blk.kind == BlockKind::kIntercept && inv_r.rank_pad > 0) {
        detail::vec_add_unit<1>(u_base.data(), inv_r.row(blk.col_offset), inv_r.rank_pad);
      }
    }
    smkov::threading::for_static(team, dm.n_rows, [&](int, std::size_t beg, std::size_t end) {
      detail::sweep_predict_se_dispatch(dm, ep, inv_r, u_base, spec, beta_clean.data(), offset,
                                        response_scale, disp, beg, end, fit_out, se_out);
    });
    detail::mark_unknown_dispersion(dispersion, se_out, dm.n_rows);
    return;
  }

  // Fallback for very wide designs (> 32 MiB R^{-T}) or degenerate R diagonals.
  smkov::threading::for_static(team, dm.n_rows, [&](int, std::size_t beg, std::size_t end) {
    std::vector<double> x_row(static_cast<std::size_t>(p), 0.0);
    std::vector<double> u_scratch(static_cast<std::size_t>(std::max(1, rank)), 0.0);
    for (std::size_t pos = beg; pos < end; pos += detail::kBlockRows) {
      const int cnt = static_cast<int>(std::min<std::size_t>(detail::kBlockRows, end - pos));
      detail::compute_eta_planned<1>(dm, ep, beta_clean.data(), offset, pos, cnt, fit_out + pos);
      for (int i = 0; i < cnt; ++i) {
        const std::size_t row = pos + static_cast<std::size_t>(i);
        detail::extract_design_row(dm, row, x_row.data());
        const double qf =
            detail::quadform_inv_r(r_mat, pivot, p, rank, x_row.data(), u_scratch.data());
        const double se_eta = std::sqrt(std::max(0.0, qf * disp));
        if (response_scale) {
          const double e = fit_out[row];
          const double mu = detail::link_inv(spec, e);
          fit_out[row] = mu;
          se_out[row] = std::fabs(detail::mu_eta(spec, e, mu)) * se_eta;
        } else {
          se_out[row] = se_eta;
        }
      }
    }
  });
  detail::mark_unknown_dispersion(dispersion, se_out, dm.n_rows);
}

// Stream centred contributions for term indices in [0, n_terms] to column-major
// outputs of size n_rows x n_sel_terms. The optional column means have length n_cols.
inline void predict_terms_glm(const DesignMatrix& dm, const double* beta, const double* col_means,
                              const int* term_indices, int n_sel_terms, const double* r_mat,
                              const int* pivot, int rank, double dispersion, int threads,
                              double* fit_out, double* se_out) {
  const int val_threads = std::max(1, threads);
  detail::validate_design(dm, val_threads);
  const int p = dm.n_cols;
  const std::size_t n = dm.n_rows;
  if (n_sel_terms < 0 ||
      (n_sel_terms > 0 && n > std::numeric_limits<std::size_t>::max() / sizeof(double) /
                                  static_cast<std::size_t>(n_sel_terms))) {
    fail("GLM prediction term output dimensions are too large. Select fewer rows or terms.");
  }
  if (n_sel_terms == 0) {
    return;
  }
  if (beta == nullptr || term_indices == nullptr || fit_out == nullptr) {
    fail("internal: null coefficient, term index or output pointer in predict_terms_glm().");
  }
  const bool want_se = se_out != nullptr;
  if (want_se) {
    detail::validate_prediction_qr(r_mat, pivot, p, rank);
  }
  std::vector<double> beta_clean(static_cast<std::size_t>(p), 0.0);
  for (int j = 0; j < p; ++j) {
    beta_clean[static_cast<std::size_t>(j)] = std::isfinite(beta[j]) ? beta[j] : 0.0;
  }

  const double disp = std::max(0.0, dispersion);
  const detail::InvRMatrix inv_r =
      want_se ? detail::build_inv_r_matrix(r_mat, pivot, p, rank) : detail::InvRMatrix{};

  std::vector<detail::TermPlan> plans;
  plans.reserve(static_cast<std::size_t>(n_sel_terms));
  for (int ti = 0; ti < n_sel_terms; ++ti) {
    const int target_term = term_indices[ti];
    if (target_term < 0 || target_term > dm.n_terms) {
      fail("GLM prediction term index %d must be in [0, %d].", target_term, dm.n_terms);
    }
    plans.push_back(detail::build_term_plan(dm, target_term, beta_clean.data(), col_means, inv_r,
                                            want_se));
  }

  const int team = detail::prediction_team(n, 2048, threads);

  smkov::threading::for_static(team, n, [&](int, std::size_t beg, std::size_t end) {
    detail::sweep_predict_terms_dispatch(dm, plans, beta_clean.data(), col_means, inv_r, r_mat,
                                         pivot, rank, disp, want_se, beg, end, fit_out, se_out);
  });
  if (want_se) {
    detail::mark_unknown_dispersion(dispersion, se_out, n * static_cast<std::size_t>(n_sel_terms));
  }
}

}  // namespace glm
}  // namespace smkov

#endif  // SMKOV_GLM_DETAIL_GLM_PREDICT_H
