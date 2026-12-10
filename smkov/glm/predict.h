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

// Structured execution plan for streaming se.fit prediction using InvRMatrix.
struct SePlan {
  struct DenseEntry {
    const double* x_ptr = nullptr;
    const double* m_row = nullptr;
  };
  struct NumNumEntry {
    const double* a_ptr = nullptr;
    const double* b_ptr = nullptr;
    const double* m_row = nullptr;
  };
  struct CatLut2D {
    const std::int32_t* codes_a = nullptr;
    const std::int32_t* codes_b = nullptr;
    int n_levels_a = 0;
    int n_levels_b = 0;
    std::vector<double> table;  // (n_levels_a * n_levels_b) x rank_pad
  };
  struct Cat1Hot {
    const std::int32_t* codes = nullptr;
    int ref_level = 1;
    int col_offset = 0;
  };
  struct CatNum1Hot {
    const std::int32_t* codes = nullptr;
    int n_levels = 0;
    int ref_level = 1;
    int col_offset = 0;
    bool cat_fastest = true;
    std::vector<const double*> num_cols;
  };

  int rank_pad = 0;
  std::vector<double> u_base;
  std::vector<DenseEntry> dense_cols;
  std::vector<NumNumEntry> numnum_cols;
  std::vector<CatLut2D> catcat_luts;
  std::vector<Cat1Hot> cats;
  std::vector<CatNum1Hot> catnums;
  std::vector<int> fallback_blocks;
};

inline SePlan build_se_plan(const DesignMatrix& dm, const InvRMatrix& inv_r) {
  SePlan sp;
  const int rpad = inv_r.rank_pad;
  sp.rank_pad = rpad;
  sp.u_base.assign(static_cast<std::size_t>(rpad), 0.0);
  if (rpad == 0) {
    return sp;
  }

  const int n_blks = static_cast<int>(dm.blocks.size());
  std::vector<bool> absorbed(static_cast<std::size_t>(n_blks), false);

  // Fuse compact 1-hot CatCat blocks together with matching 1-hot Cat main blocks
  // into a single L2-resident (La * Lb) x rank_pad vector LUT (<= 256 KiB each).
  constexpr std::size_t kMaxLut2DElems = 32768u;
  for (int bi = 0; bi < n_blks; ++bi) {
    const DesignBlock& blk = dm.blocks[static_cast<std::size_t>(bi)];
    if (blk.kind != BlockKind::kCatCat || !blk.contrasts.empty() || !blk.contrasts_b.empty()) {
      continue;
    }
    const std::size_t cells =
        static_cast<std::size_t>(blk.n_levels) * static_cast<std::size_t>(blk.n_levels_b);
    if (cells == 0 || cells > kMaxLut2DElems / static_cast<std::size_t>(rpad)) {
      continue;
    }
    absorbed[static_cast<std::size_t>(bi)] = true;

    SePlan::CatLut2D lut;
    lut.codes_a = blk.cat_codes;
    lut.codes_b = blk.cat_codes_b;
    lut.n_levels_a = blk.n_levels;
    lut.n_levels_b = blk.n_levels_b;
    lut.table.assign(cells * static_cast<std::size_t>(rpad), 0.0);

    const int cwa = onehot_width(blk.n_levels, blk.ref_level);
    for (int cb = 1; cb <= blk.n_levels_b; ++cb) {
      const int lb = onehot_col(cb, blk.ref_level_b);
      if (lb < 0) {
        continue;
      }
      for (int ca = 1; ca <= blk.n_levels; ++ca) {
        const int la = onehot_col(ca, blk.ref_level);
        if (la < 0) {
          continue;
        }
        const std::size_t cell =
            static_cast<std::size_t>(ca - 1) * static_cast<std::size_t>(blk.n_levels_b) +
            static_cast<std::size_t>(cb - 1);
        double* dst = lut.table.data() + cell * static_cast<std::size_t>(rpad);
        const double* src = inv_r.row(blk.col_offset + lb * cwa + la);
        for (int k = 0; k < rpad; ++k) {
          dst[k] += src[k];
        }
      }
    }

    for (int bj = 0; bj < n_blks; ++bj) {
      if (absorbed[static_cast<std::size_t>(bj)]) {
        continue;
      }
      const DesignBlock& mb = dm.blocks[static_cast<std::size_t>(bj)];
      if (mb.kind != BlockKind::kCategorical || !mb.contrasts.empty()) {
        continue;
      }
      if (mb.cat_codes == blk.cat_codes && mb.n_levels == blk.n_levels) {
        absorbed[static_cast<std::size_t>(bj)] = true;
        for (int ca = 1; ca <= blk.n_levels; ++ca) {
          const int la = onehot_col(ca, mb.ref_level);
          if (la < 0) {
            continue;
          }
          const double* src = inv_r.row(mb.col_offset + la);
          for (int cb = 1; cb <= blk.n_levels_b; ++cb) {
            const std::size_t cell =
                static_cast<std::size_t>(ca - 1) * static_cast<std::size_t>(blk.n_levels_b) +
                static_cast<std::size_t>(cb - 1);
            double* dst = lut.table.data() + cell * static_cast<std::size_t>(rpad);
            for (int k = 0; k < rpad; ++k) {
              dst[k] += src[k];
            }
          }
        }
      } else if (mb.cat_codes == blk.cat_codes_b && mb.n_levels == blk.n_levels_b) {
        absorbed[static_cast<std::size_t>(bj)] = true;
        for (int cb = 1; cb <= blk.n_levels_b; ++cb) {
          const int lb = onehot_col(cb, mb.ref_level);
          if (lb < 0) {
            continue;
          }
          const double* src = inv_r.row(mb.col_offset + lb);
          for (int ca = 1; ca <= blk.n_levels; ++ca) {
            const std::size_t cell =
                static_cast<std::size_t>(ca - 1) * static_cast<std::size_t>(blk.n_levels_b) +
                static_cast<std::size_t>(cb - 1);
            double* dst = lut.table.data() + cell * static_cast<std::size_t>(rpad);
            for (int k = 0; k < rpad; ++k) {
              dst[k] += src[k];
            }
          }
        }
      }
    }
    sp.catcat_luts.push_back(std::move(lut));
  }

  for (int bi = 0; bi < n_blks; ++bi) {
    if (absorbed[static_cast<std::size_t>(bi)]) {
      continue;
    }
    const DesignBlock& blk = dm.blocks[static_cast<std::size_t>(bi)];
    if (blk.kind == BlockKind::kIntercept) {
      const double* src = inv_r.row(blk.col_offset);
      for (int k = 0; k < rpad; ++k) {
        sp.u_base[static_cast<std::size_t>(k)] += src[k];
      }
    } else if (blk.kind == BlockKind::kDense) {
      const int nc = static_cast<int>(blk.num_cols.size());
      for (int j = 0; j < nc; ++j) {
        sp.dense_cols.push_back(
            {blk.num_cols[static_cast<std::size_t>(j)], inv_r.row(blk.col_offset + j)});
      }
    } else if (blk.kind == BlockKind::kNumNum) {
      const int nc = static_cast<int>(blk.num_cols.size());
      for (int j = 0; j < nc; ++j) {
        sp.numnum_cols.push_back({blk.num_cols[static_cast<std::size_t>(j)],
                                  blk.num_cols_b[static_cast<std::size_t>(j)],
                                  inv_r.row(blk.col_offset + j)});
      }
    } else if (blk.kind == BlockKind::kCategorical && blk.contrasts.empty()) {
      sp.cats.push_back({blk.cat_codes, blk.ref_level, blk.col_offset});
    } else if (blk.kind == BlockKind::kCatNum && blk.contrasts.empty()) {
      SePlan::CatNum1Hot cn;
      cn.codes = blk.cat_codes;
      cn.n_levels = blk.n_levels;
      cn.ref_level = blk.ref_level;
      cn.col_offset = blk.col_offset;
      cn.cat_fastest = blk.cat_fastest;
      cn.num_cols = blk.num_cols;
      sp.catnums.push_back(std::move(cn));
    } else {
      sp.fallback_blocks.push_back(bi);
    }
  }
  return sp;
}

template <int W>
SM_INLINE void sweep_predict_se_range(const DesignMatrix& dm, const EtaPlan& ep, const SePlan& sp,
                                      const InvRMatrix& inv_r, const FamilySpec& spec,
                                      const double* beta_clean, const double* offset,
                                      bool response_scale, double disp, std::size_t beg,
                                      std::size_t end, double* fit_out, double* se_out) {
  const int rpad = sp.rank_pad;
  std::vector<double> u_buf(static_cast<std::size_t>(std::max(1, rpad)), 0.0);
  double* u = u_buf.data();

  for (std::size_t pos = beg; pos < end; pos += kBlockRows) {
    const int cnt = static_cast<int>(std::min<std::size_t>(kBlockRows, end - pos));
    compute_eta_planned<W>(dm, ep, beta_clean, offset, pos, cnt, fit_out + pos);
    for (int i = 0; i < cnt; ++i) {
      const std::size_t row = pos + static_cast<std::size_t>(i);
      double qf = 0.0;
      if (rpad > 0) {
        std::memcpy(u, sp.u_base.data(), static_cast<std::size_t>(rpad) * sizeof(double));
        for (const SePlan::CatLut2D& lut : sp.catcat_luts) {
          const int ca = lut.codes_a[row] - 1;
          const int cb = lut.codes_b[row] - 1;
          const std::size_t cell =
              static_cast<std::size_t>(ca) * static_cast<std::size_t>(lut.n_levels_b) +
              static_cast<std::size_t>(cb);
          vec_add_unit<W>(u, lut.table.data() + cell * static_cast<std::size_t>(rpad), rpad);
        }
        for (const SePlan::Cat1Hot& c1 : sp.cats) {
          const int c = c1.codes[row];
          const int loc = onehot_col(c, c1.ref_level);
          if (loc >= 0) {
            vec_add_unit<W>(u, inv_r.row(c1.col_offset + loc), rpad);
          }
        }
        for (const SePlan::DenseEntry& d : sp.dense_cols) {
          axpy_row<W>(u, d.m_row, d.x_ptr[row], rpad);
        }
        for (const SePlan::NumNumEntry& nn : sp.numnum_cols) {
          axpy_row<W>(u, nn.m_row, nn.a_ptr[row] * nn.b_ptr[row], rpad);
        }
        for (const SePlan::CatNum1Hot& cn : sp.catnums) {
          const int c = cn.codes[row];
          const int loc = onehot_col(c, cn.ref_level);
          if (loc >= 0) {
            const int cw = onehot_width(cn.n_levels, cn.ref_level);
            const int n_num = static_cast<int>(cn.num_cols.size());
            if (cn.cat_fastest) {
              for (int nj = 0; nj < n_num; ++nj) {
                axpy_row<W>(u, inv_r.row(cn.col_offset + nj * cw + loc),
                            cn.num_cols[static_cast<std::size_t>(nj)][row], rpad);
              }
            } else {
              const int base = cn.col_offset + loc * n_num;
              for (int nj = 0; nj < n_num; ++nj) {
                axpy_row<W>(u, inv_r.row(base + nj), cn.num_cols[static_cast<std::size_t>(nj)][row],
                            rpad);
              }
            }
          }
        }
        for (int bi : sp.fallback_blocks) {
          accumulate_block_se<W>(dm.blocks[static_cast<std::size_t>(bi)], inv_r, row, u);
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

#if SM_HAVE_SIMD
SM_FLATTEN inline void sweep_predict_se_base(const DesignMatrix& dm, const EtaPlan& ep,
                                             const SePlan& sp, const InvRMatrix& inv_r,
                                             const FamilySpec& spec, const double* beta_clean,
                                             const double* offset, bool response_scale, double disp,
                                             std::size_t beg, std::size_t end, double* fit_out,
                                             double* se_out) {
  sweep_predict_se_range<SM_NATIVE_WIDTH>(dm, ep, sp, inv_r, spec, beta_clean, offset,
                                          response_scale, disp, beg, end, fit_out, se_out);
}
#if SM_X86_DISPATCH
__attribute__((target("avx2,fma"), flatten)) inline void sweep_predict_se_avx2(
    const DesignMatrix& dm, const EtaPlan& ep, const SePlan& sp, const InvRMatrix& inv_r,
    const FamilySpec& spec, const double* beta_clean, const double* offset, bool response_scale,
    double disp, std::size_t beg, std::size_t end, double* fit_out, double* se_out) {
  sweep_predict_se_range<4>(dm, ep, sp, inv_r, spec, beta_clean, offset, response_scale, disp, beg,
                            end, fit_out, se_out);
}
#endif
#else
inline void sweep_predict_se_base(const DesignMatrix& dm, const EtaPlan& ep, const SePlan& sp,
                                  const InvRMatrix& inv_r, const FamilySpec& spec,
                                  const double* beta_clean, const double* offset,
                                  bool response_scale, double disp, std::size_t beg,
                                  std::size_t end, double* fit_out, double* se_out) {
  sweep_predict_se_range<1>(dm, ep, sp, inv_r, spec, beta_clean, offset, response_scale, disp, beg,
                            end, fit_out, se_out);
}
#endif

// Precomputed per-term plan for exact streaming type = "terms" prediction.
struct TermPlan {
  enum class Kind {
    kEmpty,
    kSingleDense1,
    kSingleDenseK,
    kSingleCat,
    kSingleCatCat,
    kSingleCatNum1Hot,
    kGeneral
  };

  Kind kind = Kind::kEmpty;
  std::vector<int> block_indices;
  double mean_dot_beta = 0.0;
  std::vector<double> u_mean_neg;  // length rank_pad when want_se && inv_r.valid

  // kSingleDense1
  const double* x1_ptr = nullptr;
  double x1_mean = 0.0;
  double x1_beta = 0.0;
  double x1_se_unit = 0.0;

  // kSingleDenseK (2 <= K <= 32)
  std::vector<const double*> xk_ptrs;
  std::vector<double> xk_means;
  std::vector<double> xk_betas;
  std::vector<double> v_sub;  // K x K: disp * M_term * M_term^T

  // kSingleCat / kSingleCatCat
  const std::int32_t* codes_a = nullptr;
  const std::int32_t* codes_b = nullptr;
  int n_levels_b = 0;
  std::vector<double> fit_lut;
  std::vector<double> se_lut;

  // kSingleCatNum1Hot
  int n_levels = 0;
  int ref_level = 1;
  int col_offset = 0;
  bool cat_fastest = true;
  double se_ref = 0.0;
  std::vector<const double*> cn_num_cols;
};

inline TermPlan build_term_plan(const DesignMatrix& dm, int target_term, const double* beta_clean,
                                const double* col_means, const InvRMatrix& inv_r, bool want_se,
                                double disp) {
  TermPlan tp;
  for (int bi = 0; bi < static_cast<int>(dm.blocks.size()); ++bi) {
    if (dm.blocks[static_cast<std::size_t>(bi)].term_index == target_term) {
      tp.block_indices.push_back(bi);
    }
  }
  if (tp.block_indices.empty()) {
    tp.kind = TermPlan::Kind::kEmpty;
    return tp;
  }

  const int rpad = (want_se && inv_r.valid) ? inv_r.rank_pad : 0;
  if (want_se && inv_r.valid) {
    tp.u_mean_neg.assign(static_cast<std::size_t>(rpad), 0.0);
  }
  for (int bi : tp.block_indices) {
    const DesignBlock& blk = dm.blocks[static_cast<std::size_t>(bi)];
    for (int j = 0; j < blk.n_cols; ++j) {
      const int c = blk.col_offset + j;
      const double mu_c = (col_means != nullptr) ? col_means[c] : 0.0;
      tp.mean_dot_beta += mu_c * beta_clean[c];
      if (rpad > 0 && mu_c != 0.0) {
        const double* mr = inv_r.row(c);
        for (int k = 0; k < rpad; ++k) {
          tp.u_mean_neg[static_cast<std::size_t>(k)] -= mu_c * mr[k];
        }
      }
    }
  }

  const bool fast_se = !want_se || inv_r.valid;
  if (tp.block_indices.size() == 1u && fast_se) {
    const DesignBlock& blk = dm.blocks[static_cast<std::size_t>(tp.block_indices[0])];
    if (blk.kind == BlockKind::kDense && blk.n_cols == 1) {
      tp.kind = TermPlan::Kind::kSingleDense1;
      tp.x1_ptr = blk.num_cols[0];
      tp.x1_mean = (col_means != nullptr) ? col_means[blk.col_offset] : 0.0;
      tp.x1_beta = beta_clean[blk.col_offset];
      if (want_se && rpad > 0) {
        const double qf = vec_dot_self<1>(inv_r.row(blk.col_offset), rpad);
        tp.x1_se_unit = std::sqrt(std::max(0.0, qf * disp));
      }
      return tp;
    }
    if (blk.kind == BlockKind::kDense && blk.n_cols >= 2 && blk.n_cols <= 32) {
      const int k_cols = blk.n_cols;
      tp.kind = TermPlan::Kind::kSingleDenseK;
      tp.xk_ptrs = blk.num_cols;
      tp.xk_means.resize(static_cast<std::size_t>(k_cols), 0.0);
      tp.xk_betas.resize(static_cast<std::size_t>(k_cols), 0.0);
      for (int j = 0; j < k_cols; ++j) {
        const int c = blk.col_offset + j;
        tp.xk_means[static_cast<std::size_t>(j)] = (col_means != nullptr) ? col_means[c] : 0.0;
        tp.xk_betas[static_cast<std::size_t>(j)] = beta_clean[c];
      }
      if (want_se) {
        tp.v_sub.assign(static_cast<std::size_t>(k_cols) * static_cast<std::size_t>(k_cols), 0.0);
        if (rpad > 0) {
          for (int a = 0; a < k_cols; ++a) {
            const double* ra = inv_r.row(blk.col_offset + a);
            for (int b = a; b < k_cols; ++b) {
              const double* rb = inv_r.row(blk.col_offset + b);
              double dot = 0.0;
              for (int r = 0; r < rpad; ++r) {
                dot += ra[r] * rb[r];
              }
              const double v = dot * disp;
              tp.v_sub[static_cast<std::size_t>(a) * static_cast<std::size_t>(k_cols) + b] = v;
              tp.v_sub[static_cast<std::size_t>(b) * static_cast<std::size_t>(k_cols) + a] = v;
            }
          }
        }
      }
      return tp;
    }
    if (blk.kind == BlockKind::kCategorical) {
      tp.kind = TermPlan::Kind::kSingleCat;
      tp.codes_a = blk.cat_codes;
      tp.fit_lut.assign(static_cast<std::size_t>(blk.n_levels), -tp.mean_dot_beta);
      if (want_se) {
        tp.se_lut.assign(static_cast<std::size_t>(blk.n_levels), 0.0);
      }
      std::vector<double> u_tmp(static_cast<std::size_t>(std::max(1, rpad)), 0.0);
      for (int lv = 1; lv <= blk.n_levels; ++lv) {
        if (want_se && rpad > 0) {
          std::memcpy(u_tmp.data(), tp.u_mean_neg.data(),
                      static_cast<std::size_t>(rpad) * sizeof(double));
        }
        if (blk.contrasts.empty()) {
          const int loc = onehot_col(lv, blk.ref_level);
          if (loc >= 0) {
            const int col = blk.col_offset + loc;
            tp.fit_lut[static_cast<std::size_t>(lv - 1)] += beta_clean[col];
            if (want_se && rpad > 0) {
              vec_add_unit<1>(u_tmp.data(), inv_r.row(col), rpad);
            }
          }
        } else {
          const double* crow = blk.contrasts.data() + static_cast<std::size_t>(lv - 1) *
                                                          static_cast<std::size_t>(blk.cat_ncols);
          for (int k = 0; k < blk.cat_ncols; ++k) {
            const int col = blk.col_offset + k;
            tp.fit_lut[static_cast<std::size_t>(lv - 1)] += crow[k] * beta_clean[col];
            if (want_se && rpad > 0 && crow[k] != 0.0) {
              axpy_row<1>(u_tmp.data(), inv_r.row(col), crow[k], rpad);
            }
          }
        }
        if (want_se && rpad > 0) {
          const double qf = vec_dot_self<1>(u_tmp.data(), rpad);
          tp.se_lut[static_cast<std::size_t>(lv - 1)] = std::sqrt(std::max(0.0, qf * disp));
        }
      }
      return tp;
    }
    if (blk.kind == BlockKind::kCatCat) {
      const std::size_t cells =
          static_cast<std::size_t>(blk.n_levels) * static_cast<std::size_t>(blk.n_levels_b);
      if (cells > 0 && cells <= 16384u) {
        tp.kind = TermPlan::Kind::kSingleCatCat;
        tp.codes_a = blk.cat_codes;
        tp.codes_b = blk.cat_codes_b;
        tp.n_levels_b = blk.n_levels_b;
        tp.fit_lut.assign(cells, -tp.mean_dot_beta);
        if (want_se) {
          tp.se_lut.assign(cells, 0.0);
        }
        const int cwa = blk.cat_width();
        const int cwb = blk.cat_width_b();
        std::vector<double> u_tmp(static_cast<std::size_t>(std::max(1, rpad)), 0.0);
        for (int ca = 1; ca <= blk.n_levels; ++ca) {
          for (int cb = 1; cb <= blk.n_levels_b; ++cb) {
            const std::size_t cell =
                static_cast<std::size_t>(ca - 1) * static_cast<std::size_t>(blk.n_levels_b) +
                static_cast<std::size_t>(cb - 1);
            if (want_se && rpad > 0) {
              std::memcpy(u_tmp.data(), tp.u_mean_neg.data(),
                          static_cast<std::size_t>(rpad) * sizeof(double));
            }
            if (blk.contrasts.empty() && blk.contrasts_b.empty()) {
              const int la = onehot_col(ca, blk.ref_level);
              const int lb = onehot_col(cb, blk.ref_level_b);
              if (la >= 0 && lb >= 0) {
                const int col = blk.col_offset + lb * cwa + la;
                tp.fit_lut[cell] += beta_clean[col];
                if (want_se && rpad > 0) {
                  vec_add_unit<1>(u_tmp.data(), inv_r.row(col), rpad);
                }
              }
            } else {
              for (int kb = 0; kb < cwb; ++kb) {
                double vb = 0.0;
                if (!blk.contrasts_b.empty()) {
                  vb = blk.contrasts_b[static_cast<std::size_t>(cb - 1) * cwb + kb];
                } else {
                  vb = (kb == onehot_col(cb, blk.ref_level_b)) ? 1.0 : 0.0;
                }
                if (vb == 0.0) {
                  continue;
                }
                for (int ka = 0; ka < cwa; ++ka) {
                  double va = 0.0;
                  if (!blk.contrasts.empty()) {
                    va = blk.contrasts[static_cast<std::size_t>(ca - 1) * cwa + ka];
                  } else {
                    va = (ka == onehot_col(ca, blk.ref_level)) ? 1.0 : 0.0;
                  }
                  const double val = va * vb;
                  if (val != 0.0) {
                    const int col = blk.col_offset + kb * cwa + ka;
                    tp.fit_lut[cell] += val * beta_clean[col];
                    if (want_se && rpad > 0) {
                      axpy_row<1>(u_tmp.data(), inv_r.row(col), val, rpad);
                    }
                  }
                }
              }
            }
            if (want_se && rpad > 0) {
              const double qf = vec_dot_self<1>(u_tmp.data(), rpad);
              tp.se_lut[cell] = std::sqrt(std::max(0.0, qf * disp));
            }
          }
        }
        return tp;
      }
    }
    if (blk.kind == BlockKind::kCatNum && blk.contrasts.empty()) {
      tp.kind = TermPlan::Kind::kSingleCatNum1Hot;
      tp.codes_a = blk.cat_codes;
      tp.n_levels = blk.n_levels;
      tp.ref_level = blk.ref_level;
      tp.col_offset = blk.col_offset;
      tp.cat_fastest = blk.cat_fastest;
      tp.cn_num_cols = blk.num_cols;
      if (want_se && rpad > 0) {
        const double qf = vec_dot_self<1>(tp.u_mean_neg.data(), rpad);
        tp.se_ref = std::sqrt(std::max(0.0, qf * disp));
      }
      return tp;
    }
  }

  tp.kind = TermPlan::Kind::kGeneral;
  return tp;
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
  double d_buf[32];

  const int n_sel = static_cast<int>(plans.size());
  for (int ti = 0; ti < n_sel; ++ti) {
    const TermPlan& tp = plans[static_cast<std::size_t>(ti)];
    double* fdst = fit_out + static_cast<std::size_t>(ti) * n;
    double* sdst = want_se ? (se_out + static_cast<std::size_t>(ti) * n) : nullptr;

    switch (tp.kind) {
      case TermPlan::Kind::kEmpty: {
        std::fill(fdst + beg, fdst + end, 0.0);
        if (want_se) {
          std::fill(sdst + beg, sdst + end, 0.0);
        }
        break;
      }
      case TermPlan::Kind::kSingleDense1: {
        const double* xp = tp.x1_ptr;
        const double xm = tp.x1_mean;
        const double xb = tp.x1_beta;
        const double su = tp.x1_se_unit;
        if (!want_se) {
          for (std::size_t row = beg; row < end; ++row) {
            fdst[row] = (xp[row] - xm) * xb;
          }
        } else {
          for (std::size_t row = beg; row < end; ++row) {
            const double d = xp[row] - xm;
            fdst[row] = d * xb;
            sdst[row] = std::fabs(d) * su;
          }
        }
        break;
      }
      case TermPlan::Kind::kSingleDenseK: {
        const int k_cols = static_cast<int>(tp.xk_ptrs.size());
        const double* const* ptrs = tp.xk_ptrs.data();
        const double* means = tp.xk_means.data();
        const double* betas = tp.xk_betas.data();
        if (!want_se) {
          const double shift = -tp.mean_dot_beta;
          for (std::size_t row = beg; row < end; ++row) {
            double val = shift;
            for (int j = 0; j < k_cols; ++j) {
              val += ptrs[j][row] * betas[j];
            }
            fdst[row] = val;
          }
        } else {
          const double* vs = tp.v_sub.data();
          for (std::size_t row = beg; row < end; ++row) {
            double val = 0.0;
            for (int j = 0; j < k_cols; ++j) {
              const double dj = ptrs[j][row] - means[j];
              d_buf[j] = dj;
              val += dj * betas[j];
            }
            fdst[row] = val;
            double qf_d = 0.0;
            for (int a = 0; a < k_cols; ++a) {
              const double da = d_buf[a];
              const double* va =
                  vs + static_cast<std::size_t>(a) * static_cast<std::size_t>(k_cols);
              qf_d += da * da * va[a];
              double off_sum = 0.0;
              for (int b = a + 1; b < k_cols; ++b) {
                off_sum += va[b] * d_buf[b];
              }
              qf_d += 2.0 * da * off_sum;
            }
            sdst[row] = std::sqrt(std::max(0.0, qf_d));
          }
        }
        break;
      }
      case TermPlan::Kind::kSingleCat: {
        const std::int32_t* ca = tp.codes_a;
        const double* flut = tp.fit_lut.data();
        if (!want_se) {
          for (std::size_t row = beg; row < end; ++row) {
            fdst[row] = flut[ca[row] - 1];
          }
        } else {
          const double* slut = tp.se_lut.data();
          for (std::size_t row = beg; row < end; ++row) {
            const int idx = ca[row] - 1;
            fdst[row] = flut[idx];
            sdst[row] = slut[idx];
          }
        }
        break;
      }
      case TermPlan::Kind::kSingleCatCat: {
        const std::int32_t* ca = tp.codes_a;
        const std::int32_t* cb = tp.codes_b;
        const int lb_stride = tp.n_levels_b;
        const double* flut = tp.fit_lut.data();
        if (!want_se) {
          for (std::size_t row = beg; row < end; ++row) {
            const std::size_t cell =
                static_cast<std::size_t>(ca[row] - 1) * static_cast<std::size_t>(lb_stride) +
                static_cast<std::size_t>(cb[row] - 1);
            fdst[row] = flut[cell];
          }
        } else {
          const double* slut = tp.se_lut.data();
          for (std::size_t row = beg; row < end; ++row) {
            const std::size_t cell =
                static_cast<std::size_t>(ca[row] - 1) * static_cast<std::size_t>(lb_stride) +
                static_cast<std::size_t>(cb[row] - 1);
            fdst[row] = flut[cell];
            sdst[row] = slut[cell];
          }
        }
        break;
      }
      case TermPlan::Kind::kSingleCatNum1Hot: {
        const std::int32_t* codes = tp.codes_a;
        const int ref_lv = tp.ref_level;
        const int cw = onehot_width(tp.n_levels, tp.ref_level);
        const int n_num = static_cast<int>(tp.cn_num_cols.size());
        const double* const* nptrs = tp.cn_num_cols.data();
        const double shift = -tp.mean_dot_beta;
        const bool cf = tp.cat_fastest;
        const int coff = tp.col_offset;
        double* u = u_buf.data();

        for (std::size_t row = beg; row < end; ++row) {
          const int loc = onehot_col(codes[row], ref_lv);
          if (loc < 0) {
            fdst[row] = shift;
            if (want_se) {
              sdst[row] = tp.se_ref;
            }
            continue;
          }
          double val = shift;
          if (!want_se) {
            if (cf) {
              for (int nj = 0; nj < n_num; ++nj) {
                val += nptrs[nj][row] * beta_clean[coff + nj * cw + loc];
              }
            } else {
              const int base = coff + loc * n_num;
              for (int nj = 0; nj < n_num; ++nj) {
                val += nptrs[nj][row] * beta_clean[base + nj];
              }
            }
            fdst[row] = val;
          } else {
            if (rpad > 0) {
              std::memcpy(u, tp.u_mean_neg.data(), static_cast<std::size_t>(rpad) * sizeof(double));
            }
            if (cf) {
              for (int nj = 0; nj < n_num; ++nj) {
                const double x = nptrs[nj][row];
                const int col = coff + nj * cw + loc;
                val += x * beta_clean[col];
                if (rpad > 0) {
                  axpy_row<W>(u, inv_r.row(col), x, rpad);
                }
              }
            } else {
              const int base = coff + loc * n_num;
              for (int nj = 0; nj < n_num; ++nj) {
                const double x = nptrs[nj][row];
                const int col = base + nj;
                val += x * beta_clean[col];
                if (rpad > 0) {
                  axpy_row<W>(u, inv_r.row(col), x, rpad);
                }
              }
            }
            fdst[row] = val;
            const double qf = (rpad > 0) ? vec_dot_self<W>(u, rpad) : 0.0;
            sdst[row] = std::sqrt(std::max(0.0, qf * disp));
          }
        }
        break;
      }
      case TermPlan::Kind::kGeneral: {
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
              const double qf = vec_dot_self<W>(u, rpad);
              sdst[row] = std::sqrt(std::max(0.0, qf * disp));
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
                x_sub[static_cast<std::size_t>(c)] = x_row[static_cast<std::size_t>(c)] -
                                                     (col_means != nullptr ? col_means[c] : 0.0);
              }
            }
            const double qf = quadform_inv_r(r_mat, pivot, p, rank, x_sub.data(), u_fb.data());
            sdst[row] = std::sqrt(std::max(0.0, qf * disp));
          }
        }
        break;
      }
    }
  }
}

#if SM_HAVE_SIMD
SM_FLATTEN inline void sweep_predict_terms_base(const DesignMatrix& dm,
                                                const std::vector<TermPlan>& plans,
                                                const double* beta_clean, const double* col_means,
                                                const InvRMatrix& inv_r, const double* r_mat,
                                                const int* pivot, int rank, double disp,
                                                bool want_se, std::size_t beg, std::size_t end,
                                                double* fit_out, double* se_out) {
  sweep_predict_terms_range<SM_NATIVE_WIDTH>(dm, plans, beta_clean, col_means, inv_r, r_mat, pivot,
                                             rank, disp, want_se, beg, end, fit_out, se_out);
}
#if SM_X86_DISPATCH
__attribute__((target("avx2,fma"), flatten)) inline void sweep_predict_terms_avx2(
    const DesignMatrix& dm, const std::vector<TermPlan>& plans, const double* beta_clean,
    const double* col_means, const InvRMatrix& inv_r, const double* r_mat, const int* pivot,
    int rank, double disp, bool want_se, std::size_t beg, std::size_t end, double* fit_out,
    double* se_out) {
  sweep_predict_terms_range<4>(dm, plans, beta_clean, col_means, inv_r, r_mat, pivot, rank, disp,
                               want_se, beg, end, fit_out, se_out);
}
#endif
#else
inline void sweep_predict_terms_base(const DesignMatrix& dm, const std::vector<TermPlan>& plans,
                                     const double* beta_clean, const double* col_means,
                                     const InvRMatrix& inv_r, const double* r_mat, const int* pivot,
                                     int rank, double disp, bool want_se, std::size_t beg,
                                     std::size_t end, double* fit_out, double* se_out) {
  sweep_predict_terms_range<1>(dm, plans, beta_clean, col_means, inv_r, r_mat, pivot, rank, disp,
                               want_se, beg, end, fit_out, se_out);
}
#endif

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
  const bool avx2 = detail::use_avx2_dispatch();

  if (!want_se) {
    smkov::threading::for_static(team, dm.n_rows, [&](int, std::size_t beg, std::size_t end) {
#if SM_HAVE_SIMD && SM_X86_DISPATCH
      if (avx2) {
        detail::sweep_predict_avx2(dm, ep, spec, beta_clean.data(), offset, response_scale, beg,
                                   end, fit_out);
        return;
      }
#else
      (void)avx2;
#endif
      detail::sweep_predict_base(dm, ep, spec, beta_clean.data(), offset, response_scale, beg, end,
                                 fit_out);
    });
    return;
  }

  const double disp = std::max(0.0, dispersion);
  const detail::InvRMatrix inv_r = detail::build_inv_r_matrix(r_mat, pivot, p, rank);
  if (inv_r.valid) {
    const detail::SePlan sp = detail::build_se_plan(dm, inv_r);
    smkov::threading::for_static(team, dm.n_rows, [&](int, std::size_t beg, std::size_t end) {
#if SM_HAVE_SIMD && SM_X86_DISPATCH
      if (avx2) {
        detail::sweep_predict_se_avx2(dm, ep, sp, inv_r, spec, beta_clean.data(), offset,
                                      response_scale, disp, beg, end, fit_out, se_out);
        return;
      }
#else
      (void)avx2;
#endif
      detail::sweep_predict_se_base(dm, ep, sp, inv_r, spec, beta_clean.data(), offset,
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
                                            want_se, disp));
  }

  const int team = detail::prediction_team(n, 2048, threads);
  const bool avx2 = detail::use_avx2_dispatch();

  smkov::threading::for_static(team, n, [&](int, std::size_t beg, std::size_t end) {
#if SM_HAVE_SIMD && SM_X86_DISPATCH
    if (avx2) {
      detail::sweep_predict_terms_avx2(dm, plans, beta_clean.data(), col_means, inv_r, r_mat, pivot,
                                       rank, disp, want_se, beg, end, fit_out, se_out);
      return;
    }
#else
    (void)avx2;
#endif
    detail::sweep_predict_terms_base(dm, plans, beta_clean.data(), col_means, inv_r, r_mat, pivot,
                                     rank, disp, want_se, beg, end, fit_out, se_out);
  });
  if (want_se) {
    detail::mark_unknown_dispersion(dispersion, se_out, n * static_cast<std::size_t>(n_sel_terms));
  }
}

}  // namespace glm
}  // namespace smkov

#endif  // SMKOV_GLM_DETAIL_GLM_PREDICT_H
