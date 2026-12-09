// Single-pass L1-blocked SIMD + OpenMP IRLS/deviance/predict sweeps.
//
// Evaluates linear predictors via hoisted EtaPlan LUTs, family weights/scores,
// and structured Gram matrices X^T W X in L1/L2-resident row tiles with guarded
// x86-64 AVX2+FMA dispatch and exact factor-grouped algebraic table reduction.

#ifndef SMKOV_GLM_DETAIL_GLM_IRLS_SWEEP_H
#define SMKOV_GLM_DETAIL_GLM_IRLS_SWEEP_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <vector>

#include <smkov/base/error.h>
#include <smkov/base/fastmath.h>
#include <smkov/base/parallel.h>
#include <smkov/cpu/plugin.h>
#include <smkov/base/simd.h>
#include <smkov/glm/design.h>
#include <smkov/glm/factor_gram.h>
#include <smkov/glm/family.h>
#include <smkov/glm/linalg.h>

namespace smkov {
namespace glm {

enum class CompressMode : int { kAuto = 0, kOn = 1, kOff = 2 };

struct FitOptions {
  int maxit = 25;
  double epsilon = 1e-8;
  double rank_tol = 1e-11;
  int threads = 1;
  CompressMode compress = CompressMode::kAuto;
  // Elastic-net penalty: lambda * ((1 - alpha) / 2 * ||b||_2^2 + alpha * ||b||_1)
  // scaled by total prior weight sum_w (matching glum / glmnet when scale_penalty = true).
  double alpha = 0.0;
  double lambda = 0.0;
  bool scale_penalty_by_n = true;
  std::vector<double> penalty_factor;  // Length p (default: 0 for intercept, 1 otherwise)
  std::vector<double> start_beta;      // Optional starting beta (length p)
  const double* etastart = nullptr;    // Optional starting eta (length n)
  const double* mustart = nullptr;     // Optional starting mu (length n)
  bool keep_fitted = false;            // Retain O(N) fitted/eta/weights/residuals vectors
  bool compute_aic = true;
  std::function<void()> check_interrupt;              // Called on main thread between iterations
  std::function<void(int, double)> report_iteration;  // Accepted step and deviance on caller
};

struct FitResult {
  std::vector<double> coefficients;  // Length p; NaN for aliased columns
  std::vector<double> r_mat;         // Row-major p x p upper-triangular R factor
  std::vector<int> pivot;            // 0-based column pivot (length p)
  int rank = 0;
  std::size_t n_obs = 0;
  std::size_t n_obs_positive = 0;
  std::size_t n_effective_rows = 0;  // Compressed row count when compression triggered
  bool was_compressed = false;
  double deviance = 0.0;
  double null_deviance = 0.0;
  double aic = std::numeric_limits<double>::quiet_NaN();
  double dispersion = 1.0;
  double df_residual = 0.0;
  double df_null = 0.0;
  double theta = 1.0;  // Estimated or fixed theta for negative binomial
  int iter = 0;
  bool converged = false;
  bool boundary = false;
  // Optional O(N) diagnostics (populated only when keep_fitted = true).
  std::vector<double> linear_predictors;
  std::vector<double> fitted_values;
  std::vector<double> working_weights;
  std::vector<double> working_residuals;
  // Column training means (length p) for centred type = "terms" prediction.
  std::vector<double> col_means;
};

namespace detail {

constexpr int kBlockRows = kGramTileRows;

// Thread-local workspace aligned to 64 bytes to prevent false sharing.
struct alignas(64) ThreadWorkspace {
  std::vector<double> h_mat;    // p x p upper triangle
  std::vector<double> g_vec;    // p
  std::vector<double> eta;      // kBlockRows
  std::vector<double> w_buf;    // kBlockRows
  std::vector<double> g_buf;    // kBlockRows
  std::vector<double> scratch;  // n_scratch_cols * kBlockRows
  std::vector<double> wx_tile;  // 4 * kBlockRows for 4x2 SIMD SYRK
  std::vector<double> x_row;    // kBlockRows * d_pad row-major dense tile
  std::vector<double> tables;   // total_table_doubles L1/L2 factor accumulators
  double dev = 0.0;
  bool valid = true;

  void init(int p, const BlockPlan& plan) {
    h_mat.assign(static_cast<std::size_t>(p) * static_cast<std::size_t>(p), 0.0);
    g_vec.assign(static_cast<std::size_t>(p), 0.0);
    eta.resize(kBlockRows);
    w_buf.resize(kBlockRows);
    g_buf.resize(kBlockRows);
    scratch.resize(static_cast<std::size_t>(std::max(1, plan.n_scratch_cols)) * kBlockRows);
    wx_tile.resize(4 * kBlockRows);
    x_row.resize(plan.need_x_row ? static_cast<std::size_t>(kBlockRows) * plan.d_pad : 1);
    tables.assign(std::max<std::size_t>(1, plan.total_table_doubles), 0.0);
    dev = 0.0;
    valid = true;
  }

  void reset_accum(const BlockPlan& plan) {
    std::fill(h_mat.begin(), h_mat.end(), 0.0);
    std::fill(g_vec.begin(), g_vec.end(), 0.0);
    if (plan.has_fast_tables) {
      std::fill(tables.begin(), tables.end(), 0.0);
    }
    dev = 0.0;
    valid = true;
  }
};

// SIMD dot product over a contiguous L1 block of length `count`.
template <int W>
SM_INLINE double dot_block(const double* __restrict__ a, const double* __restrict__ b, int count) {
  double total = 0.0;
  int i = 0;
#if SM_HAVE_SIMD
  if constexpr (W >= 2) {
    using P = smkov::simd::pack<W>;
    P acc0(0.0);
    P acc1(0.0);
    for (; i + 2 * W <= count; i += 2 * W) {
      acc0 += P::load(a + i) * P::load(b + i);
      acc1 += P::load(a + i + W) * P::load(b + i + W);
    }
    acc0 += acc1;
    for (; i + W <= count; i += W) {
      acc0 += P::load(a + i) * P::load(b + i);
    }
    for (int lane = 0; lane < W; ++lane) {
      total += acc0[lane];
    }
  }
#endif
  for (; i < count; ++i) {
    total += a[i] * b[i];
  }
  return total;
}

// 4 x 2 register-blocked SIMD inner product tile: computes 8 dot products
// between wa[0..3] (already weighted by w) and xb[0..1] in one streaming pass.
template <int W>
SM_INLINE void dot_4x2_tile(const double* __restrict__ wa0, const double* __restrict__ wa1,
                            const double* __restrict__ wa2, const double* __restrict__ wa3,
                            const double* __restrict__ xb0, const double* __restrict__ xb1,
                            int count, double out[4][2]) {
#if SM_HAVE_SIMD
  if constexpr (W >= 2) {
    using P = smkov::simd::pack<W>;
    P s00(0.0);
    P s01(0.0);
    P s10(0.0);
    P s11(0.0);
    P s20(0.0);
    P s21(0.0);
    P s30(0.0);
    P s31(0.0);
    int i = 0;
    for (; i + W <= count; i += W) {
      const P b0 = P::load(xb0 + i);
      const P b1 = P::load(xb1 + i);
      const P a0 = P::load(wa0 + i);
      s00 += a0 * b0;
      s01 += a0 * b1;
      const P a1 = P::load(wa1 + i);
      s10 += a1 * b0;
      s11 += a1 * b1;
      const P a2 = P::load(wa2 + i);
      s20 += a2 * b0;
      s21 += a2 * b1;
      const P a3 = P::load(wa3 + i);
      s30 += a3 * b0;
      s31 += a3 * b1;
    }
    double r00 = 0.0;
    double r01 = 0.0;
    double r10 = 0.0;
    double r11 = 0.0;
    double r20 = 0.0;
    double r21 = 0.0;
    double r30 = 0.0;
    double r31 = 0.0;
    for (int lane = 0; lane < W; ++lane) {
      r00 += s00[lane];
      r01 += s01[lane];
      r10 += s10[lane];
      r11 += s11[lane];
      r20 += s20[lane];
      r21 += s21[lane];
      r30 += s30[lane];
      r31 += s31[lane];
    }
    for (; i < count; ++i) {
      const double b0 = xb0[i];
      const double b1 = xb1[i];
      r00 += wa0[i] * b0;
      r01 += wa0[i] * b1;
      r10 += wa1[i] * b0;
      r11 += wa1[i] * b1;
      r20 += wa2[i] * b0;
      r21 += wa2[i] * b1;
      r30 += wa3[i] * b0;
      r31 += wa3[i] * b1;
    }
    out[0][0] = r00;
    out[0][1] = r01;
    out[1][0] = r10;
    out[1][1] = r11;
    out[2][0] = r20;
    out[2][1] = r21;
    out[3][0] = r30;
    out[3][1] = r31;
    return;
  }
#endif
  double r00 = 0.0;
  double r01 = 0.0;
  double r10 = 0.0;
  double r11 = 0.0;
  double r20 = 0.0;
  double r21 = 0.0;
  double r30 = 0.0;
  double r31 = 0.0;
  for (int i = 0; i < count; ++i) {
    const double b0 = xb0[i];
    const double b1 = xb1[i];
    r00 += wa0[i] * b0;
    r01 += wa0[i] * b1;
    r10 += wa1[i] * b0;
    r11 += wa1[i] * b1;
    r20 += wa2[i] * b0;
    r21 += wa2[i] * b1;
    r30 += wa3[i] * b0;
    r31 += wa3[i] * b1;
  }
  out[0][0] = r00;
  out[0][1] = r01;
  out[1][0] = r10;
  out[1][1] = r11;
  out[2][0] = r20;
  out[2][1] = r21;
  out[3][0] = r30;
  out[3][1] = r31;
}

// Fill L1 scratch columns for kNumNum and non-1-hot contrast blocks on [row_beg, row_beg + count).
template <int W>
SM_INLINE void populate_tile_scratch(const DesignMatrix& dm, const BlockPlan& plan,
                                     std::size_t row_beg, int count, double* scratch) {
  for (const DenseColRef& d : plan.dense_cols) {
    if (d.kind == 2) {
      const double* a = d.ptr_a + row_beg;
      const double* b = d.ptr_b + row_beg;
      double* dst = scratch + static_cast<std::size_t>(d.scratch_idx) * kBlockRows;
      int i = 0;
#if SM_HAVE_SIMD
      if constexpr (W >= 2) {
        using P = smkov::simd::pack<W>;
        for (; i + W <= count; i += W) {
          (P::load(a + i) * P::load(b + i)).store(dst + i);
        }
      }
#endif
      for (; i < count; ++i) {
        dst[i] = a[i] * b[i];
      }
    }
  }
  for (const BlockPlan::ContrastExpand& ce : plan.contrast_expands) {
    const DesignBlock& blk = dm.blocks[static_cast<std::size_t>(ce.block_idx)];
    if (blk.kind == BlockKind::kCategorical) {
      const std::int32_t* codes = blk.cat_codes + row_beg;
      for (int k = 0; k < blk.cat_ncols; ++k) {
        double* dst = scratch + static_cast<std::size_t>(ce.first_scratch + k) * kBlockRows;
        for (int i = 0; i < count; ++i) {
          dst[i] = blk.contrasts[static_cast<std::size_t>(codes[i] - 1) * blk.cat_ncols + k];
        }
      }
    } else if (blk.kind == BlockKind::kCatNum) {
      const std::int32_t* codes = blk.cat_codes + row_beg;
      const int cw = blk.cat_ncols;
      const int n_num = static_cast<int>(blk.num_cols.size());
      for (int nj = 0; nj < n_num; ++nj) {
        const double* col = blk.num_cols[static_cast<std::size_t>(nj)] + row_beg;
        for (int k = 0; k < cw; ++k) {
          const int slot = ce.first_scratch + blk.catnum_local_col(nj, k, cw, n_num);
          double* dst = scratch + static_cast<std::size_t>(slot) * kBlockRows;
          for (int i = 0; i < count; ++i) {
            dst[i] = col[i] * blk.contrasts[static_cast<std::size_t>(codes[i] - 1) * cw + k];
          }
        }
      }
    } else if (blk.kind == BlockKind::kCatCat) {
      const std::int32_t* ca = blk.cat_codes + row_beg;
      const std::int32_t* cb = blk.cat_codes_b + row_beg;
      const int wa = blk.cat_width();
      const int wb = blk.cat_width_b();
      for (int kb = 0; kb < wb; ++kb) {
        for (int ka = 0; ka < wa; ++ka) {
          const int slot = ce.first_scratch + kb * wa + ka;
          double* dst = scratch + static_cast<std::size_t>(slot) * kBlockRows;
          for (int i = 0; i < count; ++i) {
            const double va = blk.is_fast_onehot()
                                  ? (blk.code_to_col(ca[i]) == ka ? 1.0 : 0.0)
                                  : blk.contrasts[static_cast<std::size_t>(ca[i] - 1) * wa + ka];
            const double vb = blk.is_fast_onehot_b()
                                  ? (blk.code_to_col_b(cb[i]) == kb ? 1.0 : 0.0)
                                  : blk.contrasts_b[static_cast<std::size_t>(cb[i] - 1) * wb + kb];
            dst[i] = va * vb;
          }
        }
      }
    }
  }
}

// Accumulate X^T W X (upper triangle) and X^T g over one L1/L2 row tile.
template <int W>
SM_INLINE void accumulate_tile(const DesignMatrix& dm, const BlockPlan& plan, std::size_t row_beg,
                               int count, const double* __restrict__ w,
                               const double* __restrict__ g, double* scratch, double* wx_tile,
                               double* x_row, double* tables, double* __restrict__ h_mat,
                               double* __restrict__ g_vec) {
  const int p = dm.n_cols;
  if (plan.n_scratch_cols > 0) {
    populate_tile_scratch<W>(dm, plan, row_beg, count, scratch);
  }

  // Resolve pointers for all dense columns in this tile (NULL means intercept 1.0).
  const int n_dense = static_cast<int>(plan.dense_cols.size());
  const double* ptr_stack[128];
  std::vector<const double*> ptr_heap;
  const double** dptrs = ptr_stack;
  if (n_dense > 128) {
    ptr_heap.resize(static_cast<std::size_t>(n_dense));
    dptrs = ptr_heap.data();
  }
  for (int a = 0; a < n_dense; ++a) {
    const DenseColRef& r = plan.dense_cols[static_cast<std::size_t>(a)];
    if (r.kind == 0) {
      dptrs[a] = nullptr;
    } else if (r.kind == 1) {
      dptrs[a] = r.ptr_a + row_beg;
    } else {
      dptrs[a] = scratch + static_cast<std::size_t>(r.scratch_idx) * kBlockRows;
    }
  }

  double sum_w = 0.0;
  double sum_g = 0.0;
  if (dm.has_intercept) {
    for (int i = 0; i < count; ++i) {
      sum_w += w[i];
      sum_g += g[i];
    }
  }

  // ---- 1. Dense x Dense (register-blocked 4x2 SIMD SYRK) + Dense gradient ----
  int a0 = 0;
  while (a0 < n_dense) {
    if (dptrs[a0] == nullptr) {
      const int ca = plan.dense_cols[static_cast<std::size_t>(a0)].col_idx;
      g_vec[ca] += sum_g;
      add_upper(h_mat, p, ca, ca, sum_w);
      for (int b = a0 + 1; b < n_dense; ++b) {
        const int cb = plan.dense_cols[static_cast<std::size_t>(b)].col_idx;
        add_upper(h_mat, p, ca, cb, dot_block<W>(w, dptrs[b], count));
      }
      ++a0;
      continue;
    }

    int grp = 0;
    int col_ids[4];
    const double* x_grp[4];
    while (grp < 4 && a0 + grp < n_dense && dptrs[a0 + grp] != nullptr) {
      col_ids[grp] = plan.dense_cols[static_cast<std::size_t>(a0 + grp)].col_idx;
      x_grp[grp] = dptrs[a0 + grp];
      double* wdst = wx_tile + static_cast<std::size_t>(grp) * kBlockRows;
      const double* xsrc = x_grp[grp];
      int i = 0;
      double g_tot = 0.0;
#if SM_HAVE_SIMD
      if constexpr (W >= 2) {
        using P = smkov::simd::pack<W>;
        P g_acc(0.0);
        for (; i + W <= count; i += W) {
          const P xv = P::load(xsrc + i);
          (xv * P::load(w + i)).store(wdst + i);
          g_acc += xv * P::load(g + i);
        }
        for (int lane = 0; lane < W; ++lane) {
          g_tot += g_acc[lane];
        }
      }
#endif
      for (; i < count; ++i) {
        wdst[i] = xsrc[i] * w[i];
        g_tot += xsrc[i] * g[i];
      }
      g_vec[col_ids[grp]] += g_tot;
      ++grp;
    }

    for (int u = 0; u < grp; ++u) {
      const double* wu = wx_tile + static_cast<std::size_t>(u) * kBlockRows;
      for (int v = u; v < grp; ++v) {
        add_upper(h_mat, p, col_ids[u], col_ids[v], dot_block<W>(wu, x_grp[v], count));
      }
    }

    int b = a0 + grp;
    if (grp == 4) {
      const double* wa0 = wx_tile;
      const double* wa1 = wx_tile + kBlockRows;
      const double* wa2 = wx_tile + 2 * kBlockRows;
      const double* wa3 = wx_tile + 3 * kBlockRows;
      for (; b + 1 < n_dense; b += 2) {
        if (dptrs[b] == nullptr || dptrs[b + 1] == nullptr) {
          break;
        }
        double tile[4][2];
        dot_4x2_tile<W>(wa0, wa1, wa2, wa3, dptrs[b], dptrs[b + 1], count, tile);
        const int cb0 = plan.dense_cols[static_cast<std::size_t>(b)].col_idx;
        const int cb1 = plan.dense_cols[static_cast<std::size_t>(b + 1)].col_idx;
        for (int u = 0; u < 4; ++u) {
          add_upper(h_mat, p, col_ids[u], cb0, tile[u][0]);
          add_upper(h_mat, p, col_ids[u], cb1, tile[u][1]);
        }
      }
    }
    for (; b < n_dense; ++b) {
      const int cb = plan.dense_cols[static_cast<std::size_t>(b)].col_idx;
      const double* xb = dptrs[b];
      if (xb == nullptr) {
        for (int u = 0; u < grp; ++u) {
          const double* wu = wx_tile + static_cast<std::size_t>(u) * kBlockRows;
          double acc = 0.0;
          for (int i = 0; i < count; ++i) {
            acc += wu[i];
          }
          add_upper(h_mat, p, col_ids[u], cb, acc);
        }
      } else {
        for (int u = 0; u < grp; ++u) {
          const double* wu = wx_tile + static_cast<std::size_t>(u) * kBlockRows;
          add_upper(h_mat, p, col_ids[u], cb, dot_block<W>(wu, xb, count));
        }
      }
    }
    a0 += grp;
  }

  // ---- 2. Factor-grouped algebraic tables + general high-cardinality fallbacks ----
  if (!plan.groups.empty() || !plan.fallback_catcats.empty()) {
    accumulate_factor_tables_tile<W>(plan, row_beg, count, w, g, dptrs, x_row, tables, h_mat, g_vec,
                                     p);
  }
}

// Compute default starting eta directly in-tile for iteration 1 (avoids O(N) init_eta buffer).
SM_INLINE void fill_default_init_eta(const FamilySpec& spec, const double* __restrict__ y,
                                     const double* __restrict__ pw, int count,
                                     double* __restrict__ eta) {
  if ((spec.family == FamilyKind::kPoisson || spec.family == FamilyKind::kQuasiPoisson ||
       spec.family == FamilyKind::kNegBinomial) &&
      spec.link == LinkKind::kLog) {
    const double log_01 = std::log(0.1);
    const double log_11 = std::log(1.1);
    for (int i = 0; i < count; ++i) {
      const double yi = y[i];
      if (yi == 0.0) {
        eta[i] = log_01;
      } else if (yi == 1.0) {
        eta[i] = log_11;
      } else {
        eta[i] = smkov::math::log(std::max(yi + 0.1, kMachEps));
      }
    }
    return;
  }
  for (int i = 0; i < count; ++i) {
    const double wi = pw != nullptr ? pw[i] : 1.0;
    eta[i] = link_fun(spec, default_mustart(spec, y[i], wi));
  }
}

// Execute one full IRLS accumulation sweep over [beg, end) for a single thread.
template <int W>
SM_INLINE void sweep_irls_range(const DesignMatrix& dm, const BlockPlan& plan, const EtaPlan* ep,
                                const FamilySpec& spec, const double* beta,
                                const double* init_eta_override, bool use_default_init_eta,
                                const double* y, const double* pw, const double* offset,
                                std::size_t beg, std::size_t end, ThreadWorkspace& ws) {
  ws.reset_accum(plan);
  const bool is_init_step = (init_eta_override != nullptr) || use_default_init_eta;
  for (std::size_t pos = beg; pos < end; pos += kBlockRows) {
    const int cnt = static_cast<int>(std::min<std::size_t>(kBlockRows, end - pos));
    if (init_eta_override != nullptr) {
      std::memcpy(ws.eta.data(), init_eta_override + pos, static_cast<std::size_t>(cnt) * 8);
    } else if (use_default_init_eta) {
      fill_default_init_eta(spec, y + pos, pw != nullptr ? (pw + pos) : nullptr, cnt,
                            ws.eta.data());
    } else {
      compute_eta_planned<W>(dm, *ep, beta, offset, pos, cnt, ws.eta.data());
    }
    bool blk_valid = true;
    ws.dev += eval_irls_block<W>(spec, ws.eta.data(), y + pos, pw != nullptr ? (pw + pos) : nullptr,
                                 cnt, ws.w_buf.data(), ws.g_buf.data(), blk_valid);
    if (!blk_valid) {
      ws.valid = false;
    }
    if (is_init_step) {
      // Iteration 0 from mustart/etastart solves for beta_1 directly (not delta):
      // rhs = X^T (w * (eta - offset) + g).
      for (int i = 0; i < cnt; ++i) {
        const double off_i = offset != nullptr ? offset[pos + i] : 0.0;
        ws.g_buf[static_cast<std::size_t>(i)] +=
            ws.w_buf[static_cast<std::size_t>(i)] * (ws.eta[static_cast<std::size_t>(i)] - off_i);
      }
    }
    accumulate_tile<W>(dm, plan, pos, cnt, ws.w_buf.data(), ws.g_buf.data(), ws.scratch.data(),
                       ws.wx_tile.data(), ws.x_row.data(), ws.tables.data(), ws.h_mat.data(),
                       ws.g_vec.data());
  }
  if (plan.has_fast_tables) {
    flush_factor_tables(plan, ws.tables.data(), ws.h_mat.data(), ws.g_vec.data(), dm.n_cols);
  }
}

template <int W>
SM_INLINE double sweep_deviance_range(const DesignMatrix& dm, const EtaPlan& ep,
                                      const FamilySpec& spec, const double* beta, const double* y,
                                      const double* pw, const double* offset, std::size_t beg,
                                      std::size_t end, double* eta_buf, bool& all_valid) {
  double total_dev = 0.0;
  all_valid = true;
  for (std::size_t pos = beg; pos < end; pos += kBlockRows) {
    const int cnt = static_cast<int>(std::min<std::size_t>(kBlockRows, end - pos));
    compute_eta_planned<W>(dm, ep, beta, offset, pos, cnt, eta_buf);
    bool blk_valid = true;
    total_dev += eval_deviance_block<W>(spec, eta_buf, y + pos,
                                        pw != nullptr ? (pw + pos) : nullptr, cnt, blk_valid);
    if (!blk_valid) {
      all_valid = false;
      return std::numeric_limits<double>::infinity();
    }
  }
  return total_dev;
}

#if SM_HAVE_SIMD
SM_FLATTEN inline void compute_eta_base(const DesignMatrix& dm, const EtaPlan& ep,
                                        const double* beta_clean, const double* offset,
                                        std::size_t row_beg, int cnt, double* eta_out) {
  compute_eta_planned<SM_NATIVE_WIDTH>(dm, ep, beta_clean, offset, row_beg, cnt, eta_out);
}
#if SM_X86_DISPATCH
__attribute__((target("avx2,fma"), flatten)) inline void compute_eta_avx2(
    const DesignMatrix& dm, const EtaPlan& ep, const double* beta_clean, const double* offset,
    std::size_t row_beg, int cnt, double* eta_out) {
  compute_eta_planned<4>(dm, ep, beta_clean, offset, row_beg, cnt, eta_out);
}
#endif
#endif

// Vectorised predict pass over [beg, end) for link or response scale (no se.fit).
template <int W>
SM_INLINE void sweep_predict_range(const DesignMatrix& dm, const EtaPlan& ep,
                                   const FamilySpec& spec, const double* beta_clean,
                                   const double* offset, bool response_scale, std::size_t beg,
                                   std::size_t end, double* fit_out) {
  for (std::size_t pos = beg; pos < end; pos += kBlockRows) {
    const int cnt = static_cast<int>(std::min<std::size_t>(kBlockRows, end - pos));
    double* dst = fit_out + pos;
    compute_eta_planned<W>(dm, ep, beta_clean, offset, pos, cnt, dst);
    if (!response_scale || spec.link == LinkKind::kIdentity) {
      continue;
    }
#if SM_HAVE_SIMD
    if constexpr (W >= 2) {
      using P = smkov::simd::pack<W>;
      if (spec.link == LinkKind::kLog) {
        int i = 0;
        const P emax(kExpMax);
        const P emin(kExpMin);
        const P eps(kMachEps);
        for (; i + W <= cnt; i += W) {
          const P e = smkov::math::fmin(emax, smkov::math::fmax(emin, P::load(dst + i)));
          smkov::math::fmax(smkov::math::exp(e), eps).store(dst + i);
        }
        for (; i < cnt; ++i) {
          dst[i] = link_inv(spec, dst[i]);
        }
        continue;
      }
      if (spec.link == LinkKind::kLogit) {
        int i = 0;
        const P bnd(kLogitBound);
        const P neg_bnd(-kLogitBound);
        const P eps(kProbEps);
        const P one_m_eps(1.0 - kProbEps);
        for (; i + W <= cnt; i += W) {
          const P e = smkov::math::fmin(bnd, smkov::math::fmax(neg_bnd, P::load(dst + i)));
          smkov::math::fmin(one_m_eps, smkov::math::fmax(eps, smkov::math::sigmoid(e)))
              .store(dst + i);
        }
        for (; i < cnt; ++i) {
          dst[i] = link_inv(spec, dst[i]);
        }
        continue;
      }
    }
#endif
    for (int i = 0; i < cnt; ++i) {
      dst[i] = link_inv(spec, dst[i]);
    }
  }
}

#if SM_HAVE_SIMD
SM_FLATTEN inline void sweep_predict_base(const DesignMatrix& dm, const EtaPlan& ep,
                                          const FamilySpec& spec, const double* beta_clean,
                                          const double* offset, bool response_scale,
                                          std::size_t beg, std::size_t end, double* fit_out) {
  sweep_predict_range<SM_NATIVE_WIDTH>(dm, ep, spec, beta_clean, offset, response_scale, beg, end,
                                       fit_out);
}
#if SM_X86_DISPATCH
__attribute__((target("avx2,fma"), flatten)) inline void sweep_predict_avx2(
    const DesignMatrix& dm, const EtaPlan& ep, const FamilySpec& spec, const double* beta_clean,
    const double* offset, bool response_scale, std::size_t beg, std::size_t end, double* fit_out) {
  sweep_predict_range<4>(dm, ep, spec, beta_clean, offset, response_scale, beg, end, fit_out);
}
#endif
#else
inline void sweep_predict_base(const DesignMatrix& dm, const EtaPlan& ep, const FamilySpec& spec,
                               const double* beta_clean, const double* offset, bool response_scale,
                               std::size_t beg, std::size_t end, double* fit_out) {
  sweep_predict_range<1>(dm, ep, spec, beta_clean, offset, response_scale, beg, end, fit_out);
}
#endif

// Runtime x86-64 AVX2+FMA dispatch wrappers (same CRAN-safe contract as tabulate.h).
#if SM_HAVE_SIMD
SM_FLATTEN inline void sweep_irls_base(const DesignMatrix& dm, const BlockPlan& plan,
                                       const EtaPlan* ep, const FamilySpec& spec,
                                       const double* beta, const double* init_eta,
                                       bool use_default_init_eta, const double* y, const double* pw,
                                       const double* offset, std::size_t beg, std::size_t end,
                                       ThreadWorkspace& ws) {
  sweep_irls_range<SM_NATIVE_WIDTH>(dm, plan, ep, spec, beta, init_eta, use_default_init_eta, y, pw,
                                    offset, beg, end, ws);
}

SM_FLATTEN inline double sweep_dev_base(const DesignMatrix& dm, const EtaPlan& ep,
                                        const FamilySpec& spec, const double* beta, const double* y,
                                        const double* pw, const double* offset, std::size_t beg,
                                        std::size_t end, double* eta_buf, bool& valid) {
  return sweep_deviance_range<SM_NATIVE_WIDTH>(dm, ep, spec, beta, y, pw, offset, beg, end, eta_buf,
                                               valid);
}

#if SM_X86_DISPATCH
__attribute__((target("avx2,fma"), flatten)) inline void sweep_irls_avx2(
    const DesignMatrix& dm, const BlockPlan& plan, const EtaPlan* ep, const FamilySpec& spec,
    const double* beta, const double* init_eta, bool use_default_init_eta, const double* y,
    const double* pw, const double* offset, std::size_t beg, std::size_t end, ThreadWorkspace& ws) {
  sweep_irls_range<4>(dm, plan, ep, spec, beta, init_eta, use_default_init_eta, y, pw, offset, beg,
                      end, ws);
}

__attribute__((target("avx2,fma"), flatten)) inline double sweep_dev_avx2(
    const DesignMatrix& dm, const EtaPlan& ep, const FamilySpec& spec, const double* beta,
    const double* y, const double* pw, const double* offset, std::size_t beg, std::size_t end,
    double* eta_buf, bool& valid) {
  return sweep_deviance_range<4>(dm, ep, spec, beta, y, pw, offset, beg, end, eta_buf, valid);
}
#endif
#else
inline void sweep_irls_base(const DesignMatrix& dm, const BlockPlan& plan, const EtaPlan* ep,
                            const FamilySpec& spec, const double* beta, const double* init_eta,
                            bool use_default_init_eta, const double* y, const double* pw,
                            const double* offset, std::size_t beg, std::size_t end,
                            ThreadWorkspace& ws) {
  sweep_irls_range<1>(dm, plan, ep, spec, beta, init_eta, use_default_init_eta, y, pw, offset, beg,
                      end, ws);
}

inline double sweep_dev_base(const DesignMatrix& dm, const EtaPlan& ep, const FamilySpec& spec,
                             const double* beta, const double* y, const double* pw,
                             const double* offset, std::size_t beg, std::size_t end,
                             double* eta_buf, bool& valid) {
  return sweep_deviance_range<1>(dm, ep, spec, beta, y, pw, offset, beg, end, eta_buf, valid);
}
#endif

inline bool use_avx2_dispatch() {
#if SM_HAVE_SIMD && SM_X86_DISPATCH
  return smkov::detail::cpu_has_avx2_fma();
#else
  return false;
#endif
}

inline void run_irls_pass(const DesignMatrix& dm, const BlockPlan& plan, const FamilySpec& spec,
                          const double* beta, const double* init_eta, bool use_default_init_eta,
                          const double* y, const double* pw, const double* offset, int team,
                          std::vector<ThreadWorkspace>& workspaces, double* h_out, double* g_out,
                          double& dev_out, bool& valid_out) {
  const int p = dm.n_cols;
  const bool avx2 = use_avx2_dispatch();
  EtaPlan ep;
  const EtaPlan* ep_ptr = nullptr;
  if (init_eta == nullptr && !use_default_init_eta) {
    ep = build_eta_plan(dm, beta);
    ep_ptr = &ep;
  }

  smkov::threading::for_static(team, dm.n_rows, [&](int tid, std::size_t beg, std::size_t end) {
    ThreadWorkspace& ws = workspaces[static_cast<std::size_t>(tid)];
#if SM_HAVE_SIMD && SM_X86_DISPATCH
    if (avx2) {
      sweep_irls_avx2(dm, plan, ep_ptr, spec, beta, init_eta, use_default_init_eta, y, pw, offset,
                      beg, end, ws);
      return;
    }
#else
    (void)avx2;
#endif
    sweep_irls_base(dm, plan, ep_ptr, spec, beta, init_eta, use_default_init_eta, y, pw, offset,
                    beg, end, ws);
  });

  const std::size_t pp = static_cast<std::size_t>(p) * static_cast<std::size_t>(p);
  std::fill_n(h_out, pp, 0.0);
  std::fill_n(g_out, p, 0.0);
  dev_out = 0.0;
  valid_out = true;

  for (int t = 0; t < team; ++t) {
    const ThreadWorkspace& ws = workspaces[static_cast<std::size_t>(t)];
    if (!ws.valid) {
      valid_out = false;
    }
    dev_out += ws.dev;
    for (int i = 0; i < p; ++i) {
      g_out[i] += ws.g_vec[static_cast<std::size_t>(i)];
    }
  }
  if (team > 1 && p >= 64) {
    smkov::threading::for_static(std::min(team, p / 16), p, [&](int, int ibeg, int iend) {
      for (int i = ibeg; i < iend; ++i) {
        const std::size_t row_off = static_cast<std::size_t>(i) * p;
        for (int t = 0; t < team; ++t) {
          const double* src = workspaces[static_cast<std::size_t>(t)].h_mat.data() + row_off;
          for (int j = i; j < p; ++j) {
            h_out[row_off + j] += src[j];
          }
        }
      }
    });
  } else {
    for (int t = 0; t < team; ++t) {
      const ThreadWorkspace& ws = workspaces[static_cast<std::size_t>(t)];
      for (int i = 0; i < p; ++i) {
        const std::size_t row_off = static_cast<std::size_t>(i) * p;
        for (int j = i; j < p; ++j) {
          h_out[row_off + j] += ws.h_mat[row_off + j];
        }
      }
    }
  }
}

inline double run_deviance_pass(const DesignMatrix& dm, const FamilySpec& spec, const double* beta,
                                const double* y, const double* pw, const double* offset, int team,
                                std::vector<ThreadWorkspace>& workspaces, bool& valid_out) {
  const bool avx2 = use_avx2_dispatch();
  const EtaPlan ep = build_eta_plan(dm, beta);
  std::vector<double> t_dev(static_cast<std::size_t>(team), 0.0);
  std::vector<int> t_val(static_cast<std::size_t>(team), 1);

  smkov::threading::for_static(team, dm.n_rows, [&](int tid, std::size_t beg, std::size_t end) {
    ThreadWorkspace& ws = workspaces[static_cast<std::size_t>(tid)];
    bool ok = true;
    double d = 0.0;
#if SM_HAVE_SIMD && SM_X86_DISPATCH
    if (avx2) {
      d = sweep_dev_avx2(dm, ep, spec, beta, y, pw, offset, beg, end, ws.eta.data(), ok);
    } else {
      d = sweep_dev_base(dm, ep, spec, beta, y, pw, offset, beg, end, ws.eta.data(), ok);
    }
#else
    (void)avx2;
    d = sweep_dev_base(dm, ep, spec, beta, y, pw, offset, beg, end, ws.eta.data(), ok);
#endif
    t_dev[static_cast<std::size_t>(tid)] = d;
    t_val[static_cast<std::size_t>(tid)] = ok ? 1 : 0;
  });

  double total = 0.0;
  valid_out = true;
  for (int t = 0; t < team; ++t) {
    if (!t_val[static_cast<std::size_t>(t)]) {
      valid_out = false;
    }
    total += t_dev[static_cast<std::size_t>(t)];
  }
  return total;
}

// Extract one covariate row x_row[0..p) for se.fit and streaming TSQR (zero-copy).
SM_INLINE void extract_design_row(const DesignMatrix& dm, std::size_t row, double* x_row) {
  std::fill_n(x_row, dm.n_cols, 0.0);
  for (const DesignBlock& blk : dm.blocks) {
    double* dst = x_row + blk.col_offset;
    visit_design_block_row<DesignRowUse::kMaterialize>(
        blk, row, [&](int col) { dst[col] = 1.0; },
        [&](int col, double value) { dst[col] = value; },
        [&](const double* values, int width) {
          std::memcpy(dst, values, static_cast<std::size_t>(width) * sizeof(double));
        });
  }
}

}  // namespace detail
}  // namespace glm
}  // namespace smkov

#endif  // SMKOV_GLM_DETAIL_GLM_IRLS_SWEEP_H
