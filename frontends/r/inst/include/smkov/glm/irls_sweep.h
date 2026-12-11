// Single-pass L1-blocked SIMD + OpenMP IRLS/deviance/predict sweeps.
//
// Evaluates linear predictors via hoisted EtaPlan LUTs, family weights/scores,
// and structured Gram matrices X^T W X in L1/L2-resident row tiles with guarded
// x86-64 AVX2+FMA dispatch and exact factor-grouped algebraic table reduction.

#ifndef SMKOV_GLM_IRLS_SWEEP_H
#define SMKOV_GLM_IRLS_SWEEP_H

#include <smkov/base/error.h>
#include <smkov/base/fastmath.h>
#include <smkov/base/parallel.h>
#include <smkov/base/simd.h>
#include <smkov/cpu/plugin.h>
#include <smkov/glm/design.h>
#include <smkov/glm/factor_gram.h>
#include <smkov/glm/family.h>
#include <smkov/glm/linalg.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <string_view>
#include <vector>

namespace smkov {
namespace glm {

enum class CompressMode : int { kAuto = 0, kOn = 1, kOff = 2 };

inline constexpr std::array<std::string_view, 3> kCompressModeNames{"auto", "on", "off"};
inline constexpr std::size_t kKeepFittedAutoMaxRows = 10000;

inline CompressMode parse_compress_mode(std::string_view mode) {
  for (std::size_t i = 0; i < kCompressModeNames.size(); ++i) {
    if (mode == kCompressModeNames[i])
      return static_cast<CompressMode>(i);
  }
  fail("`compress` must be 'auto', 'on' or 'off'.");
}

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
  bool used_tsqr = false;
  bool used_dqrdc2_chol = false;
  bool used_iter_refinement = false;
  bool used_full_scale_retry = false;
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

template <int W>
SM_INLINE void sweep_residual_grad_range(const DesignMatrix& dm, const EtaPlan* ep_beta,
                                         const EtaPlan& ep_x, const FamilySpec& spec,
                                         const double* init_eta_override, bool use_default_init_eta,
                                         const double* y, const double* pw, const double* offset,
                                         std::size_t beg, std::size_t end, double* g_local) {
  const int p = dm.n_cols;
  std::fill_n(g_local, p, 0.0);
  double eta_buf[kBlockRows];
  double deta_buf[kBlockRows];
  double w_buf[kBlockRows];
  double g_buf[kBlockRows];
  double r_buf[kBlockRows];
  const bool is_init_step = (init_eta_override != nullptr) || use_default_init_eta;

  for (std::size_t pos = beg; pos < end; pos += kBlockRows) {
    const int cnt = static_cast<int>(std::min<std::size_t>(kBlockRows, end - pos));
    if (init_eta_override != nullptr) {
      std::memcpy(eta_buf, init_eta_override + pos, static_cast<std::size_t>(cnt) * sizeof(double));
    } else if (use_default_init_eta) {
      fill_default_init_eta(spec, y + pos, pw != nullptr ? (pw + pos) : nullptr, cnt, eta_buf);
    } else {
      compute_eta_planned<W>(dm, *ep_beta, nullptr, offset, pos, cnt, eta_buf);
    }
    compute_eta_planned<W>(dm, ep_x, nullptr, nullptr, pos, cnt, deta_buf);

    bool blk_valid = true;
    (void)eval_irls_block<W>(spec, eta_buf, y + pos, pw != nullptr ? (pw + pos) : nullptr, cnt,
                             w_buf, g_buf, blk_valid);

    if (is_init_step) {
      for (int i = 0; i < cnt; ++i) {
        const double off_i = (offset != nullptr) ? offset[pos + static_cast<std::size_t>(i)] : 0.0;
        r_buf[i] = g_buf[i] + w_buf[i] * ((eta_buf[i] - off_i) - deta_buf[i]);
      }
    } else {
      for (int i = 0; i < cnt; ++i) {
        r_buf[i] = g_buf[i] - w_buf[i] * deta_buf[i];
      }
    }

    for (const DesignBlock& blk : dm.blocks) {
      double* g_dst = g_local + blk.col_offset;
      switch (blk.kind) {
        case BlockKind::kIntercept: {
          double s = 0.0;
          for (int i = 0; i < cnt; ++i) {
            s += r_buf[i];
          }
          g_dst[0] += s;
          break;
        }
        case BlockKind::kDense: {
          const int nc = static_cast<int>(blk.num_cols.size());
          for (int j = 0; j < nc; ++j) {
            g_dst[j] += dot_block<W>(blk.num_cols[static_cast<std::size_t>(j)] + pos, r_buf, cnt);
          }
          break;
        }
        case BlockKind::kCategorical: {
          if (blk.is_fast_onehot()) {
            const std::int32_t* codes = blk.cat_codes + pos;
            for (int i = 0; i < cnt; ++i) {
              const int col = blk.code_to_col(codes[i]);
              if (col >= 0) {
                g_dst[col] += r_buf[i];
              }
            }
            break;
          }
          for (int i = 0; i < cnt; ++i) {
            const double ri = r_buf[i];
            if (ri == 0.0) {
              continue;
            }
            visit_design_block_row<DesignRowUse::kDotProduct>(
                blk, pos + static_cast<std::size_t>(i), [&](int col) { g_dst[col] += ri; },
                [&](int col, double val) { g_dst[col] += ri * val; });
          }
          break;
        }
        case BlockKind::kCatNum: {
          if (blk.is_fast_onehot()) {
            const std::int32_t* codes = blk.cat_codes + pos;
            const int cw = blk.cat_width();
            const int n_num = static_cast<int>(blk.num_cols.size());
            for (int i = 0; i < cnt; ++i) {
              const int col = blk.code_to_col(codes[i]);
              if (col < 0) {
                continue;
              }
              const double ri = r_buf[i];
              const std::size_t row = pos + static_cast<std::size_t>(i);
              for (int nj = 0; nj < n_num; ++nj) {
                g_dst[blk.catnum_local_col(nj, col, cw, n_num)] +=
                    ri * blk.num_cols[static_cast<std::size_t>(nj)][row];
              }
            }
            break;
          }
          for (int i = 0; i < cnt; ++i) {
            const double ri = r_buf[i];
            if (ri == 0.0) {
              continue;
            }
            visit_design_block_row<DesignRowUse::kDotProduct>(
                blk, pos + static_cast<std::size_t>(i), [&](int col) { g_dst[col] += ri; },
                [&](int col, double val) { g_dst[col] += ri * val; });
          }
          break;
        }
        default: {
          for (int i = 0; i < cnt; ++i) {
            const double ri = r_buf[i];
            if (ri == 0.0) {
              continue;
            }
            visit_design_block_row<DesignRowUse::kDotProduct>(
                blk, pos + static_cast<std::size_t>(i), [&](int col) { g_dst[col] += ri; },
                [&](int col, double val) { g_dst[col] += ri * val; });
          }
          break;
        }
      }
    }
  }
}

#if SM_HAVE_SIMD
SM_FLATTEN inline void sweep_residual_grad_base(const DesignMatrix& dm, const EtaPlan* ep_beta,
                                                const EtaPlan& ep_x, const FamilySpec& spec,
                                                const double* init_eta_override,
                                                bool use_default_init_eta, const double* y,
                                                const double* pw, const double* offset,
                                                std::size_t beg, std::size_t end, double* g_local) {
  sweep_residual_grad_range<SM_NATIVE_WIDTH>(dm, ep_beta, ep_x, spec, init_eta_override,
                                             use_default_init_eta, y, pw, offset, beg, end,
                                             g_local);
}
#if SM_X86_DISPATCH
__attribute__((target("avx2,fma"), flatten)) inline void sweep_residual_grad_avx2(
    const DesignMatrix& dm, const EtaPlan* ep_beta, const EtaPlan& ep_x, const FamilySpec& spec,
    const double* init_eta_override, bool use_default_init_eta, const double* y, const double* pw,
    const double* offset, std::size_t beg, std::size_t end, double* g_local) {
  sweep_residual_grad_range<4>(dm, ep_beta, ep_x, spec, init_eta_override, use_default_init_eta, y,
                               pw, offset, beg, end, g_local);
}
#endif
#else
inline void sweep_residual_grad_base(const DesignMatrix& dm, const EtaPlan* ep_beta,
                                     const EtaPlan& ep_x, const FamilySpec& spec,
                                     const double* init_eta_override, bool use_default_init_eta,
                                     const double* y, const double* pw, const double* offset,
                                     std::size_t beg, std::size_t end, double* g_local) {
  sweep_residual_grad_range<1>(dm, ep_beta, ep_x, spec, init_eta_override, use_default_init_eta, y,
                               pw, offset, beg, end, g_local);
}
#endif

// Exact O(N * nnz) IRLS normal-equation residual gradient X^T (g - W X x_try)
// for Bjorck iterative refinement on normal equations.
inline void run_irls_residual_grad_pass(const DesignMatrix& dm, const FamilySpec& spec,
                                        const double* cur_beta, const double* x_try,
                                        const double* init_eta, bool use_default_init_eta,
                                        const double* y, const double* pw, const double* offset,
                                        int team, double* r_grad_out) {
  const int p = dm.n_cols;
  const bool avx2 = use_avx2_dispatch();
  EtaPlan ep_beta;
  const EtaPlan* ep_beta_ptr = nullptr;
  if (init_eta == nullptr && !use_default_init_eta) {
    ep_beta = build_eta_plan(dm, cur_beta);
    ep_beta_ptr = &ep_beta;
  }
  const EtaPlan ep_x = build_eta_plan(dm, x_try);

  std::vector<std::vector<double>> thread_g(static_cast<std::size_t>(team),
                                            std::vector<double>(static_cast<std::size_t>(p), 0.0));
  smkov::threading::for_static(team, dm.n_rows, [&](int tid, std::size_t beg, std::size_t end) {
    double* dst = thread_g[static_cast<std::size_t>(tid)].data();
#if SM_HAVE_SIMD && SM_X86_DISPATCH
    if (avx2) {
      sweep_residual_grad_avx2(dm, ep_beta_ptr, ep_x, spec, init_eta, use_default_init_eta, y, pw,
                               offset, beg, end, dst);
      return;
    }
#else
    (void)avx2;
#endif
    sweep_residual_grad_base(dm, ep_beta_ptr, ep_x, spec, init_eta, use_default_init_eta, y, pw,
                             offset, beg, end, dst);
  });

  std::fill_n(r_grad_out, p, 0.0);
  for (int t = 0; t < team; ++t) {
    const double* src = thread_g[static_cast<std::size_t>(t)].data();
    for (int j = 0; j < p; ++j) {
      r_grad_out[j] += src[j];
    }
  }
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

// Overflow- and underflow-safe Euclidean norm of contiguous vector `v[0..len)`.
template <int W>
SM_INLINE double tsqr_vec_norm(const double* v, int len) {
  if (len <= 0) {
    return 0.0;
  }
  const double s2 = dot_block<W>(v, v, len);
  if (s2 > 1e-200 && s2 < 1e200 && std::isfinite(s2)) {
    return std::sqrt(s2);
  }
  double max_a = 0.0;
  for (int i = 0; i < len; ++i) {
    const double a = std::fabs(v[i]);
    if (a > max_a) {
      max_a = a;
    }
  }
  if (!(max_a > 0.0) || !std::isfinite(max_a)) {
    return max_a;
  }
  const double inv_m = 1.0 / max_a;
  double scaled_s2 = 0.0;
  for (int i = 0; i < len; ++i) {
    const double x = v[i] * inv_m;
    scaled_s2 += x * x;
  }
  return max_a * std::sqrt(scaled_s2);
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
// Uses a 1-pass scan + nonzero-row compaction on normal magnitudes, falling back
// to scaled 2-pass only when magnitudes risk overflow or underflow.
template <int W>
SM_INLINE void tsqr_apply_householder_col(double* buf, int pivot, int col, int tail_start, int m,
                                          int stride, double* tmp) {
  double* pivot_row = buf + static_cast<std::size_t>(pivot) * static_cast<std::size_t>(stride);
  const int max_tail_rows = m - tail_start;
  if (max_tail_rows <= 0) {
    return;
  }
  int nz_idx_stack[256];
  double nz_val_stack[256];
  std::vector<int> nz_idx_heap;
  std::vector<double> nz_val_heap;
  int* nz_idx = nz_idx_stack;
  double* nz_val = nz_val_stack;
  if (max_tail_rows > 256) {
    nz_idx_heap.resize(static_cast<std::size_t>(max_tail_rows));
    nz_val_heap.resize(static_cast<std::size_t>(max_tail_rows));
    nz_idx = nz_idx_heap.data();
    nz_val = nz_val_heap.data();
  }

  int n_nz = 0;
  double tail_norm2 = 0.0;
  for (int i = tail_start; i < m; ++i) {
    const double v = buf[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + col];
    if (v != 0.0) {
      nz_idx[n_nz] = i;
      nz_val[n_nz] = v;
      ++n_nz;
      tail_norm2 += v * v;
    }
  }
  if (n_nz == 0) {
    return;
  }

  const double x0_raw = pivot_row[col];
  const double sum_sq = x0_raw * x0_raw + tail_norm2;
  double v0 = 0.0;
  double beta_h = 0.0;
  if (sum_sq > 1e-200 && sum_sq < 1e200 && std::isfinite(sum_sq)) {
    const double norm = std::sqrt(sum_sq);
    const double alpha = (x0_raw >= 0.0) ? -norm : norm;
    v0 = x0_raw - alpha;
    const double v_norm2 = v0 * v0 + tail_norm2;
    if (!(v_norm2 > 0.0)) {
      return;
    }
    beta_h = 2.0 / v_norm2;
    pivot_row[col] = alpha;
  } else {
    double max_tail = 0.0;
    for (int t = 0; t < n_nz; ++t) {
      const double a = std::fabs(nz_val[t]);
      if (a > max_tail) {
        max_tail = a;
      }
    }
    if (!(max_tail > 0.0) || !std::isfinite(max_tail) || !std::isfinite(x0_raw)) {
      return;
    }
    const double scale = std::max(std::fabs(x0_raw), max_tail);
    const double inv_scale = 1.0 / scale;
    double scaled_tail_n2 = 0.0;
    for (int t = 0; t < n_nz; ++t) {
      const double v = nz_val[t] * inv_scale;
      nz_val[t] = v;
      scaled_tail_n2 += v * v;
    }
    const double x0 = x0_raw * inv_scale;
    const double norm = std::sqrt(x0 * x0 + scaled_tail_n2);
    const double alpha = (x0 >= 0.0) ? -norm : norm;
    v0 = x0 - alpha;
    const double v_norm2 = v0 * v0 + scaled_tail_n2;
    if (!(v_norm2 > 0.0)) {
      return;
    }
    beta_h = 2.0 / v_norm2;
    pivot_row[col] = alpha * scale;
  }

  const int rem = stride - (col + 1);
  for (int j = 0; j < rem; ++j) {
    tmp[j] = v0 * pivot_row[col + 1 + j];
  }
  for (int t = 0; t < n_nz; ++t) {
    const double* row =
        buf + static_cast<std::size_t>(nz_idx[t]) * static_cast<std::size_t>(stride);
    axpy_row<W>(tmp, row + col + 1, nz_val[t], rem);
  }
  tsqr_scale_row<W>(tmp, -beta_h, rem);
  axpy_row<W>(pivot_row + col + 1, tmp, v0, rem);
  for (int t = 0; t < n_nz; ++t) {
    double* row = buf + static_cast<std::size_t>(nz_idx[t]) * static_cast<std::size_t>(stride);
    axpy_row<W>(row + col + 1, tmp, nz_val[t], rem);
    row[col] = 0.0;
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

// Exploits upper-triangular structure of BOTH stacked blocks [R1(n_top); R2(tt)]
// so step k touches only rows [n_top, n_top + min(tt, k + 1)).
template <int W>
SM_INLINE int tsqr_reduce_upper_plus_upper(double* buf, int n_top, int tt, int p, int stride,
                                           double* tmp) {
  if (tt <= 0) {
    return n_top;
  }
  if (n_top == 0) {
    return std::min(tt, p);
  }
  const int m = n_top + tt;
  for (int k = 0; k < n_top; ++k) {
    const int tail_end = std::min(m, n_top + k + 1);
    tsqr_apply_householder_col<W>(buf, k, k, n_top, tail_end, stride, tmp);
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
// Transposes into contiguous column-major storage for SIMD dots/axpy, O(p) pointer-rotation
// dqrdc2 pivoting, and LINPACK norm downdating with exact recomputation guards.
template <int W>
SM_INLINE void pivoted_qr_solve_from_r_impl(const std::vector<double>& r_aug, int n_top, int p,
                                            double rank_tol, const std::vector<int>* fixed_zero,
                                            PivotedCholResult& chol_out, double* sol_out,
                                            double* g_out, double* h_diag_out) {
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

  // Transpose row-major r_aug (n_top x (p+1)) into column-major col_mat ((p+1) x n_top).
  std::vector<double> col_mat(static_cast<std::size_t>(stride) * static_cast<std::size_t>(n_top),
                              0.0);
  std::vector<double*> col_ptr(static_cast<std::size_t>(p));
  for (int j = 0; j < p; ++j) {
    double* dst = col_mat.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(n_top);
    col_ptr[static_cast<std::size_t>(j)] = dst;
    if (fixed_zero != nullptr && (*fixed_zero)[static_cast<std::size_t>(j)]) {
      continue;
    }
    for (int i = 0; i < n_top; ++i) {
      dst[i] = r_aug[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + j];
    }
  }
  double* rhs_col = col_mat.data() + static_cast<std::size_t>(p) * static_cast<std::size_t>(n_top);
  for (int i = 0; i < n_top; ++i) {
    rhs_col[i] = r_aug[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) + p];
  }

  // Exact original column norms (overflow-safe) and score g = R^T rhs before pivoting.
  std::vector<double> orig_norm(static_cast<std::size_t>(p), 0.0);
  std::vector<double> rem_norm(static_cast<std::size_t>(p), 0.0);
  std::vector<double> saved_norm(static_cast<std::size_t>(p), 0.0);
  int n_nonzero = 0;
  for (int j = 0; j < p; ++j) {
    const double* cj = col_ptr[static_cast<std::size_t>(j)];
    const double gj = dot_block<W>(cj, rhs_col, n_top);
    const double nj = tsqr_vec_norm<W>(cj, n_top);
    h_diag_out[j] = nj * nj;
    g_out[j] = gj;
    if (nj > 0.0 && std::isfinite(nj)) {
      orig_norm[static_cast<std::size_t>(j)] = nj;
      rem_norm[static_cast<std::size_t>(j)] = nj;
      saved_norm[static_cast<std::size_t>(j)] = nj;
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
      double rn = rem_norm[static_cast<std::size_t>(k)];
      double ratio = (on > 0.0) ? (rn / on) : 0.0;
      if (on > 0.0 && std::isfinite(ratio) && ratio > qr_tol) {
        min_ratio = std::min(min_ratio, ratio);
        break;
      }
      if (on > 0.0 && rn != saved_norm[static_cast<std::size_t>(k)]) {
        rn = tsqr_vec_norm<W>(col_ptr[static_cast<std::size_t>(k)] + k, n_top - k);
        rem_norm[static_cast<std::size_t>(k)] = rn;
        saved_norm[static_cast<std::size_t>(k)] = rn;
        ratio = rn / on;
        if (std::isfinite(ratio) && ratio > qr_tol) {
          min_ratio = std::min(min_ratio, ratio);
          break;
        }
      }
      if (std::isfinite(ratio) && ratio > 0.0) {
        chol_out.max_rejected_eq_pivot = std::max(chol_out.max_rejected_eq_pivot, ratio * ratio);
      }
      const int dropped_piv = chol_out.pivot[static_cast<std::size_t>(k)];
      const double dropped_on = orig_norm[static_cast<std::size_t>(k)];
      const double dropped_rn = rem_norm[static_cast<std::size_t>(k)];
      const double dropped_sn = saved_norm[static_cast<std::size_t>(k)];
      double* dropped_ptr = col_ptr[static_cast<std::size_t>(k)];
      for (int j = k; j < p - 1; ++j) {
        chol_out.pivot[static_cast<std::size_t>(j)] =
            chol_out.pivot[static_cast<std::size_t>(j + 1)];
        orig_norm[static_cast<std::size_t>(j)] = orig_norm[static_cast<std::size_t>(j + 1)];
        rem_norm[static_cast<std::size_t>(j)] = rem_norm[static_cast<std::size_t>(j + 1)];
        saved_norm[static_cast<std::size_t>(j)] = saved_norm[static_cast<std::size_t>(j + 1)];
        col_ptr[static_cast<std::size_t>(j)] = col_ptr[static_cast<std::size_t>(j + 1)];
      }
      chol_out.pivot[static_cast<std::size_t>(p - 1)] = dropped_piv;
      orig_norm[static_cast<std::size_t>(p - 1)] = dropped_on;
      rem_norm[static_cast<std::size_t>(p - 1)] = dropped_rn;
      saved_norm[static_cast<std::size_t>(p - 1)] = dropped_sn;
      col_ptr[static_cast<std::size_t>(p - 1)] = dropped_ptr;
      --k_rem;
    }
    if (k >= k_rem) {
      break;
    }

    double* ck = col_ptr[static_cast<std::size_t>(k)];
    const int len = n_top - k;
    const int tail_len = len - 1;
    if (tail_len > 0) {
      const double x0_raw = ck[k];
      const double tail_n2 = dot_block<W>(ck + k + 1, ck + k + 1, tail_len);
      if (tail_n2 > 0.0 || !std::isfinite(tail_n2)) {
        const double sum_sq = x0_raw * x0_raw + tail_n2;
        double v0 = 0.0;
        double beta_h = 0.0;
        bool reflect_ok = false;
        if (sum_sq > 1e-200 && sum_sq < 1e200 && std::isfinite(sum_sq)) {
          const double norm = std::sqrt(sum_sq);
          const double alpha = (x0_raw >= 0.0) ? -norm : norm;
          v0 = x0_raw - alpha;
          const double v_norm2 = v0 * v0 + tail_n2;
          if (v_norm2 > 0.0) {
            house_v[0] = v0;
            std::memcpy(house_v.data() + 1, ck + k + 1,
                        static_cast<std::size_t>(tail_len) * sizeof(double));
            beta_h = 2.0 / v_norm2;
            ck[k] = alpha;
            std::fill_n(ck + k + 1, tail_len, 0.0);
            reflect_ok = true;
          }
        } else {
          double max_tail = 0.0;
          for (int i = k + 1; i < n_top; ++i) {
            const double a = std::fabs(ck[i]);
            if (a > max_tail) {
              max_tail = a;
            }
          }
          if (max_tail > 0.0 && std::isfinite(max_tail) && std::isfinite(x0_raw)) {
            const double scale = std::max(std::fabs(x0_raw), max_tail);
            const double inv_scale = 1.0 / scale;
            double scaled_tail_n2 = 0.0;
            for (int i = 0; i < tail_len; ++i) {
              const double v = ck[k + 1 + i] * inv_scale;
              house_v[1 + i] = v;
              scaled_tail_n2 += v * v;
            }
            const double x0 = x0_raw * inv_scale;
            const double norm = std::sqrt(x0 * x0 + scaled_tail_n2);
            const double alpha = (x0 >= 0.0) ? -norm : norm;
            v0 = x0 - alpha;
            const double v_norm2 = v0 * v0 + scaled_tail_n2;
            if (v_norm2 > 0.0) {
              house_v[0] = v0;
              beta_h = 2.0 / v_norm2;
              ck[k] = alpha * scale;
              std::fill_n(ck + k + 1, tail_len, 0.0);
              reflect_ok = true;
            }
          }
        }
        if (reflect_ok) {
          const double* hv = house_v.data();
          for (int j = k + 1; j < p; ++j) {
            double* cj = col_ptr[static_cast<std::size_t>(j)] + k;
            const double dot = dot_block<W>(hv, cj, len);
            if (dot != 0.0) {
              axpy_row<W>(cj, hv, -beta_h * dot, len);
            }
          }
          const double dr = dot_block<W>(hv, rhs_col + k, len);
          if (dr != 0.0) {
            axpy_row<W>(rhs_col + k, hv, -beta_h * dr, len);
          }
        }
      }
    }

    // Positive diagonal convention for R (flipping row k including rhs).
    if (ck[k] < 0.0) {
      for (int j = k; j < p; ++j) {
        col_ptr[static_cast<std::size_t>(j)][k] = -col_ptr[static_cast<std::size_t>(j)][k];
      }
      rhs_col[k] = -rhs_col[k];
    }

    // LINPACK dqrdc2 O(1) norm downdating with exact recomputation on large drops.
    const int rem_rows = n_top - (k + 1);
    for (int j = k + 1; j < k_rem; ++j) {
      const double rn_j = rem_norm[static_cast<std::size_t>(j)];
      if (rn_j > 0.0) {
        const double t = std::fabs(col_ptr[static_cast<std::size_t>(j)][k]) / rn_j;
        const double tt = 1.0 - t * t;
        bool recompute = true;
        if (tt > 0.05) {
          const double rn_new = rn_j * std::sqrt(tt);
          if (rn_new >= 0.1 * saved_norm[static_cast<std::size_t>(j)] &&
              rn_new > 10.0 * qr_tol * orig_norm[static_cast<std::size_t>(j)]) {
            rem_norm[static_cast<std::size_t>(j)] = rn_new;
            recompute = false;
          }
        }
        if (recompute) {
          const double exact_rn =
              tsqr_vec_norm<W>(col_ptr[static_cast<std::size_t>(j)] + k + 1, rem_rows);
          rem_norm[static_cast<std::size_t>(j)] = exact_rn;
          saved_norm[static_cast<std::size_t>(j)] = exact_rn;
        }
      }
    }
    chol_out.rank = k + 1;
  }

  chol_out.min_eq_pivot = (chol_out.rank > 0) ? (min_ratio * min_ratio) : 0.0;

  const int r = chol_out.rank;
  for (int i = 0; i < r; ++i) {
    for (int j = i; j < p; ++j) {
      chol_out.r_mat[static_cast<std::size_t>(i) * static_cast<std::size_t>(p) + j] =
          col_ptr[static_cast<std::size_t>(j)][i];
    }
  }

  // Back-solve R[0..r-1, 0..r-1] * sol_piv = rhs[0..r-1].
  std::vector<double> sol_piv(static_cast<std::size_t>(std::max(1, r)), 0.0);
  for (int i = r - 1; i >= 0; --i) {
    double sum = rhs_col[i];
    for (int j = i + 1; j < r; ++j) {
      sum -= col_ptr[static_cast<std::size_t>(j)][i] * sol_piv[static_cast<std::size_t>(j)];
    }
    const double diag = col_ptr[static_cast<std::size_t>(i)][i];
    sol_piv[static_cast<std::size_t>(i)] = (diag != 0.0) ? (sum / diag) : 0.0;
  }
  for (int k = 0; k < r; ++k) {
    sol_out[chol_out.pivot[static_cast<std::size_t>(k)]] = sol_piv[static_cast<std::size_t>(k)];
  }
}

#if SM_HAVE_SIMD
SM_FLATTEN inline void pivoted_qr_solve_from_r_base(const std::vector<double>& r_aug, int n_top,
                                                    int p, double rank_tol,
                                                    const std::vector<int>* fixed_zero,
                                                    PivotedCholResult& chol_out, double* sol_out,
                                                    double* g_out, double* h_diag_out) {
  pivoted_qr_solve_from_r_impl<SM_NATIVE_WIDTH>(r_aug, n_top, p, rank_tol, fixed_zero, chol_out,
                                                sol_out, g_out, h_diag_out);
}
SM_FLATTEN inline int tsqr_merge_upper_base(double* buf, int n_top, int tt, int p, int stride,
                                            double* tmp) {
  return tsqr_reduce_upper_plus_upper<SM_NATIVE_WIDTH>(buf, n_top, tt, p, stride, tmp);
}
SM_FLATTEN inline int tsqr_merge_block_base(double* buf, int n_top, int m, int p, int stride,
                                            double* tmp) {
  return tsqr_reduce_upper_plus_block<SM_NATIVE_WIDTH>(buf, n_top, m, p, stride, tmp);
}
#if SM_X86_DISPATCH
__attribute__((target("avx2,fma"), flatten)) inline void pivoted_qr_solve_from_r_avx2(
    const std::vector<double>& r_aug, int n_top, int p, double rank_tol,
    const std::vector<int>* fixed_zero, PivotedCholResult& chol_out, double* sol_out, double* g_out,
    double* h_diag_out) {
  pivoted_qr_solve_from_r_impl<4>(r_aug, n_top, p, rank_tol, fixed_zero, chol_out, sol_out, g_out,
                                  h_diag_out);
}
__attribute__((target("avx2,fma"), flatten)) inline int tsqr_merge_upper_avx2(double* buf,
                                                                              int n_top, int tt,
                                                                              int p, int stride,
                                                                              double* tmp) {
  return tsqr_reduce_upper_plus_upper<4>(buf, n_top, tt, p, stride, tmp);
}
__attribute__((target("avx2,fma"), flatten)) inline int tsqr_merge_block_avx2(double* buf,
                                                                              int n_top, int m,
                                                                              int p, int stride,
                                                                              double* tmp) {
  return tsqr_reduce_upper_plus_block<4>(buf, n_top, m, p, stride, tmp);
}
#endif
#else
inline void pivoted_qr_solve_from_r_base(const std::vector<double>& r_aug, int n_top, int p,
                                         double rank_tol, const std::vector<int>* fixed_zero,
                                         PivotedCholResult& chol_out, double* sol_out,
                                         double* g_out, double* h_diag_out) {
  pivoted_qr_solve_from_r_impl<1>(r_aug, n_top, p, rank_tol, fixed_zero, chol_out, sol_out, g_out,
                                  h_diag_out);
}
inline int tsqr_merge_upper_base(double* buf, int n_top, int tt, int p, int stride, double* tmp) {
  return tsqr_reduce_upper_plus_upper<1>(buf, n_top, tt, p, stride, tmp);
}
inline int tsqr_merge_block_base(double* buf, int n_top, int m, int p, int stride, double* tmp) {
  return tsqr_reduce_upper_plus_block<1>(buf, n_top, m, p, stride, tmp);
}
#endif

inline void pivoted_qr_solve_from_r(std::vector<double>& r_aug, int n_top, int p, double rank_tol,
                                    const std::vector<int>* fixed_zero, PivotedCholResult& chol_out,
                                    double* sol_out, double* g_out, double* h_diag_out) {
#if SM_HAVE_SIMD && SM_X86_DISPATCH
  if (use_avx2_dispatch()) {
    pivoted_qr_solve_from_r_avx2(r_aug, n_top, p, rank_tol, fixed_zero, chol_out, sol_out, g_out,
                                 h_diag_out);
    return;
  }
#endif
  pivoted_qr_solve_from_r_base(r_aug, n_top, p, rank_tol, fixed_zero, chol_out, sol_out, g_out,
                               h_diag_out);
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
#if SM_HAVE_SIMD && SM_X86_DISPATCH
    if (avx2) {
      g_top = tsqr_merge_upper_avx2(merge_buf.data(), g_top, tt, p, stride, tmp.data());
      continue;
    }
#endif
    g_top = tsqr_merge_upper_base(merge_buf.data(), g_top, tt, p, stride, tmp.data());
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
#if SM_HAVE_SIMD && SM_X86_DISPATCH
      if (avx2) {
        g_top = tsqr_merge_block_avx2(merge_buf.data(), g_top, n_aug, p, stride, tmp.data());
      } else {
        g_top = tsqr_merge_block_base(merge_buf.data(), g_top, n_aug, p, stride, tmp.data());
      }
#else
      g_top = tsqr_merge_block_base(merge_buf.data(), g_top, n_aug, p, stride, tmp.data());
#endif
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

#endif  // SMKOV_GLM_IRLS_SWEEP_H
