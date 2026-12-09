// Exact algebraic contrast bridge X = X_onehot * T for non-1-hot GLM factors.
//
// When a GLM design contains non-1-hot categorical blocks (e.g. contr.sum,
// contr.helmert, contr.poly), expanding them into dense columns forces O(N*p^2)
// dense SYRK sweeps. Instead, we map each eligible non-1-hot block to a full
// 1-hot indicator block (ref_level = 0), run the existing L1-table O(N) sweep
// on X_onehot with beta_oh = T * beta, and transform back in O(p^2):
//   g = T^T * g_oh,   H = T^T * H_oh * T.

#ifndef SMKOV_GLM_DETAIL_GLM_CONTRAST_BRIDGE_H
#define SMKOV_GLM_DETAIL_GLM_CONTRAST_BRIDGE_H

#include <cstddef>
#include <vector>

#include <smkov/glm/design.h>
#include <smkov/glm/factor_gram.h>

namespace smkov {
namespace glm {
namespace detail {

struct ContrastBridgeBlock {
  int orig_off = 0;
  int orig_cols = 0;
  int oh_off = 0;
  int oh_cols = 0;
  const double* C = nullptr;  // row-major [n_levels * cat_ncols], nullptr => identity
  int n_levels = 0;
  int cat_ncols = 0;
  int n_num = 1;  // > 1 for kCatNum
  bool cat_fastest = true;
};

struct ContrastOneHotBridge {
  bool active = false;
  int p_orig = 0;
  int p_oh = 0;
  DesignMatrix dm_oh;
  std::vector<ContrastBridgeBlock> map;

  static ContrastOneHotBridge build(const DesignMatrix& dm) {
    ContrastOneHotBridge br;
    if (dm.n_rows < 2048 || dm.n_cols <= 0)
      return br;
    bool any_contrast = false;
    int p_oh = 0;
    for (const auto& blk : dm.blocks) {
      if (blk.kind == BlockKind::kCategorical && !blk.is_fast_onehot() && blk.n_levels >= 2 &&
          blk.n_levels <= kMaxTableLevels && blk.cat_ncols > 0) {
        any_contrast = true;
        p_oh += blk.n_levels;
      } else if (blk.kind == BlockKind::kCatNum && !blk.is_fast_onehot() && blk.n_levels >= 2 &&
                 blk.n_levels <= kMaxTableLevels && blk.cat_ncols > 0 && !blk.num_cols.empty()) {
        any_contrast = true;
        p_oh += blk.n_levels * static_cast<int>(blk.num_cols.size());
      } else {
        p_oh += blk.n_cols;
      }
    }
    // Keep O(p_oh^2) post-transform negligible compared to O(N) sweep.
    if (!any_contrast || p_oh > 512)
      return br;

    br.active = true;
    br.p_orig = dm.n_cols;
    br.p_oh = p_oh;
    br.dm_oh.n_rows = dm.n_rows;
    br.dm_oh.n_cols = p_oh;
    br.dm_oh.n_terms = dm.n_terms;
    br.dm_oh.has_intercept = dm.has_intercept;
    br.dm_oh.intercept_col = -1;
    br.dm_oh.blocks.reserve(dm.blocks.size());
    br.map.reserve(dm.blocks.size());

    int cur_oh = 0;
    for (const auto& blk : dm.blocks) {
      DesignBlock nb = blk;
      nb.col_offset = cur_oh;
      ContrastBridgeBlock bm;
      bm.orig_off = blk.col_offset;
      bm.orig_cols = blk.n_cols;
      bm.oh_off = cur_oh;

      if (blk.kind == BlockKind::kCategorical && !blk.is_fast_onehot() && blk.n_levels >= 2 &&
          blk.n_levels <= kMaxTableLevels && blk.cat_ncols > 0) {
        nb.ref_level = 0;
        nb.contrasts.clear();
        nb.cat_ncols = 0;
        nb.n_cols = blk.n_levels;
        bm.oh_cols = blk.n_levels;
        bm.C = blk.contrasts.data();
        bm.n_levels = blk.n_levels;
        bm.cat_ncols = blk.cat_ncols;
        bm.n_num = 1;
        bm.cat_fastest = true;
      } else if (blk.kind == BlockKind::kCatNum && !blk.is_fast_onehot() && blk.n_levels >= 2 &&
                 blk.n_levels <= kMaxTableLevels && blk.cat_ncols > 0 && !blk.num_cols.empty()) {
        const int n_num = static_cast<int>(blk.num_cols.size());
        nb.ref_level = 0;
        nb.contrasts.clear();
        nb.cat_ncols = 0;
        nb.n_cols = blk.n_levels * n_num;
        bm.oh_cols = nb.n_cols;
        bm.C = blk.contrasts.data();
        bm.n_levels = blk.n_levels;
        bm.cat_ncols = blk.cat_ncols;
        bm.n_num = n_num;
        bm.cat_fastest = blk.cat_fastest;
      } else {
        bm.oh_cols = blk.n_cols;
        if (blk.kind == BlockKind::kIntercept)
          br.dm_oh.intercept_col = cur_oh;
      }
      cur_oh += nb.n_cols;
      br.dm_oh.blocks.push_back(std::move(nb));
      br.map.push_back(bm);
    }
    return br;
  }

  // beta_oh = T * beta_orig
  void forward_vec(const double* beta_orig, double* beta_oh) const {
    for (const auto& m : map) {
      if (m.C == nullptr) {
        for (int j = 0; j < m.orig_cols; ++j)
          beta_oh[m.oh_off + j] = beta_orig[m.orig_off + j];
      } else {
        for (int nj = 0; nj < m.n_num; ++nj) {
          for (int lv = 0; lv < m.n_levels; ++lv) {
            const double* crow = m.C + static_cast<std::size_t>(lv) * m.cat_ncols;
            double acc = 0.0;
            for (int c = 0; c < m.cat_ncols; ++c) {
              const int orig_local = m.cat_fastest ? (nj * m.cat_ncols + c) : (c * m.n_num + nj);
              acc += crow[c] * beta_orig[m.orig_off + orig_local];
            }
            const int oh_local = m.cat_fastest ? (nj * m.n_levels + lv) : (lv * m.n_num + nj);
            beta_oh[m.oh_off + oh_local] = acc;
          }
        }
      }
    }
  }

  // g_orig = T^T * g_oh
  void adjoint_vec(const double* g_oh, double* g_orig) const {
    for (const auto& m : map) {
      if (m.C == nullptr) {
        for (int j = 0; j < m.orig_cols; ++j)
          g_orig[m.orig_off + j] = g_oh[m.oh_off + j];
      } else {
        for (int j = 0; j < m.orig_cols; ++j)
          g_orig[m.orig_off + j] = 0.0;
        for (int nj = 0; nj < m.n_num; ++nj) {
          for (int lv = 0; lv < m.n_levels; ++lv) {
            const int oh_local = m.cat_fastest ? (nj * m.n_levels + lv) : (lv * m.n_num + nj);
            const double val = g_oh[m.oh_off + oh_local];
            const double* crow = m.C + static_cast<std::size_t>(lv) * m.cat_ncols;
            for (int c = 0; c < m.cat_ncols; ++c) {
              const int orig_local = m.cat_fastest ? (nj * m.cat_ncols + c) : (c * m.n_num + nj);
              g_orig[m.orig_off + orig_local] += crow[c] * val;
            }
          }
        }
      }
    }
  }

  // H_orig = T^T * H_oh * T (H_oh upper-triangular input -> H_orig upper-triangular output)
  void transform_gram(double* h_oh, double* h_orig, std::vector<double>& tmp) const {
    // Mirror upper triangle of h_oh into lower triangle for contiguous row reads.
    for (int r = 0; r < p_oh; ++r) {
      for (int c = r + 1; c < p_oh; ++c) {
        h_oh[static_cast<std::size_t>(c) * p_oh + r] = h_oh[static_cast<std::size_t>(r) * p_oh + c];
      }
    }
    // Step 1: tmp[p_oh x p_orig] = H_oh * T
    tmp.assign(static_cast<std::size_t>(p_oh) * static_cast<std::size_t>(p_orig), 0.0);
    for (int r = 0; r < p_oh; ++r) {
      const double* hrow = h_oh + static_cast<std::size_t>(r) * p_oh;
      double* trow = tmp.data() + static_cast<std::size_t>(r) * p_orig;
      adjoint_vec(hrow, trow);
    }
    // Step 2: H_orig[r_o, c_o] = (T^T * tmp)[r_o, c_o] for r_o <= c_o
    std::fill_n(h_orig, static_cast<std::size_t>(p_orig) * static_cast<std::size_t>(p_orig), 0.0);
    for (const auto& m : map) {
      if (m.C == nullptr) {
        for (int j = 0; j < m.orig_cols; ++j) {
          const int ro = m.orig_off + j;
          const double* trow = tmp.data() + static_cast<std::size_t>(m.oh_off + j) * p_orig;
          double* out_row = h_orig + static_cast<std::size_t>(ro) * p_orig;
          for (int co = ro; co < p_orig; ++co)
            out_row[co] = trow[co];
        }
      } else {
        for (int nj = 0; nj < m.n_num; ++nj) {
          for (int lv = 0; lv < m.n_levels; ++lv) {
            const int oh_local = m.cat_fastest ? (nj * m.n_levels + lv) : (lv * m.n_num + nj);
            const double* trow =
                tmp.data() + static_cast<std::size_t>(m.oh_off + oh_local) * p_orig;
            const double* crow = m.C + static_cast<std::size_t>(lv) * m.cat_ncols;
            for (int c = 0; c < m.cat_ncols; ++c) {
              const double w = crow[c];
              if (w == 0.0)
                continue;
              const int orig_local = m.cat_fastest ? (nj * m.cat_ncols + c) : (c * m.n_num + nj);
              const int ro = m.orig_off + orig_local;
              double* out_row = h_orig + static_cast<std::size_t>(ro) * p_orig;
              for (int co = ro; co < p_orig; ++co)
                out_row[co] += w * trow[co];
            }
          }
        }
      }
    }
  }
};

}  // namespace detail
}  // namespace glm
}  // namespace smkov

#endif  // SMKOV_GLM_DETAIL_GLM_CONTRAST_BRIDGE_H
