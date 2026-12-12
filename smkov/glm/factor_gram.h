// Exact factor-grouped and algebraic L1-table Gram accumulation for smkov::glm.
//
// Exploits exact mathematical identities among 1-hot categorical factors,
// CatNum interactions, and CatCat interactions without any approximation:
//   - Deduplicates shared factor code vectors into FactorGroups.
//   - Accumulates branch-free per-level / per-cell sufficient statistics
//     (sum w, sum g, sum w*X_dense) in L1/L2-resident tables using SIMD AXPY
//     over a row-major dense tile X_row.
//   - Flushes marginal sums once per thread after all row tiles, computing
//     main effects, factor-dense crosses, CatCat crosses, and shared-scale
//     CatNum crosses in a single pass per table while preserving exact IEEE-754
//     FP64 values.
//   - Falls back cleanly to direct H accumulation for high-cardinality blocks
//     or wide dense designs that exceed L1/L2 table budgets.

#ifndef SMKOV_GLM_FACTOR_GRAM_H
#define SMKOV_GLM_FACTOR_GRAM_H

#include <smkov/base/simd.h>
#include <smkov/cpu/plugin.h>
#include <smkov/glm/design.h>
#include <smkov/glm/linalg.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace smkov {
namespace glm {
namespace detail {

constexpr int kGramTileRows = 256;
constexpr int kMaxTableLevels = 256;
constexpr int kMaxTableDense = 64;
constexpr int kMaxScaleDenseDoubles = 8192;
constexpr int kMaxCrossCells = 4096;

struct DenseColRef {
  int col_idx = 0;
  int kind = 0;  // 0 = intercept (const 1), 1 = direct ptr, 2 = num*num product, 3 = scratch slot
  const double* ptr_a = nullptr;
  const double* ptr_b = nullptr;
  int scratch_idx = -1;
};

struct FastCatCatRef {
  int col_offset = 0;
  int n_levels_a = 0;
  int n_levels_b = 0;
  int wa = 0;
  int wb = 0;
  int ref_a = 1;
  int ref_b = 1;
  const std::int32_t* codes_a = nullptr;
  const std::int32_t* codes_b = nullptr;
};

SM_INLINE void add_upper(double* h_mat, int p, int r, int c, double val) {
  if (r <= c) {
    h_mat[static_cast<std::size_t>(r) * p + c] += val;
  } else {
    h_mat[static_cast<std::size_t>(c) * p + r] += val;
  }
}

struct ScaleEntry {
  int col_offset = 0;
  int col_stride = 1;
  const double* scale_col = nullptr;
  int dense_idx = -1;  // Index in num_dense_idx (0..n_num_dense-1), or -1

  SM_INLINE int col_of(int c) const {
    return col_offset + c * col_stride;
  }
};

struct FactorGroup {
  const std::int32_t* codes = nullptr;
  int n_levels = 0;
  int ref_level = 1;
  int n_cols = 0;
  std::vector<int> main_offsets;
  std::vector<ScaleEntry> scales;
  int covering_cc = -1;  // Index into cc_tables if main/dense covered by a CatCatTable
  bool covering_is_a = false;
  int cat_table_idx = -1;    // Index into cat_tables if not covered by a CatCatTable
  int scale_dense_idx = -1;  // Index into scale_dense_tables if scales use X_row table
};

struct CatCatTablePlan {
  int ga = 0;
  int gb = 0;
  int n_levels_a = 0;
  int n_levels_b = 0;
  int wa = 0;
  int wb = 0;
  std::vector<int> cc_offsets;
  // Uncovered scale pairs (s_a, s_b) not matching any kNumNum column in num_dense.
  struct UncovScalePair {
    int sa = 0;
    int sb = 0;
  };
  struct CoveredScalePair {
    int sa = 0;
    int sb = 0;
    int dense_idx = 0;
  };
  std::vector<CoveredScalePair> covered_scale_pairs;
  std::vector<UncovScalePair> uncov_scale_pairs;
  bool use_uncov_pair_table = false;
  std::size_t uncov_pair_offset = 0;
  // Offsets into ThreadWorkspace flat table storage.
  std::size_t w_offset = 0;
  std::size_t g_offset = 0;
  std::size_t wx_offset = 0;
};

struct CatTablePlan {
  int g = 0;
  int n_levels = 0;
  std::size_t w_offset = 0;
  std::size_t g_offset = 0;
  std::size_t wx_offset = 0;
};

struct ScaleDenseTablePlan {
  int g = 0;
  int n_levels = 0;
  int n_scales = 0;
  std::size_t gs_offset = 0;   // n_levels * n_scales
  std::size_t ws_offset = 0;   // n_levels * n_scales (for scales with dense_idx < 0)
  std::size_t wxs_offset = 0;  // n_levels * n_scales * d_pad
  // Extra diagonal scale x scale pairs where neither scale is in num_dense.
  struct ExtraPair {
    int s1 = 0;
    int s2 = 0;
    std::size_t offset = 0;  // n_levels
  };
  std::vector<ExtraPair> extra_ss_pairs;
};

// Cross between an outside FactorGroup g and a CatCatTable cid (g != ga && g != gb).
// Produces g_main x cc, g_main x ga_main, and g_main x gb_main in one L1 pass.
struct CatCrossCatCatPlan {
  int g = 0;
  int cc_idx = 0;
  int n_levels_g = 0;
  int n_cells_cc = 0;
  std::size_t w_offset = 0;
  bool covers_g_ga = false;
  bool covers_g_gb = false;
};

// Cross between g1_main and g2_main (not covered by CatCatTable or CatCrossCatCat).
struct MainCrossPlan {
  int g1 = 0;
  int g2 = 0;
  bool use_table = false;
  std::size_t w_offset = 0;
};

// Cross between g_main and g_other.scales (not covered by CatCatTable).
struct MainCrossScalesPlan {
  int g_main = 0;
  int g_sc = 0;
  std::vector<int> scale_indices;
  bool use_table = false;
  std::size_t w_offset = 0;
};

// Cross between g1.scales and g2.scales for g1 < g2 (not covered by CatCatTable).
struct ScalesCrossScalesPlan {
  int g1 = 0;
  int g2 = 0;
  std::vector<std::pair<int, int>> pairs;
  bool use_table = false;
  std::size_t w_offset = 0;
};

// Cross between cc_tables[cid] and an uncovered scale of ga or gb (dense_idx < 0),
// or a third group's scales.
struct CatCatCrossScalePlan {
  int cc_idx = 0;
  int g_sc = 0;
  int scale_idx = 0;
  bool is_same_a = false;
  bool is_same_b = false;
};

struct BlockPlan {
  std::vector<DenseColRef> dense_cols;
  std::vector<int> num_dense_pos;   // Indices into dense_cols where kind != 0
  std::vector<int> num_dense_cidx;  // Global col_idx for each num_dense slot
  int n_num_dense = 0;
  int d_pad = 0;
  int intercept_dense_pos = -1;
  int intercept_col = -1;

  int n_scratch_cols = 0;
  struct ContrastExpand {
    int block_idx = 0;
    int first_scratch = 0;
  };
  std::vector<ContrastExpand> contrast_expands;

  // Factor-grouped exact algebraic tables.
  std::vector<FactorGroup> groups;
  std::vector<CatCatTablePlan> cc_tables;
  std::vector<CatTablePlan> cat_tables;
  std::vector<ScaleDenseTablePlan> scale_dense_tables;
  std::vector<CatCrossCatCatPlan> cat_cross_cc;
  std::vector<MainCrossPlan> main_crosses;
  std::vector<MainCrossScalesPlan> main_cross_scales;
  std::vector<ScalesCrossScalesPlan> scales_cross_scales;
  std::vector<CatCatCrossScalePlan> cc_cross_scales;

  // General fallbacks for oversized high-cardinality blocks or extra CatCat crosses.
  std::vector<int> fallback_main_groups;
  std::vector<int> fallback_scale_groups;
  std::vector<FastCatCatRef> fallback_catcats;
  // Pairs (g, cc_idx) where g_main x cc was too large for CatCrossCatCatPlan.
  std::vector<std::pair<int, int>> fallback_g_cross_cc;
  // Pairs (cc_idx1, cc_idx2) for two CatCatTables.
  std::vector<std::pair<int, int>> cc_table_cross_cc_table;

  // Flat workspace sizes (in doubles) for per-thread L1/L2 accumulator buffers.
  std::size_t total_table_doubles = 0;
  bool need_x_row = false;
  bool has_fast_tables = false;
};

inline int find_or_add_group(std::vector<FactorGroup>& groups, const std::int32_t* codes,
                             int n_levels, int ref_level) {
  for (std::size_t i = 0; i < groups.size(); ++i) {
    if (groups[i].codes == codes && groups[i].n_levels == n_levels &&
        groups[i].ref_level == ref_level) {
      return static_cast<int>(i);
    }
  }
  FactorGroup g;
  g.codes = codes;
  g.n_levels = n_levels;
  g.ref_level = ref_level;
  g.n_cols = (ref_level == 0) ? n_levels : (n_levels - 1);
  groups.push_back(std::move(g));
  return static_cast<int>(groups.size() - 1);
}

inline BlockPlan build_block_plan(const DesignMatrix& dm) {
  BlockPlan plan;
  plan.intercept_col = dm.has_intercept ? dm.intercept_col : -1;

  std::vector<FastCatCatRef> raw_catcats;

  for (std::size_t bi = 0; bi < dm.blocks.size(); ++bi) {
    const DesignBlock& blk = dm.blocks[bi];
    switch (blk.kind) {
      case BlockKind::kIntercept: {
        DenseColRef r;
        r.col_idx = blk.col_offset;
        r.kind = 0;
        plan.intercept_dense_pos = static_cast<int>(plan.dense_cols.size());
        plan.dense_cols.push_back(r);
        break;
      }
      case BlockKind::kDense:
        for (int j = 0; j < blk.n_cols; ++j) {
          DenseColRef r;
          r.col_idx = blk.col_offset + j;
          r.kind = 1;
          r.ptr_a = blk.num_cols[static_cast<std::size_t>(j)];
          plan.dense_cols.push_back(r);
        }
        break;
      case BlockKind::kNumNum:
        for (int j = 0; j < blk.n_cols; ++j) {
          DenseColRef r;
          r.col_idx = blk.col_offset + j;
          r.kind = 2;
          r.ptr_a = blk.num_cols[static_cast<std::size_t>(j)];
          r.ptr_b = blk.num_cols_b[static_cast<std::size_t>(j)];
          r.scratch_idx = plan.n_scratch_cols++;
          plan.dense_cols.push_back(r);
        }
        break;
      case BlockKind::kCategorical:
        if (blk.is_fast_onehot()) {
          const int g = find_or_add_group(plan.groups, blk.cat_codes, blk.n_levels, blk.ref_level);
          plan.groups[static_cast<std::size_t>(g)].main_offsets.push_back(blk.col_offset);
        } else {
          BlockPlan::ContrastExpand ce;
          ce.block_idx = static_cast<int>(bi);
          ce.first_scratch = plan.n_scratch_cols;
          plan.contrast_expands.push_back(ce);
          for (int j = 0; j < blk.n_cols; ++j) {
            DenseColRef r;
            r.col_idx = blk.col_offset + j;
            r.kind = 3;
            r.scratch_idx = plan.n_scratch_cols++;
            plan.dense_cols.push_back(r);
          }
        }
        break;
      case BlockKind::kCatNum:
        if (blk.is_fast_onehot()) {
          const int g = find_or_add_group(plan.groups, blk.cat_codes, blk.n_levels, blk.ref_level);
          const int c_width = blk.ref_level == 0 ? blk.n_levels : (blk.n_levels - 1);
          const int n_num = static_cast<int>(blk.num_cols.size());
          for (int nj = 0; nj < n_num; ++nj) {
            ScaleEntry se;
            se.col_offset =
                blk.cat_fastest ? (blk.col_offset + nj * c_width) : (blk.col_offset + nj);
            se.col_stride = blk.cat_fastest ? 1 : n_num;
            se.scale_col = blk.num_cols[static_cast<std::size_t>(nj)];
            plan.groups[static_cast<std::size_t>(g)].scales.push_back(se);
          }
        } else {
          BlockPlan::ContrastExpand ce;
          ce.block_idx = static_cast<int>(bi);
          ce.first_scratch = plan.n_scratch_cols;
          plan.contrast_expands.push_back(ce);
          for (int j = 0; j < blk.n_cols; ++j) {
            DenseColRef r;
            r.col_idx = blk.col_offset + j;
            r.kind = 3;
            r.scratch_idx = plan.n_scratch_cols++;
            plan.dense_cols.push_back(r);
          }
        }
        break;
      case BlockKind::kCatCat:
        if (blk.is_fast_onehot() && blk.is_fast_onehot_b()) {
          FastCatCatRef fc;
          fc.col_offset = blk.col_offset;
          fc.n_levels_a = blk.n_levels;
          fc.n_levels_b = blk.n_levels_b;
          fc.wa = blk.ref_level == 0 ? blk.n_levels : (blk.n_levels - 1);
          fc.wb = blk.ref_level_b == 0 ? blk.n_levels_b : (blk.n_levels_b - 1);
          fc.ref_a = blk.ref_level;
          fc.ref_b = blk.ref_level_b;
          fc.codes_a = blk.cat_codes;
          fc.codes_b = blk.cat_codes_b;
          raw_catcats.push_back(fc);
        } else {
          BlockPlan::ContrastExpand ce;
          ce.block_idx = static_cast<int>(bi);
          ce.first_scratch = plan.n_scratch_cols;
          plan.contrast_expands.push_back(ce);
          for (int j = 0; j < blk.n_cols; ++j) {
            DenseColRef r;
            r.col_idx = blk.col_offset + j;
            r.kind = 3;
            r.scratch_idx = plan.n_scratch_cols++;
            plan.dense_cols.push_back(r);
          }
        }
        break;
      case BlockKind::kInteraction:
        fail("internal: interaction blocks must be expanded before fitting.");
    }
  }

  // Index non-intercept dense columns for exact pointer matching and SIMD X_row padding.
  for (std::size_t d = 0; d < plan.dense_cols.size(); ++d) {
    if (plan.dense_cols[d].kind != 0) {
      plan.num_dense_pos.push_back(static_cast<int>(d));
      plan.num_dense_cidx.push_back(plan.dense_cols[d].col_idx);
    }
  }
  plan.n_num_dense = static_cast<int>(plan.num_dense_pos.size());
  plan.d_pad = (plan.n_num_dense + 3) & ~3;

  auto find_dense_ptr = [&](const double* ptr) -> int {
    for (int k = 0; k < plan.n_num_dense; ++k) {
      const DenseColRef& r = plan.dense_cols[static_cast<std::size_t>(plan.num_dense_pos[k])];
      if (r.kind == 1 && r.ptr_a == ptr) {
        return k;
      }
    }
    return -1;
  };
  auto find_dense_prod = [&](const double* pa, const double* pb) -> int {
    for (int k = 0; k < plan.n_num_dense; ++k) {
      const DenseColRef& r = plan.dense_cols[static_cast<std::size_t>(plan.num_dense_pos[k])];
      if (r.kind == 2 && ((r.ptr_a == pa && r.ptr_b == pb) || (r.ptr_a == pb && r.ptr_b == pa))) {
        return k;
      }
    }
    return -1;
  };

  for (auto& grp : plan.groups) {
    for (auto& se : grp.scales) {
      se.dense_idx = find_dense_ptr(se.scale_col);
    }
  }

  auto alloc_doubles = [&](std::size_t count) -> std::size_t {
    // Keep 4-double (32-byte) alignment for AVX2 table updates.
    const std::size_t aligned = (plan.total_table_doubles + 3) & ~static_cast<std::size_t>(3);
    plan.total_table_doubles = aligned + count;
    return aligned;
  };

  // 1. Register small CatCat blocks as L1/L2 CatCatTables.
  for (const auto& fc : raw_catcats) {
    const std::int64_t n_cells = static_cast<std::int64_t>(fc.n_levels_a) * fc.n_levels_b;
    if (fc.codes_a != fc.codes_b && n_cells <= kMaxTableLevels &&
        plan.n_num_dense <= kMaxTableDense) {
      const int ga = find_or_add_group(plan.groups, fc.codes_a, fc.n_levels_a, fc.ref_a);
      const int gb = find_or_add_group(plan.groups, fc.codes_b, fc.n_levels_b, fc.ref_b);
      int cid = -1;
      for (std::size_t i = 0; i < plan.cc_tables.size(); ++i) {
        if (plan.cc_tables[i].ga == ga && plan.cc_tables[i].gb == gb) {
          cid = static_cast<int>(i);
          break;
        }
      }
      if (cid < 0) {
        CatCatTablePlan tp;
        tp.ga = ga;
        tp.gb = gb;
        tp.n_levels_a = fc.n_levels_a;
        tp.n_levels_b = fc.n_levels_b;
        tp.wa = fc.wa;
        tp.wb = fc.wb;
        tp.w_offset = alloc_doubles(static_cast<std::size_t>(n_cells));
        tp.g_offset = alloc_doubles(static_cast<std::size_t>(n_cells));
        if (plan.d_pad > 0) {
          tp.wx_offset = alloc_doubles(static_cast<std::size_t>(n_cells) * plan.d_pad);
          plan.need_x_row = true;
        }
        cid = static_cast<int>(plan.cc_tables.size());
        plan.cc_tables.push_back(std::move(tp));
        if (plan.groups[static_cast<std::size_t>(ga)].covering_cc < 0) {
          plan.groups[static_cast<std::size_t>(ga)].covering_cc = cid;
          plan.groups[static_cast<std::size_t>(ga)].covering_is_a = true;
        }
        if (plan.groups[static_cast<std::size_t>(gb)].covering_cc < 0) {
          plan.groups[static_cast<std::size_t>(gb)].covering_cc = cid;
          plan.groups[static_cast<std::size_t>(gb)].covering_is_a = false;
        }
      }
      plan.cc_tables[static_cast<std::size_t>(cid)].cc_offsets.push_back(fc.col_offset);
    } else {
      plan.fallback_catcats.push_back(fc);
    }
  }

  // Populate scale-pair classification for each CatCatTable (ga.scales x gb.scales).
  for (auto& tp : plan.cc_tables) {
    const FactorGroup& ga = plan.groups[static_cast<std::size_t>(tp.ga)];
    const FactorGroup& gb = plan.groups[static_cast<std::size_t>(tp.gb)];
    for (int sa = 0; sa < static_cast<int>(ga.scales.size()); ++sa) {
      for (int sb = 0; sb < static_cast<int>(gb.scales.size()); ++sb) {
        const int dp = find_dense_prod(ga.scales[static_cast<std::size_t>(sa)].scale_col,
                                       gb.scales[static_cast<std::size_t>(sb)].scale_col);
        if (dp >= 0) {
          tp.covered_scale_pairs.push_back(CatCatTablePlan::CoveredScalePair{sa, sb, dp});
        } else {
          tp.uncov_scale_pairs.push_back(CatCatTablePlan::UncovScalePair{sa, sb});
        }
      }
    }
    const std::size_t n_uncov = tp.uncov_scale_pairs.size();
    const std::size_t n_cells = static_cast<std::size_t>(tp.n_levels_a) * tp.n_levels_b;
    if (n_uncov > 0 && n_cells * n_uncov <= static_cast<std::size_t>(kMaxCrossCells)) {
      tp.use_uncov_pair_table = true;
      tp.uncov_pair_offset = alloc_doubles(n_cells * n_uncov);
    }
  }

  // 2. Register uncovered FactorGroups as L1 CatTables or fallbacks.
  const int n_groups = static_cast<int>(plan.groups.size());
  for (int g = 0; g < n_groups; ++g) {
    FactorGroup& grp = plan.groups[static_cast<std::size_t>(g)];
    if (grp.covering_cc < 0 && !grp.main_offsets.empty()) {
      if (grp.n_levels <= kMaxTableLevels && plan.n_num_dense <= kMaxTableDense) {
        CatTablePlan ct;
        ct.g = g;
        ct.n_levels = grp.n_levels;
        ct.w_offset = alloc_doubles(static_cast<std::size_t>(grp.n_levels));
        ct.g_offset = alloc_doubles(static_cast<std::size_t>(grp.n_levels));
        if (plan.d_pad > 0) {
          ct.wx_offset = alloc_doubles(static_cast<std::size_t>(grp.n_levels) * plan.d_pad);
          plan.need_x_row = true;
        }
        grp.cat_table_idx = static_cast<int>(plan.cat_tables.size());
        plan.cat_tables.push_back(ct);
      } else {
        plan.fallback_main_groups.push_back(g);
      }
    }
  }

  // 3. Register FactorGroup scales (CatNum) for X_row AVX2 tables or fallback.
  for (int g = 0; g < n_groups; ++g) {
    FactorGroup& grp = plan.groups[static_cast<std::size_t>(g)];
    if (grp.scales.empty()) {
      continue;
    }
    const int ns = static_cast<int>(grp.scales.size());
    const std::size_t wxs_sz =
        static_cast<std::size_t>(grp.n_levels) * static_cast<std::size_t>(ns) * plan.d_pad;
    if (plan.n_num_dense <= kMaxTableDense &&
        wxs_sz <= static_cast<std::size_t>(kMaxScaleDenseDoubles) &&
        grp.n_levels <= kMaxTableLevels) {
      ScaleDenseTablePlan st;
      st.g = g;
      st.n_levels = grp.n_levels;
      st.n_scales = ns;
      st.gs_offset = alloc_doubles(static_cast<std::size_t>(grp.n_levels) * ns);
      st.ws_offset = alloc_doubles(static_cast<std::size_t>(grp.n_levels) * ns);
      if (plan.d_pad > 0) {
        st.wxs_offset = alloc_doubles(wxs_sz);
        plan.need_x_row = true;
      }
      for (int s1 = 0; s1 < ns; ++s1) {
        for (int s2 = s1; s2 < ns; ++s2) {
          if (grp.scales[static_cast<std::size_t>(s1)].dense_idx < 0 &&
              grp.scales[static_cast<std::size_t>(s2)].dense_idx < 0) {
            ScaleDenseTablePlan::ExtraPair ep;
            ep.s1 = s1;
            ep.s2 = s2;
            ep.offset = alloc_doubles(static_cast<std::size_t>(grp.n_levels));
            st.extra_ss_pairs.push_back(ep);
          }
        }
      }
      grp.scale_dense_idx = static_cast<int>(plan.scale_dense_tables.size());
      plan.scale_dense_tables.push_back(std::move(st));
    } else {
      plan.fallback_scale_groups.push_back(g);
    }
  }

  // Helper to check if (g1, g2) share a CatCatTable.
  auto find_cc_for_pair = [&](int g1, int g2) -> int {
    for (std::size_t cid = 0; cid < plan.cc_tables.size(); ++cid) {
      const auto& tp = plan.cc_tables[cid];
      if ((tp.ga == g1 && tp.gb == g2) || (tp.ga == g2 && tp.gb == g1)) {
        return static_cast<int>(cid);
      }
    }
    return -1;
  };

  // Track which (g1, g2) main x main pairs are already covered by a CatCatTable or CatCrossCatCat.
  std::vector<char> main_pair_covered(static_cast<std::size_t>(n_groups) * n_groups, 0);
  auto mark_main_pair = [&](int a, int b) {
    main_pair_covered[static_cast<std::size_t>(a) * n_groups + b] = 1;
    main_pair_covered[static_cast<std::size_t>(b) * n_groups + a] = 1;
  };
  auto is_main_pair_covered = [&](int a, int b) -> bool {
    return main_pair_covered[static_cast<std::size_t>(a) * n_groups + b] != 0;
  };
  for (const auto& tp : plan.cc_tables) {
    mark_main_pair(tp.ga, tp.gb);
  }

  // 4. Register outside FactorGroup g_main x CatCatTable cid (gives g x cc, g x ga, g x gb!).
  for (std::size_t cid = 0; cid < plan.cc_tables.size(); ++cid) {
    const auto& tp = plan.cc_tables[cid];
    const int n_cells = tp.n_levels_a * tp.n_levels_b;
    for (int g = 0; g < n_groups; ++g) {
      if (g == tp.ga || g == tp.gb) {
        continue;
      }
      const FactorGroup& grp = plan.groups[static_cast<std::size_t>(g)];
      if (!grp.main_offsets.empty()) {
        if (static_cast<std::size_t>(grp.n_levels) * n_cells <=
            static_cast<std::size_t>(kMaxCrossCells)) {
          CatCrossCatCatPlan xp;
          xp.g = g;
          xp.cc_idx = static_cast<int>(cid);
          xp.n_levels_g = grp.n_levels;
          xp.n_cells_cc = n_cells;
          xp.w_offset = alloc_doubles(static_cast<std::size_t>(grp.n_levels) * n_cells);
          if (!is_main_pair_covered(g, tp.ga) &&
              !plan.groups[static_cast<std::size_t>(tp.ga)].main_offsets.empty()) {
            xp.covers_g_ga = true;
            mark_main_pair(g, tp.ga);
          }
          if (!is_main_pair_covered(g, tp.gb) &&
              !plan.groups[static_cast<std::size_t>(tp.gb)].main_offsets.empty()) {
            xp.covers_g_gb = true;
            mark_main_pair(g, tp.gb);
          }
          plan.cat_cross_cc.push_back(xp);
        } else {
          plan.fallback_g_cross_cc.push_back({g, static_cast<int>(cid)});
        }
      }
      for (int s = 0; s < static_cast<int>(grp.scales.size()); ++s) {
        plan.cc_cross_scales.push_back(
            CatCatCrossScalePlan{static_cast<int>(cid), g, s, false, false});
      }
    }
    // Also register any uncovered scales (dense_idx < 0) of ga or gb against cc_tables[cid].
    const FactorGroup& ga = plan.groups[static_cast<std::size_t>(tp.ga)];
    const FactorGroup& gb = plan.groups[static_cast<std::size_t>(tp.gb)];
    for (int s = 0; s < static_cast<int>(ga.scales.size()); ++s) {
      if (ga.scales[static_cast<std::size_t>(s)].dense_idx < 0) {
        plan.cc_cross_scales.push_back(
            CatCatCrossScalePlan{static_cast<int>(cid), tp.ga, s, true, false});
      }
    }
    for (int s = 0; s < static_cast<int>(gb.scales.size()); ++s) {
      if (gb.scales[static_cast<std::size_t>(s)].dense_idx < 0) {
        plan.cc_cross_scales.push_back(
            CatCatCrossScalePlan{static_cast<int>(cid), tp.gb, s, false, true});
      }
    }
    for (std::size_t cid2 = cid + 1; cid2 < plan.cc_tables.size(); ++cid2) {
      plan.cc_table_cross_cc_table.push_back({static_cast<int>(cid), static_cast<int>(cid2)});
    }
  }

  // 5. Register remaining cross-group pairs (g1 < g2).
  for (int g1 = 0; g1 < n_groups; ++g1) {
    const FactorGroup& grp1 = plan.groups[static_cast<std::size_t>(g1)];
    for (int g2 = g1 + 1; g2 < n_groups; ++g2) {
      const FactorGroup& grp2 = plan.groups[static_cast<std::size_t>(g2)];
      const int shared_cc = find_cc_for_pair(g1, g2);

      if (!grp1.main_offsets.empty() && !grp2.main_offsets.empty() &&
          !is_main_pair_covered(g1, g2)) {
        MainCrossPlan mc;
        mc.g1 = g1;
        mc.g2 = g2;
        const std::size_t sz = static_cast<std::size_t>(grp1.n_levels) * grp2.n_levels;
        if (sz <= static_cast<std::size_t>(kMaxCrossCells)) {
          mc.use_table = true;
          mc.w_offset = alloc_doubles(sz);
        }
        plan.main_crosses.push_back(mc);
      }

      // g1_main x g2.scales
      if (!grp1.main_offsets.empty() && !grp2.scales.empty()) {
        MainCrossScalesPlan mcs;
        mcs.g_main = g1;
        mcs.g_sc = g2;
        for (int s = 0; s < static_cast<int>(grp2.scales.size()); ++s) {
          if (shared_cc >= 0 && grp2.scales[static_cast<std::size_t>(s)].dense_idx >= 0) {
            continue;  // Covered exactly by cc_tables[shared_cc].wx_ab!
          }
          mcs.scale_indices.push_back(s);
        }
        if (!mcs.scale_indices.empty()) {
          const std::size_t sz =
              static_cast<std::size_t>(grp1.n_levels) * grp2.n_levels * mcs.scale_indices.size();
          if (sz <= static_cast<std::size_t>(kMaxCrossCells)) {
            mcs.use_table = true;
            mcs.w_offset = alloc_doubles(sz);
          }
          plan.main_cross_scales.push_back(std::move(mcs));
        }
      }

      // g2_main x g1.scales
      if (!grp2.main_offsets.empty() && !grp1.scales.empty()) {
        MainCrossScalesPlan mcs;
        mcs.g_main = g2;
        mcs.g_sc = g1;
        for (int s = 0; s < static_cast<int>(grp1.scales.size()); ++s) {
          if (shared_cc >= 0 && grp1.scales[static_cast<std::size_t>(s)].dense_idx >= 0) {
            continue;  // Covered exactly by cc_tables[shared_cc].wx_ab!
          }
          mcs.scale_indices.push_back(s);
        }
        if (!mcs.scale_indices.empty()) {
          const std::size_t sz =
              static_cast<std::size_t>(grp2.n_levels) * grp1.n_levels * mcs.scale_indices.size();
          if (sz <= static_cast<std::size_t>(kMaxCrossCells)) {
            mcs.use_table = true;
            mcs.w_offset = alloc_doubles(sz);
          }
          plan.main_cross_scales.push_back(std::move(mcs));
        }
      }

      // g1.scales x g2.scales (when not sharing a CatCatTable; shared ones are on CatCatTable).
      if (shared_cc < 0 && !grp1.scales.empty() && !grp2.scales.empty()) {
        ScalesCrossScalesPlan scs;
        scs.g1 = g1;
        scs.g2 = g2;
        for (int s1 = 0; s1 < static_cast<int>(grp1.scales.size()); ++s1) {
          for (int s2 = 0; s2 < static_cast<int>(grp2.scales.size()); ++s2) {
            scs.pairs.push_back({s1, s2});
          }
        }
        const std::size_t sz =
            static_cast<std::size_t>(grp1.n_levels) * grp2.n_levels * scs.pairs.size();
        if (sz <= static_cast<std::size_t>(kMaxCrossCells)) {
          scs.use_table = true;
          scs.w_offset = alloc_doubles(sz);
        }
        plan.scales_cross_scales.push_back(std::move(scs));
      }
    }
  }

  plan.has_fast_tables = (plan.total_table_doubles > 0);
  return plan;
}

// Accumulate all factor-grouped L1/L2 tables for one tile [row_beg, row_beg + count).
template <int W>
SM_INLINE void accumulate_factor_tables_tile(
    const BlockPlan& plan, std::size_t row_beg, int count, const double* __restrict__ w,
    const double* __restrict__ g, const double* const* dptrs, double* __restrict__ x_row,
    double* __restrict__ tables, double* __restrict__ h_mat, double* __restrict__ g_vec, int p) {
  const int n_num = plan.n_num_dense;
  const int d_pad = plan.d_pad;

  // Pack non-intercept dense columns into row-major X_row[i * d_pad + d] in L1/L2.
  if (plan.need_x_row && n_num > 0) {
    if (d_pad > n_num) {
      for (int i = 0; i < count; ++i) {
        double* row = x_row + static_cast<std::size_t>(i) * d_pad;
        for (int d = n_num; d < d_pad; ++d) {
          row[d] = 0.0;
        }
      }
    }
    for (int d = 0; d < n_num; ++d) {
      const double* __restrict__ col = dptrs[plan.num_dense_pos[static_cast<std::size_t>(d)]];
      double* __restrict__ dst = x_row + d;
      for (int i = 0; i < count; ++i) {
        dst[static_cast<std::size_t>(i) * d_pad] = col[i];
      }
    }
  }

  // 1. CatCatTables (each covers A:B, A, B, and their dense + shared-scale crosses).
  for (const auto& tp : plan.cc_tables) {
    const FactorGroup& ga = plan.groups[static_cast<std::size_t>(tp.ga)];
    const FactorGroup& gb = plan.groups[static_cast<std::size_t>(tp.gb)];
    const std::int32_t* __restrict__ ca = ga.codes + row_beg;
    const std::int32_t* __restrict__ cb = gb.codes + row_beg;
    const int na = tp.n_levels_a;
    double* __restrict__ w_ab = tables + tp.w_offset;
    double* __restrict__ g_ab = tables + tp.g_offset;
    if (d_pad > 0) {
      double* __restrict__ wx_ab = tables + tp.wx_offset;
      for (int i = 0; i < count; ++i) {
        const int cell = (cb[i] - 1) * na + (ca[i] - 1);
        const double wi = w[i];
        w_ab[cell] += wi;
        g_ab[cell] += g[i];
        axpy_row<W, false>(wx_ab + static_cast<std::size_t>(cell) * d_pad,
                           x_row + static_cast<std::size_t>(i) * d_pad, wi, d_pad);
      }
    } else {
      for (int i = 0; i < count; ++i) {
        const int cell = (cb[i] - 1) * na + (ca[i] - 1);
        w_ab[cell] += w[i];
        g_ab[cell] += g[i];
      }
    }

    // Uncovered ga.scales x gb.scales pairs (e.g. f1:x4 x f2:ns1..5).
    const std::size_t n_uncov = tp.uncov_scale_pairs.size();
    if (n_uncov > 0) {
      if (tp.use_uncov_pair_table) {
        double* __restrict__ wt = tables + tp.uncov_pair_offset;
        const double* sa_ptrs[32];
        const double* sb_ptrs[32];
        std::vector<const double*> sa_heap;
        std::vector<const double*> sb_heap;
        const double** pa = sa_ptrs;
        const double** pb = sb_ptrs;
        if (n_uncov > 32) {
          sa_heap.resize(n_uncov);
          sb_heap.resize(n_uncov);
          pa = sa_heap.data();
          pb = sb_heap.data();
        }
        for (std::size_t u = 0; u < n_uncov; ++u) {
          pa[u] =
              ga.scales[static_cast<std::size_t>(tp.uncov_scale_pairs[u].sa)].scale_col + row_beg;
          pb[u] =
              gb.scales[static_cast<std::size_t>(tp.uncov_scale_pairs[u].sb)].scale_col + row_beg;
        }
        for (int i = 0; i < count; ++i) {
          const int cell = (cb[i] - 1) * na + (ca[i] - 1);
          const double wi = w[i];
          double* __restrict__ dst = wt + static_cast<std::size_t>(cell) * n_uncov;
          for (std::size_t u = 0; u < n_uncov; ++u) {
            dst[u] += wi * pa[u][i] * pb[u][i];
          }
        }
      } else {
        for (const auto& up : tp.uncov_scale_pairs) {
          const ScaleEntry& sa = ga.scales[static_cast<std::size_t>(up.sa)];
          const ScaleEntry& sb = gb.scales[static_cast<std::size_t>(up.sb)];
          const double* xa = sa.scale_col + row_beg;
          const double* xb = sb.scale_col + row_beg;
          for (int i = 0; i < count; ++i) {
            const int ia = onehot_col(ca[i], ga.ref_level);
            const int ib = onehot_col(cb[i], gb.ref_level);
            if (ia >= 0 && ib >= 0) {
              add_upper(h_mat, p, sa.col_of(ia), sb.col_of(ib), w[i] * xa[i] * xb[i]);
            }
          }
        }
      }
    }
  }

  // 2. Uncovered CatTables (e.g. f3 main + f3 x Dense).
  for (const auto& ct : plan.cat_tables) {
    const FactorGroup& grp = plan.groups[static_cast<std::size_t>(ct.g)];
    const std::int32_t* __restrict__ codes = grp.codes + row_beg;
    double* __restrict__ w_g = tables + ct.w_offset;
    double* __restrict__ g_g = tables + ct.g_offset;
    if (d_pad > 0) {
      double* __restrict__ wx_g = tables + ct.wx_offset;
      for (int i = 0; i < count; ++i) {
        const int lv = codes[i] - 1;
        const double wi = w[i];
        w_g[lv] += wi;
        g_g[lv] += g[i];
        axpy_row<W, false>(wx_g + static_cast<std::size_t>(lv) * d_pad,
                           x_row + static_cast<std::size_t>(i) * d_pad, wi, d_pad);
      }
    } else {
      for (int i = 0; i < count; ++i) {
        const int lv = codes[i] - 1;
        w_g[lv] += w[i];
        g_g[lv] += g[i];
      }
    }
  }

  // 3. ScaleDenseTables (e.g. f2:ns1..5 + f2:x5, f1:x4 -> gradient, x Dense, x self).
  for (const auto& st : plan.scale_dense_tables) {
    const FactorGroup& grp = plan.groups[static_cast<std::size_t>(st.g)];
    const std::int32_t* __restrict__ codes = grp.codes + row_beg;
    const int ns = st.n_scales;
    double* __restrict__ gs = tables + st.gs_offset;
    double* __restrict__ ws = tables + st.ws_offset;
    double* __restrict__ wxs = (d_pad > 0) ? (tables + st.wxs_offset) : nullptr;

    const double* sc_stack[32];
    std::vector<const double*> sc_heap;
    const double** sptrs = sc_stack;
    bool need_ws = false;
    if (ns > 32) {
      sc_heap.resize(static_cast<std::size_t>(ns));
      sptrs = sc_heap.data();
    }
    for (int s = 0; s < ns; ++s) {
      const ScaleEntry& se = grp.scales[static_cast<std::size_t>(s)];
      sptrs[s] = se.scale_col + row_beg;
      if (se.dense_idx < 0 || (grp.covering_cc < 0 && grp.cat_table_idx < 0)) {
        need_ws = true;
      }
    }

    if (ns == 1 && !need_ws && d_pad > 0) {
      const double* __restrict__ sc0 = sptrs[0];
      for (int i = 0; i < count; ++i) {
        const int lv = codes[i] - 1;
        const double sv = sc0[i];
        gs[lv] += g[i] * sv;
        axpy_row<W, false>(wxs + static_cast<std::size_t>(lv) * d_pad,
                           x_row + static_cast<std::size_t>(i) * d_pad, w[i] * sv, d_pad);
      }
    } else {
      for (int i = 0; i < count; ++i) {
        const int lv = codes[i] - 1;
        const double wi = w[i];
        const double gi = g[i];
        const double* __restrict__ xr =
            d_pad > 0 ? (x_row + static_cast<std::size_t>(i) * d_pad) : nullptr;
        const int base = lv * ns;
        for (int s = 0; s < ns; ++s) {
          const double sv = sptrs[s][i];
          gs[base + s] += gi * sv;
          const double wsv = wi * sv;
          if (need_ws) {
            ws[base + s] += wsv;
          }
          if (d_pad > 0) {
            axpy_row<W, false>(wxs + static_cast<std::size_t>(base + s) * d_pad, xr, wsv, d_pad);
          }
        }
      }
    }

    for (const auto& ep : st.extra_ss_pairs) {
      const double* __restrict__ x1 = sptrs[ep.s1];
      const double* __restrict__ x2 = sptrs[ep.s2];
      double* __restrict__ dst = tables + ep.offset;
      for (int i = 0; i < count; ++i) {
        dst[codes[i] - 1] += w[i] * x1[i] * x2[i];
      }
    }
  }

  // 4. CatCrossCatCat tables (e.g. f3 x (f1:f2, f1, f2) in one branch-free pass!).
  for (const auto& xp : plan.cat_cross_cc) {
    const FactorGroup& grp = plan.groups[static_cast<std::size_t>(xp.g)];
    const CatCatTablePlan& tp = plan.cc_tables[static_cast<std::size_t>(xp.cc_idx)];
    const FactorGroup& ga = plan.groups[static_cast<std::size_t>(tp.ga)];
    const FactorGroup& gb = plan.groups[static_cast<std::size_t>(tp.gb)];
    const std::int32_t* __restrict__ cg = grp.codes + row_beg;
    const std::int32_t* __restrict__ ca = ga.codes + row_beg;
    const std::int32_t* __restrict__ cb = gb.codes + row_beg;
    const int na = tp.n_levels_a;
    const int n_cells = xp.n_cells_cc;
    double* __restrict__ wt = tables + xp.w_offset;
    for (int i = 0; i < count; ++i) {
      const int cab = (cb[i] - 1) * na + (ca[i] - 1);
      wt[(cg[i] - 1) * n_cells + cab] += w[i];
    }
  }

  // 5. Remaining Main x Main crosses.
  for (const auto& mc : plan.main_crosses) {
    const FactorGroup& g1 = plan.groups[static_cast<std::size_t>(mc.g1)];
    const FactorGroup& g2 = plan.groups[static_cast<std::size_t>(mc.g2)];
    const std::int32_t* __restrict__ c1 = g1.codes + row_beg;
    const std::int32_t* __restrict__ c2 = g2.codes + row_beg;
    if (mc.use_table) {
      double* __restrict__ wt = tables + mc.w_offset;
      const int n2 = g2.n_levels;
      for (int i = 0; i < count; ++i) {
        wt[(c1[i] - 1) * n2 + (c2[i] - 1)] += w[i];
      }
    } else {
      for (int o1 : g1.main_offsets) {
        for (int o2 : g2.main_offsets) {
          for (int i = 0; i < count; ++i) {
            const int i1 = onehot_col(c1[i], g1.ref_level);
            const int i2 = onehot_col(c2[i], g2.ref_level);
            if (i1 >= 0 && i2 >= 0) {
              add_upper(h_mat, p, o1 + i1, o2 + i2, w[i]);
            }
          }
        }
      }
    }
  }

  // 6. Main x Scales crosses (e.g. f3 x f2.scales, f3 x f1.scales).
  for (const auto& mcs : plan.main_cross_scales) {
    const FactorGroup& gm = plan.groups[static_cast<std::size_t>(mcs.g_main)];
    const FactorGroup& gs = plan.groups[static_cast<std::size_t>(mcs.g_sc)];
    const std::int32_t* __restrict__ cm = gm.codes + row_beg;
    const std::int32_t* __restrict__ cs = gs.codes + row_beg;
    const int n_sc = static_cast<int>(mcs.scale_indices.size());
    if (mcs.use_table) {
      double* __restrict__ wt = tables + mcs.w_offset;
      const int ns_lv = gs.n_levels;
      if (n_sc == 1) {
        const double* __restrict__ x0 =
            gs.scales[static_cast<std::size_t>(mcs.scale_indices[0])].scale_col + row_beg;
        for (int i = 0; i < count; ++i) {
          wt[(cm[i] - 1) * ns_lv + (cs[i] - 1)] += w[i] * x0[i];
        }
      } else {
        const double* sp_stack[32];
        std::vector<const double*> sp_heap;
        const double** sp = sp_stack;
        if (n_sc > 32) {
          sp_heap.resize(static_cast<std::size_t>(n_sc));
          sp = sp_heap.data();
        }
        for (int k = 0; k < n_sc; ++k) {
          sp[k] =
              gs.scales[static_cast<std::size_t>(mcs.scale_indices[static_cast<std::size_t>(k)])]
                  .scale_col +
              row_beg;
        }
        for (int i = 0; i < count; ++i) {
          const int cell = (cm[i] - 1) * ns_lv + (cs[i] - 1);
          const double wi = w[i];
          double* __restrict__ dst = wt + static_cast<std::size_t>(cell) * n_sc;
          for (int k = 0; k < n_sc; ++k) {
            dst[k] += wi * sp[k][i];
          }
        }
      }
    } else {
      for (int om : gm.main_offsets) {
        for (int sidx : mcs.scale_indices) {
          const ScaleEntry& se = gs.scales[static_cast<std::size_t>(sidx)];
          const double* __restrict__ x0 = se.scale_col + row_beg;
          for (int i = 0; i < count; ++i) {
            const int im = onehot_col(cm[i], gm.ref_level);
            const int is = onehot_col(cs[i], gs.ref_level);
            if (im >= 0 && is >= 0) {
              add_upper(h_mat, p, om + im, se.col_of(is), w[i] * x0[i]);
            }
          }
        }
      }
    }
  }

  // 7. Scales x Scales crosses across distinct groups without shared CatCatTable.
  for (const auto& scs : plan.scales_cross_scales) {
    const FactorGroup& g1 = plan.groups[static_cast<std::size_t>(scs.g1)];
    const FactorGroup& g2 = plan.groups[static_cast<std::size_t>(scs.g2)];
    const std::int32_t* __restrict__ c1 = g1.codes + row_beg;
    const std::int32_t* __restrict__ c2 = g2.codes + row_beg;
    const int n_pr = static_cast<int>(scs.pairs.size());
    if (scs.use_table) {
      double* __restrict__ wt = tables + scs.w_offset;
      const int n2 = g2.n_levels;
      for (int k = 0; k < n_pr; ++k) {
        const double* __restrict__ x1 =
            g1.scales[static_cast<std::size_t>(scs.pairs[static_cast<std::size_t>(k)].first)]
                .scale_col +
            row_beg;
        const double* __restrict__ x2 =
            g2.scales[static_cast<std::size_t>(scs.pairs[static_cast<std::size_t>(k)].second)]
                .scale_col +
            row_beg;
        for (int i = 0; i < count; ++i) {
          const int cell = (c1[i] - 1) * n2 + (c2[i] - 1);
          wt[static_cast<std::size_t>(cell) * n_pr + k] += w[i] * x1[i] * x2[i];
        }
      }
    } else {
      for (const auto& pr : scs.pairs) {
        const ScaleEntry& s1 = g1.scales[static_cast<std::size_t>(pr.first)];
        const ScaleEntry& s2 = g2.scales[static_cast<std::size_t>(pr.second)];
        const double* __restrict__ x1 = s1.scale_col + row_beg;
        const double* __restrict__ x2 = s2.scale_col + row_beg;
        for (int i = 0; i < count; ++i) {
          const int i1 = onehot_col(c1[i], g1.ref_level);
          const int i2 = onehot_col(c2[i], g2.ref_level);
          if (i1 >= 0 && i2 >= 0) {
            add_upper(h_mat, p, s1.col_of(i1), s2.col_of(i2), w[i] * x1[i] * x2[i]);
          }
        }
      }
    }
  }

  // 8. Uncovered CatCatTable x Scale crosses (rare: third group with scales or scale not in dense).
  for (const auto& cs : plan.cc_cross_scales) {
    const CatCatTablePlan& tp = plan.cc_tables[static_cast<std::size_t>(cs.cc_idx)];
    const FactorGroup& ga = plan.groups[static_cast<std::size_t>(tp.ga)];
    const FactorGroup& gb = plan.groups[static_cast<std::size_t>(tp.gb)];
    const FactorGroup& gs = plan.groups[static_cast<std::size_t>(cs.g_sc)];
    const ScaleEntry& se = gs.scales[static_cast<std::size_t>(cs.scale_idx)];
    const std::int32_t* __restrict__ ca = ga.codes + row_beg;
    const std::int32_t* __restrict__ cb = gb.codes + row_beg;
    const std::int32_t* __restrict__ csc = gs.codes + row_beg;
    const double* __restrict__ xs = se.scale_col + row_beg;
    for (int cc_off : tp.cc_offsets) {
      for (int i = 0; i < count; ++i) {
        const int ia = onehot_col(ca[i], ga.ref_level);
        const int ib = onehot_col(cb[i], gb.ref_level);
        if (ia < 0 || ib < 0) {
          continue;
        }
        const int is = cs.is_same_a ? ia : (cs.is_same_b ? ib : onehot_col(csc[i], gs.ref_level));
        if (is >= 0) {
          add_upper(h_mat, p, cc_off + ib * tp.wa + ia, se.col_of(is), w[i] * xs[i]);
        }
      }
    }
  }

  // 9. Fallback for high-cardinality main groups, scale groups, and large CatCat blocks.
  for (int gid : plan.fallback_main_groups) {
    const FactorGroup& grp = plan.groups[static_cast<std::size_t>(gid)];
    const std::int32_t* __restrict__ codes = grp.codes + row_beg;
    for (std::size_t m = 0; m < grp.main_offsets.size(); ++m) {
      const int off = grp.main_offsets[m];
      for (int i = 0; i < count; ++i) {
        const int c = onehot_col(codes[i], grp.ref_level);
        if (c >= 0) {
          const int idx = off + c;
          h_mat[static_cast<std::size_t>(idx) * p + idx] += w[i];
          g_vec[idx] += g[i];
          if (plan.intercept_col >= 0) {
            add_upper(h_mat, p, plan.intercept_col, idx, w[i]);
          }
          for (std::size_t m2 = m + 1; m2 < grp.main_offsets.size(); ++m2) {
            add_upper(h_mat, p, idx, grp.main_offsets[m2] + c, w[i]);
          }
        }
      }
      for (int d = 0; d < n_num; ++d) {
        const int cd = plan.num_dense_cidx[static_cast<std::size_t>(d)];
        const double* __restrict__ xd = dptrs[plan.num_dense_pos[static_cast<std::size_t>(d)]];
        for (int i = 0; i < count; ++i) {
          const int c = onehot_col(codes[i], grp.ref_level);
          if (c >= 0) {
            add_upper(h_mat, p, off + c, cd, w[i] * xd[i]);
          }
        }
      }
    }
  }

  for (int gid : plan.fallback_scale_groups) {
    const FactorGroup& grp = plan.groups[static_cast<std::size_t>(gid)];
    const std::int32_t* __restrict__ codes = grp.codes + row_beg;
    const int ns = static_cast<int>(grp.scales.size());
    for (int s = 0; s < ns; ++s) {
      const ScaleEntry& se = grp.scales[static_cast<std::size_t>(s)];
      const double* __restrict__ xs = se.scale_col + row_beg;
      for (int i = 0; i < count; ++i) {
        const int c = onehot_col(codes[i], grp.ref_level);
        if (c >= 0) {
          const int idx = se.col_of(c);
          const double sv = xs[i];
          const double wsv = w[i] * sv;
          h_mat[static_cast<std::size_t>(idx) * p + idx] += wsv * sv;
          g_vec[idx] += g[i] * sv;
          if (plan.intercept_col >= 0) {
            add_upper(h_mat, p, plan.intercept_col, idx, wsv);
          }
          for (int om : grp.main_offsets) {
            add_upper(h_mat, p, om + c, idx, wsv);
          }
        }
      }
      for (int s2 = s + 1; s2 < ns; ++s2) {
        const ScaleEntry& se2 = grp.scales[static_cast<std::size_t>(s2)];
        const double* __restrict__ xs2 = se2.scale_col + row_beg;
        for (int i = 0; i < count; ++i) {
          const int c = onehot_col(codes[i], grp.ref_level);
          if (c >= 0) {
            add_upper(h_mat, p, se.col_of(c), se2.col_of(c), w[i] * xs[i] * xs2[i]);
          }
        }
      }
      for (int d = 0; d < n_num; ++d) {
        const int cd = plan.num_dense_cidx[static_cast<std::size_t>(d)];
        const double* __restrict__ xd = dptrs[plan.num_dense_pos[static_cast<std::size_t>(d)]];
        for (int i = 0; i < count; ++i) {
          const int c = onehot_col(codes[i], grp.ref_level);
          if (c >= 0) {
            add_upper(h_mat, p, se.col_of(c), cd, w[i] * xs[i] * xd[i]);
          }
        }
      }
    }
  }

  for (const auto& pr : plan.fallback_g_cross_cc) {
    const FactorGroup& grp = plan.groups[static_cast<std::size_t>(pr.first)];
    const CatCatTablePlan& tp = plan.cc_tables[static_cast<std::size_t>(pr.second)];
    const FactorGroup& ga = plan.groups[static_cast<std::size_t>(tp.ga)];
    const FactorGroup& gb = plan.groups[static_cast<std::size_t>(tp.gb)];
    const std::int32_t* __restrict__ cg = grp.codes + row_beg;
    const std::int32_t* __restrict__ ca = ga.codes + row_beg;
    const std::int32_t* __restrict__ cb = gb.codes + row_beg;
    for (int og : grp.main_offsets) {
      for (int cc_off : tp.cc_offsets) {
        for (int i = 0; i < count; ++i) {
          const int ig = onehot_col(cg[i], grp.ref_level);
          const int ia = onehot_col(ca[i], ga.ref_level);
          const int ib = onehot_col(cb[i], gb.ref_level);
          if (ig >= 0 && ia >= 0 && ib >= 0) {
            add_upper(h_mat, p, og + ig, cc_off + ib * tp.wa + ia, w[i]);
          }
        }
      }
    }
  }

  for (const auto& pr : plan.cc_table_cross_cc_table) {
    const CatCatTablePlan& t1 = plan.cc_tables[static_cast<std::size_t>(pr.first)];
    const CatCatTablePlan& t2 = plan.cc_tables[static_cast<std::size_t>(pr.second)];
    const FactorGroup& ga1 = plan.groups[static_cast<std::size_t>(t1.ga)];
    const FactorGroup& gb1 = plan.groups[static_cast<std::size_t>(t1.gb)];
    const FactorGroup& ga2 = plan.groups[static_cast<std::size_t>(t2.ga)];
    const FactorGroup& gb2 = plan.groups[static_cast<std::size_t>(t2.gb)];
    const std::int32_t* ca1 = ga1.codes + row_beg;
    const std::int32_t* cb1 = gb1.codes + row_beg;
    const std::int32_t* ca2 = ga2.codes + row_beg;
    const std::int32_t* cb2 = gb2.codes + row_beg;
    for (int o1 : t1.cc_offsets) {
      for (int o2 : t2.cc_offsets) {
        for (int i = 0; i < count; ++i) {
          const int ia1 = onehot_col(ca1[i], ga1.ref_level);
          const int ib1 = onehot_col(cb1[i], gb1.ref_level);
          const int ia2 = onehot_col(ca2[i], ga2.ref_level);
          const int ib2 = onehot_col(cb2[i], gb2.ref_level);
          if (ia1 >= 0 && ib1 >= 0 && ia2 >= 0 && ib2 >= 0) {
            add_upper(h_mat, p, o1 + ib1 * t1.wa + ia1, o2 + ib2 * t2.wa + ia2, w[i]);
          }
        }
      }
    }
  }

  // Large fallback CatCat blocks (n_cells > 256 or self-pair or D_num > 64).
  for (std::size_t m = 0; m < plan.fallback_catcats.size(); ++m) {
    const FastCatCatRef& cc = plan.fallback_catcats[m];
    const std::int32_t* ca = cc.codes_a + row_beg;
    const std::int32_t* cb = cc.codes_b + row_beg;
    const int off = cc.col_offset;
    const int wa = cc.wa;
    for (int i = 0; i < count; ++i) {
      const int ia = onehot_col(ca[i], cc.ref_a);
      const int ib = onehot_col(cb[i], cc.ref_b);
      if (ia >= 0 && ib >= 0) {
        const int idx = off + ib * wa + ia;
        h_mat[static_cast<std::size_t>(idx) * p + idx] += w[i];
        g_vec[idx] += g[i];
        if (plan.intercept_col >= 0) {
          add_upper(h_mat, p, plan.intercept_col, idx, w[i]);
        }
      }
    }
    for (int d = 0; d < n_num; ++d) {
      const int cd = plan.num_dense_cidx[static_cast<std::size_t>(d)];
      const double* xd = dptrs[plan.num_dense_pos[static_cast<std::size_t>(d)]];
      for (int i = 0; i < count; ++i) {
        const int ia = onehot_col(ca[i], cc.ref_a);
        const int ib = onehot_col(cb[i], cc.ref_b);
        if (ia >= 0 && ib >= 0) {
          add_upper(h_mat, p, cd, off + ib * wa + ia, w[i] * xd[i]);
        }
      }
    }
    for (const auto& grp : plan.groups) {
      const std::int32_t* cg = grp.codes + row_beg;
      for (int og : grp.main_offsets) {
        for (int i = 0; i < count; ++i) {
          const int ia = onehot_col(ca[i], cc.ref_a);
          const int ib = onehot_col(cb[i], cc.ref_b);
          const int ig = onehot_col(cg[i], grp.ref_level);
          if (ia >= 0 && ib >= 0 && ig >= 0) {
            add_upper(h_mat, p, og + ig, off + ib * wa + ia, w[i]);
          }
        }
      }
      for (const auto& se : grp.scales) {
        const double* xs = se.scale_col + row_beg;
        for (int i = 0; i < count; ++i) {
          const int ia = onehot_col(ca[i], cc.ref_a);
          const int ib = onehot_col(cb[i], cc.ref_b);
          const int ig = onehot_col(cg[i], grp.ref_level);
          if (ia >= 0 && ib >= 0 && ig >= 0) {
            add_upper(h_mat, p, se.col_of(ig), off + ib * wa + ia, w[i] * xs[i]);
          }
        }
      }
    }
    for (const auto& tp : plan.cc_tables) {
      const FactorGroup& tga = plan.groups[static_cast<std::size_t>(tp.ga)];
      const FactorGroup& tgb = plan.groups[static_cast<std::size_t>(tp.gb)];
      const std::int32_t* tca = tga.codes + row_beg;
      const std::int32_t* tcb = tgb.codes + row_beg;
      for (int toff : tp.cc_offsets) {
        for (int i = 0; i < count; ++i) {
          const int ia = onehot_col(ca[i], cc.ref_a);
          const int ib = onehot_col(cb[i], cc.ref_b);
          const int tia = onehot_col(tca[i], tga.ref_level);
          const int tib = onehot_col(tcb[i], tgb.ref_level);
          if (ia >= 0 && ib >= 0 && tia >= 0 && tib >= 0) {
            add_upper(h_mat, p, off + ib * wa + ia, toff + tib * tp.wa + tia, w[i]);
          }
        }
      }
    }
    for (std::size_t m2 = m + 1; m2 < plan.fallback_catcats.size(); ++m2) {
      const FastCatCatRef& cc2 = plan.fallback_catcats[m2];
      const std::int32_t* ca2 = cc2.codes_a + row_beg;
      const std::int32_t* cb2 = cc2.codes_b + row_beg;
      for (int i = 0; i < count; ++i) {
        const int ia = onehot_col(ca[i], cc.ref_a);
        const int ib = onehot_col(cb[i], cc.ref_b);
        const int ia2 = onehot_col(ca2[i], cc2.ref_a);
        const int ib2 = onehot_col(cb2[i], cc2.ref_b);
        if (ia >= 0 && ib >= 0 && ia2 >= 0 && ib2 >= 0) {
          add_upper(h_mat, p, off + ib * wa + ia, cc2.col_offset + ib2 * cc2.wa + ia2, w[i]);
        }
      }
    }
  }
}

// Flush one thread's L1/L2 factor tables into its h_mat and g_vec once after all tiles.
inline void flush_factor_tables(const BlockPlan& plan, const double* tables, double* h_mat,
                                double* g_vec, int p) {
  const int n_num = plan.n_num_dense;
  const int d_pad = plan.d_pad;
  const int ic = plan.intercept_col;

  auto flush_group_main_from_wx = [&](const FactorGroup& grp, const double* w_g, const double* g_g,
                                      const double* wx_g) {
    for (int lv = 0; lv < grp.n_levels; ++lv) {
      const int c = onehot_col(lv + 1, grp.ref_level);
      if (c < 0) {
        continue;
      }
      const double wv = w_g[lv];
      const double gv = g_g[lv];
      for (std::size_t m = 0; m < grp.main_offsets.size(); ++m) {
        const int idx = grp.main_offsets[m] + c;
        h_mat[static_cast<std::size_t>(idx) * p + idx] += wv;
        g_vec[idx] += gv;
        if (ic >= 0) {
          add_upper(h_mat, p, ic, idx, wv);
        }
        for (std::size_t m2 = m + 1; m2 < grp.main_offsets.size(); ++m2) {
          add_upper(h_mat, p, idx, grp.main_offsets[m2] + c, wv);
        }
        if (wx_g != nullptr) {
          const double* row = wx_g + static_cast<std::size_t>(lv) * d_pad;
          for (int d = 0; d < n_num; ++d) {
            add_upper(h_mat, p, idx, plan.num_dense_cidx[static_cast<std::size_t>(d)], row[d]);
          }
        }
      }
      // Also flush (g:scale) x Intercept and (g:scale) x g_main for scales present in num_dense.
      if (wx_g != nullptr && grp.scale_dense_idx >= 0) {
        const double* row = wx_g + static_cast<std::size_t>(lv) * d_pad;
        for (const auto& se : grp.scales) {
          if (se.dense_idx >= 0) {
            const double val = row[se.dense_idx];
            const int s_col = se.col_of(c);
            if (ic >= 0) {
              add_upper(h_mat, p, ic, s_col, val);
            }
            for (int om : grp.main_offsets) {
              add_upper(h_mat, p, om + c, s_col, val);
            }
          }
        }
      }
    }
  };

  // 1. Flush CatCatTables + covered marginals (ga, gb, and shared scales).
  for (std::size_t cid = 0; cid < plan.cc_tables.size(); ++cid) {
    const CatCatTablePlan& tp = plan.cc_tables[cid];
    const FactorGroup& ga = plan.groups[static_cast<std::size_t>(tp.ga)];
    const FactorGroup& gb = plan.groups[static_cast<std::size_t>(tp.gb)];
    const int na = tp.n_levels_a;
    const int nb = tp.n_levels_b;
    const double* w_ab = tables + tp.w_offset;
    const double* g_ab = tables + tp.g_offset;
    const double* wx_ab = (d_pad > 0) ? (tables + tp.wx_offset) : nullptr;

    for (int lb = 0; lb < nb; ++lb) {
      const int ib = onehot_col(lb + 1, gb.ref_level);
      for (int la = 0; la < na; ++la) {
        const int ia = onehot_col(la + 1, ga.ref_level);
        if (ia < 0 || ib < 0) {
          continue;
        }
        const int cell = lb * na + la;
        const double wv = w_ab[cell];
        const double gv = g_ab[cell];
        const double* wx_row =
            (wx_ab != nullptr) ? (wx_ab + static_cast<std::size_t>(cell) * d_pad) : nullptr;

        // CatCat self, gradient, x Intercept, x Dense, x ga_main, x gb_main, x shared scales.
        for (std::size_t m = 0; m < tp.cc_offsets.size(); ++m) {
          const int idx = tp.cc_offsets[m] + ib * tp.wa + ia;
          h_mat[static_cast<std::size_t>(idx) * p + idx] += wv;
          g_vec[idx] += gv;
          if (ic >= 0) {
            add_upper(h_mat, p, ic, idx, wv);
          }
          for (std::size_t m2 = m + 1; m2 < tp.cc_offsets.size(); ++m2) {
            add_upper(h_mat, p, idx, tp.cc_offsets[m2] + ib * tp.wa + ia, wv);
          }
          if (wx_row != nullptr) {
            for (int d = 0; d < n_num; ++d) {
              add_upper(h_mat, p, idx, plan.num_dense_cidx[static_cast<std::size_t>(d)], wx_row[d]);
            }
          }
          for (int oa : ga.main_offsets) {
            add_upper(h_mat, p, oa + ia, idx, wv);
          }
          for (int ob : gb.main_offsets) {
            add_upper(h_mat, p, ob + ib, idx, wv);
          }
          if (wx_row != nullptr) {
            for (const auto& se : ga.scales) {
              if (se.dense_idx >= 0) {
                add_upper(h_mat, p, se.col_of(ia), idx, wx_row[se.dense_idx]);
              }
            }
            for (const auto& se : gb.scales) {
              if (se.dense_idx >= 0) {
                add_upper(h_mat, p, se.col_of(ib), idx, wx_row[se.dense_idx]);
              }
            }
          }
        }

        // ga_main x gb_main
        for (int oa : ga.main_offsets) {
          for (int ob : gb.main_offsets) {
            add_upper(h_mat, p, oa + ia, ob + ib, wv);
          }
        }

        // ga_main x gb.scales (where dense_idx >= 0) and gb_main x ga.scales
        if (wx_row != nullptr) {
          for (int oa : ga.main_offsets) {
            for (const auto& se : gb.scales) {
              if (se.dense_idx >= 0) {
                add_upper(h_mat, p, oa + ia, se.col_of(ib), wx_row[se.dense_idx]);
              }
            }
          }
          for (int ob : gb.main_offsets) {
            for (const auto& se : ga.scales) {
              if (se.dense_idx >= 0) {
                add_upper(h_mat, p, ob + ib, se.col_of(ia), wx_row[se.dense_idx]);
              }
            }
          }
          // ga.scales x gb.scales matching a kNumNum product column in num_dense.
          for (const auto& cp : tp.covered_scale_pairs) {
            add_upper(h_mat, p, ga.scales[static_cast<std::size_t>(cp.sa)].col_of(ia),
                      gb.scales[static_cast<std::size_t>(cp.sb)].col_of(ib), wx_row[cp.dense_idx]);
          }
        }

        // Uncovered ga.scales x gb.scales from compact table.
        if (tp.use_uncov_pair_table) {
          const std::size_t n_uncov = tp.uncov_scale_pairs.size();
          const double* urow =
              tables + tp.uncov_pair_offset + static_cast<std::size_t>(cell) * n_uncov;
          for (std::size_t u = 0; u < n_uncov; ++u) {
            const auto& up = tp.uncov_scale_pairs[u];
            add_upper(h_mat, p, ga.scales[static_cast<std::size_t>(up.sa)].col_of(ia),
                      gb.scales[static_cast<std::size_t>(up.sb)].col_of(ib), urow[u]);
          }
        }
      }
    }

    // Marginal flush for ga if covered by this CatCatTable.
    if (ga.covering_cc == static_cast<int>(cid) && ga.covering_is_a) {
      std::vector<double> w_a(static_cast<std::size_t>(na), 0.0);
      std::vector<double> g_a(static_cast<std::size_t>(na), 0.0);
      std::vector<double> wx_a(static_cast<std::size_t>(na) * d_pad, 0.0);
      for (int lb = 0; lb < nb; ++lb) {
        for (int la = 0; la < na; ++la) {
          const int cell = lb * na + la;
          w_a[static_cast<std::size_t>(la)] += w_ab[cell];
          g_a[static_cast<std::size_t>(la)] += g_ab[cell];
          if (wx_ab != nullptr) {
            const double* src = wx_ab + static_cast<std::size_t>(cell) * d_pad;
            double* dst = wx_a.data() + static_cast<std::size_t>(la) * d_pad;
            for (int d = 0; d < n_num; ++d) {
              dst[d] += src[d];
            }
          }
        }
      }
      flush_group_main_from_wx(ga, w_a.data(), g_a.data(), d_pad > 0 ? wx_a.data() : nullptr);
    }

    // Marginal flush for gb if covered by this CatCatTable.
    if (gb.covering_cc == static_cast<int>(cid) && !gb.covering_is_a) {
      std::vector<double> w_b(static_cast<std::size_t>(nb), 0.0);
      std::vector<double> g_b(static_cast<std::size_t>(nb), 0.0);
      std::vector<double> wx_b(static_cast<std::size_t>(nb) * d_pad, 0.0);
      for (int lb = 0; lb < nb; ++lb) {
        double wb_acc = 0.0;
        double gb_acc = 0.0;
        double* dst = d_pad > 0 ? (wx_b.data() + static_cast<std::size_t>(lb) * d_pad) : nullptr;
        for (int la = 0; la < na; ++la) {
          const int cell = lb * na + la;
          wb_acc += w_ab[cell];
          gb_acc += g_ab[cell];
          if (wx_ab != nullptr) {
            const double* src = wx_ab + static_cast<std::size_t>(cell) * d_pad;
            for (int d = 0; d < n_num; ++d) {
              dst[d] += src[d];
            }
          }
        }
        w_b[static_cast<std::size_t>(lb)] = wb_acc;
        g_b[static_cast<std::size_t>(lb)] = gb_acc;
      }
      flush_group_main_from_wx(gb, w_b.data(), g_b.data(), d_pad > 0 ? wx_b.data() : nullptr);
    }
  }

  // 2. Flush standalone CatTables.
  for (const auto& ct : plan.cat_tables) {
    const FactorGroup& grp = plan.groups[static_cast<std::size_t>(ct.g)];
    flush_group_main_from_wx(grp, tables + ct.w_offset, tables + ct.g_offset,
                             d_pad > 0 ? (tables + ct.wx_offset) : nullptr);
  }

  // 3. Flush ScaleDenseTables.
  for (const auto& st : plan.scale_dense_tables) {
    const FactorGroup& grp = plan.groups[static_cast<std::size_t>(st.g)];
    const int ns = st.n_scales;
    const double* gs = tables + st.gs_offset;
    const double* ws = tables + st.ws_offset;
    const double* wxs = (d_pad > 0) ? (tables + st.wxs_offset) : nullptr;
    const bool has_group_wx = (grp.covering_cc >= 0 || grp.cat_table_idx >= 0);

    for (int lv = 0; lv < grp.n_levels; ++lv) {
      const int c = onehot_col(lv + 1, grp.ref_level);
      if (c < 0) {
        continue;
      }
      const int base = lv * ns;
      for (int s = 0; s < ns; ++s) {
        const ScaleEntry& se = grp.scales[static_cast<std::size_t>(s)];
        const int s_col = se.col_of(c);
        g_vec[s_col] += gs[base + s];

        // Flush x Intercept and x g_main if not already flushed from group's wx table.
        if (!(has_group_wx && se.dense_idx >= 0)) {
          const double wsv = ws[base + s];
          if (ic >= 0) {
            add_upper(h_mat, p, ic, s_col, wsv);
          }
          for (int om : grp.main_offsets) {
            add_upper(h_mat, p, om + c, s_col, wsv);
          }
        }

        // Flush x num_dense.
        if (wxs != nullptr) {
          const double* row = wxs + static_cast<std::size_t>(base + s) * d_pad;
          for (int d = 0; d < n_num; ++d) {
            add_upper(h_mat, p, s_col, plan.num_dense_cidx[static_cast<std::size_t>(d)], row[d]);
          }
        }
      }

      // Flush (g:s1) x (g:s2) for s1 <= s2 (diagonal in lv).
      for (int s1 = 0; s1 < ns; ++s1) {
        const ScaleEntry& se1 = grp.scales[static_cast<std::size_t>(s1)];
        const int c1 = se1.col_of(c);
        for (int s2 = s1; s2 < ns; ++s2) {
          const ScaleEntry& se2 = grp.scales[static_cast<std::size_t>(s2)];
          const int c2 = se2.col_of(c);
          if (wxs != nullptr && se2.dense_idx >= 0) {
            const double val = wxs[static_cast<std::size_t>(base + s1) * d_pad + se2.dense_idx];
            add_upper(h_mat, p, c1, c2, val);
          } else if (wxs != nullptr && se1.dense_idx >= 0) {
            const double val = wxs[static_cast<std::size_t>(base + s2) * d_pad + se1.dense_idx];
            add_upper(h_mat, p, c1, c2, val);
          }
        }
      }
      for (const auto& ep : st.extra_ss_pairs) {
        const int c1 = grp.scales[static_cast<std::size_t>(ep.s1)].col_of(c);
        const int c2 = grp.scales[static_cast<std::size_t>(ep.s2)].col_of(c);
        add_upper(h_mat, p, c1, c2, tables[ep.offset + lv]);
      }
    }
  }

  // 4. Flush CatCrossCatCat tables (g_main x cc, plus marginals g_main x ga_main & g_main x gb_main).
  for (const auto& xp : plan.cat_cross_cc) {
    const FactorGroup& grp = plan.groups[static_cast<std::size_t>(xp.g)];
    const CatCatTablePlan& tp = plan.cc_tables[static_cast<std::size_t>(xp.cc_idx)];
    const FactorGroup& ga = plan.groups[static_cast<std::size_t>(tp.ga)];
    const FactorGroup& gb = plan.groups[static_cast<std::size_t>(tp.gb)];
    const int na = tp.n_levels_a;
    const int nb = tp.n_levels_b;
    const int n_cells = xp.n_cells_cc;
    const double* wt = tables + xp.w_offset;

    for (int lg = 0; lg < grp.n_levels; ++lg) {
      const int ig = onehot_col(lg + 1, grp.ref_level);
      if (ig < 0) {
        continue;
      }
      const double* slice = wt + static_cast<std::size_t>(lg) * n_cells;

      // g_main x cc
      for (int lb = 0; lb < nb; ++lb) {
        const int ib = onehot_col(lb + 1, gb.ref_level);
        if (ib < 0) {
          continue;
        }
        for (int la = 0; la < na; ++la) {
          const int ia = onehot_col(la + 1, ga.ref_level);
          if (ia < 0) {
            continue;
          }
          const double val = slice[lb * na + la];
          for (int og : grp.main_offsets) {
            for (int cc_off : tp.cc_offsets) {
              add_upper(h_mat, p, og + ig, cc_off + ib * tp.wa + ia, val);
            }
          }
        }
      }

      // Marginal g_main x ga_main (sum over ALL lb including ref_b).
      if (xp.covers_g_ga) {
        for (int la = 0; la < na; ++la) {
          const int ia = onehot_col(la + 1, ga.ref_level);
          if (ia < 0) {
            continue;
          }
          double sum = 0.0;
          for (int lb = 0; lb < nb; ++lb) {
            sum += slice[lb * na + la];
          }
          for (int og : grp.main_offsets) {
            for (int oa : ga.main_offsets) {
              add_upper(h_mat, p, og + ig, oa + ia, sum);
            }
          }
        }
      }

      // Marginal g_main x gb_main (sum over ALL la including ref_a).
      if (xp.covers_g_gb) {
        for (int lb = 0; lb < nb; ++lb) {
          const int ib = onehot_col(lb + 1, gb.ref_level);
          if (ib < 0) {
            continue;
          }
          double sum = 0.0;
          for (int la = 0; la < na; ++la) {
            sum += slice[lb * na + la];
          }
          for (int og : grp.main_offsets) {
            for (int ob : gb.main_offsets) {
              add_upper(h_mat, p, og + ig, ob + ib, sum);
            }
          }
        }
      }
    }
  }

  // 5. Flush MainCross tables.
  for (const auto& mc : plan.main_crosses) {
    if (!mc.use_table) {
      continue;
    }
    const FactorGroup& g1 = plan.groups[static_cast<std::size_t>(mc.g1)];
    const FactorGroup& g2 = plan.groups[static_cast<std::size_t>(mc.g2)];
    const int n2 = g2.n_levels;
    const double* wt = tables + mc.w_offset;
    for (int l1 = 0; l1 < g1.n_levels; ++l1) {
      const int i1 = onehot_col(l1 + 1, g1.ref_level);
      if (i1 < 0) {
        continue;
      }
      for (int l2 = 0; l2 < n2; ++l2) {
        const int i2 = onehot_col(l2 + 1, g2.ref_level);
        if (i2 < 0) {
          continue;
        }
        const double val = wt[l1 * n2 + l2];
        for (int o1 : g1.main_offsets) {
          for (int o2 : g2.main_offsets) {
            add_upper(h_mat, p, o1 + i1, o2 + i2, val);
          }
        }
      }
    }
  }

  // 6. Flush MainCrossScales tables.
  for (const auto& mcs : plan.main_cross_scales) {
    if (!mcs.use_table) {
      continue;
    }
    const FactorGroup& gm = plan.groups[static_cast<std::size_t>(mcs.g_main)];
    const FactorGroup& gs = plan.groups[static_cast<std::size_t>(mcs.g_sc)];
    const int ns_lv = gs.n_levels;
    const int n_sc = static_cast<int>(mcs.scale_indices.size());
    const double* wt = tables + mcs.w_offset;
    for (int lm = 0; lm < gm.n_levels; ++lm) {
      const int im = onehot_col(lm + 1, gm.ref_level);
      if (im < 0) {
        continue;
      }
      for (int ls = 0; ls < ns_lv; ++ls) {
        const int is = onehot_col(ls + 1, gs.ref_level);
        if (is < 0) {
          continue;
        }
        const double* row = wt + static_cast<std::size_t>(lm * ns_lv + ls) * n_sc;
        for (int k = 0; k < n_sc; ++k) {
          const ScaleEntry& se =
              gs.scales[static_cast<std::size_t>(mcs.scale_indices[static_cast<std::size_t>(k)])];
          const int sc_col = se.col_of(is);
          const double val = row[k];
          for (int om : gm.main_offsets) {
            add_upper(h_mat, p, om + im, sc_col, val);
          }
        }
      }
    }
  }

  // 7. Flush ScalesCrossScales tables.
  for (const auto& scs : plan.scales_cross_scales) {
    if (!scs.use_table) {
      continue;
    }
    const FactorGroup& g1 = plan.groups[static_cast<std::size_t>(scs.g1)];
    const FactorGroup& g2 = plan.groups[static_cast<std::size_t>(scs.g2)];
    const int n2 = g2.n_levels;
    const int n_pr = static_cast<int>(scs.pairs.size());
    const double* wt = tables + scs.w_offset;
    for (int l1 = 0; l1 < g1.n_levels; ++l1) {
      const int i1 = onehot_col(l1 + 1, g1.ref_level);
      if (i1 < 0) {
        continue;
      }
      for (int l2 = 0; l2 < n2; ++l2) {
        const int i2 = onehot_col(l2 + 1, g2.ref_level);
        if (i2 < 0) {
          continue;
        }
        const double* row = wt + static_cast<std::size_t>(l1 * n2 + l2) * n_pr;
        for (int k = 0; k < n_pr; ++k) {
          const auto& pr = scs.pairs[static_cast<std::size_t>(k)];
          add_upper(h_mat, p, g1.scales[static_cast<std::size_t>(pr.first)].col_of(i1),
                    g2.scales[static_cast<std::size_t>(pr.second)].col_of(i2), row[k]);
        }
      }
    }
  }
}

}  // namespace detail
}  // namespace glm
}  // namespace smkov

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

#endif  // SMKOV_GLM_FACTOR_GRAM_H
