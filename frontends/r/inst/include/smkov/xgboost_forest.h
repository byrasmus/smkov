// smkov XGBoost forests: validate, pack and evaluate saved boosters.
//
// A binding reads the JSON of a single-output numeric gbtree booster in its
// own language and hands each tree's arrays to pack(). pack() checks the tree
// graph, removes splits whose children are equal and interns identical
// subtrees, so a forest is a DAG of distinct nodes. forest() turns the DAG
// into the parameter block the row functions read, with a jump slot for every
// subtree that splits on individual data only: such a subtree is followed
// once per individual (prepare_paths()) rather than at every grid point.
// forest_row() and forest_points() are row functions (smkov/plugin.h) of the
// parameter block. Precision rule: feature comparisons and leaf-weight margin
// summation run in IEEE-754 float32 (matching XGBoost's JSON tree storage),
// and the final log-link exp() promotes the float32 margin to IEEE-754 double
// so runtime CPU, specialized C++, and OpenCL FP64 evaluators agree to 1e-12.
// No language runtime is included.

#ifndef SMKOV_XGBOOST_FOREST_H
#define SMKOV_XGBOOST_FOREST_H

#include <smkov/xgboost/detail/xgboost_forest_pack.h>

#include "xgboost/detail/xgboost_compact.h"
#include "xgboost/detail/xgboost_source.h"

namespace smkov {
namespace xgboost {

// Evaluates a parameter block made by forest().
class Evaluator {
  static constexpr int kNodeSize = 6;
  const std::size_t trees_;
  const bool log_link_;
  const float intercept_;
  const std::size_t jumps_;
  const double* roots_;
  const double* starts_;
  const double* nodes_;

  const double* node_at(double index) const {
    return nodes_ + kNodeSize * static_cast<std::size_t>(index);
  }

  static double next_node(const double* node, double value) {
    const float feature = smkov::detail::xgb_float(value);
    if (std::isnan(feature))
      return node[3];
    return node[feature < static_cast<float>(node[4]) ? 1 : 2];
  }

  template <class Time, class Duration>
  float leaf(const double* node, Time& t, Duration& d, const double* x) const {
    int feature = static_cast<int>(node[0]);
    while (feature != kLeaf) {
      // Every covariate subtree reached from a root or a dynamic split has
      // a precomputed jump to its next dynamic split or leaf.
      if (feature >= 0) {
        node = node_at(x[static_cast<std::size_t>(node[5])]);
      } else {
        const float threshold = static_cast<float>(node[4]);
        const bool missing_left = node[3] == node[1];
        const bool left =
            feature == kTime ? t.left(threshold, missing_left) : d.left(threshold, missing_left);
        node = node_at(node[left ? 1 : 2]);
      }
      feature = static_cast<int>(node[0]);
    }
    return static_cast<float>(node[4]);
  }

  const double* advance_x(const double* node, const double* x) const {
    while (static_cast<int>(node[0]) >= 0) {
      node = node_at(x[static_cast<std::size_t>(node[5])]);
    }
    return node;
  }

  // Follow covariate jumps and time splits (constant across a duration row).
  const double* advance_xt(const double* node, float tf, bool t_nan, const double* x) const {
    int feature = static_cast<int>(node[0]);
    while (feature != kLeaf && feature != kDuration) {
      if (feature >= 0) {
        node = node_at(x[static_cast<std::size_t>(node[5])]);
      } else {
        const float threshold = static_cast<float>(node[4]);
        const bool left = t_nan ? (node[3] == node[1]) : (tf < threshold);
        node = node_at(node[left ? 1 : 2]);
      }
      feature = static_cast<int>(node[0]);
    }
    return node;
  }

  // leaf() from a duration split node, with [lo, hi) the durations that
  // follow the same duration branches (time is held fixed).
  float leaf_d(const double* node, float tf, float df, const double* x, float& lo,
               float& hi) const {
    smkov::detail::XgbCoordinate<false> t(tf);
    smkov::detail::XgbCoordinate<true> d(df);
    const float value = leaf(node, t, d, x);
    lo = d.low;
    hi = d.high;
    return value;
  }

  // leaf() with [t_lo, t_hi) and [d_lo, d_hi), the times and durations that
  // follow the same branches.
  float leaf_td(const double* node, float tf, float df, const double* x, float& t_lo, float& t_hi,
                float& d_lo, float& d_hi) const {
    smkov::detail::XgbCoordinate<true> t(tf);
    smkov::detail::XgbCoordinate<true> d(df);
    const float value = leaf(node, t, d, x);
    t_lo = t.low;
    t_hi = t.high;
    d_lo = d.low;
    d_hi = d.high;
    return value;
  }

  static inline bool interval_contains(float v, bool v_nan, float lo, float hi, bool cached_nan) {
    constexpr float kInf = std::numeric_limits<float>::infinity();
    if (cached_nan)
      return v_nan;
    if (v_nan)
      return false;
    return lo <= v && (v < hi || hi == kInf);
  }

  template <class Active, class Node>
  static inline void remember_tree(Active* rows, std::size_t& count, float& prefix,
                                   const Node* root, bool fixed, float value) {
    // Float32 addition is order-sensitive. Only a fixed prefix can be folded
    // before visiting duration-dependent trees.
    if (fixed && count == 0) {
      prefix += value;
      return;
    }
    auto& tree = rows[count++];
    tree.root = fixed ? nullptr : root;
    tree.val = value;
  }

 public:
  explicit Evaluator(const double* par)
      : trees_(static_cast<std::size_t>(par[0])),
        log_link_(par[2] != 0),
        intercept_(log_link_ ? std::log(smkov::detail::xgb_float(par[1]))
                             : smkov::detail::xgb_float(par[1])),
        jumps_(static_cast<std::size_t>(par[3])),
        roots_(par + kParHeaderLen),
        starts_(roots_ + trees_),
        nodes_(starts_ + jumps_) {}

  std::size_t jump_count() const {
    return jumps_;
  }

  // The jump targets of one individual with data `data` (jump_count() values).
  void prepare(const double* data, double* out) const {
    // The starts are ordered by node id, with children before their parents.
    for (std::size_t i = 0; i < jumps_; ++i) {
      const double* node = node_at(starts_[i]);
      double target;
      do {
        target = next_node(node, data[static_cast<int>(node[0])]);
        node = node_at(target);
        if (node[0] >= 0 && node[5] >= 0) {
          target = out[static_cast<std::size_t>(node[5])];
          break;
        }
      } while (node[0] >= 0);
      out[i] = target;
    }
  }

  template <class Time, class Duration>
  double predict(Time& t, Duration& d, const double* x) const {
    float margin = intercept_;
    for (std::size_t tree = 0; tree < trees_; ++tree) {
      margin += leaf(node_at(roots_[tree]), t, d, x);
    }
    return log_link_ ? smkov::math::exp(static_cast<double>(margin)) : static_cast<double>(margin);
  }

  // Row evaluation: hoist covariate and time splits once per row, fold the
  // fixed prefix in tree order, and maintain per-tree duration
  // intervals using compact 16B nodes so only crossed trees re-traverse.
  void predict_row(double t, const double* d, int n, const double* x, double* out) const {
    if (n <= 0)
      return;
    const detail::CompactForest& cf = detail::get_compact_forest(roots_ - kParHeaderLen);
    const detail::CompactNode* cnodes = cf.nodes.data();
    const std::int32_t* croots = cf.roots.data();
    const std::size_t n_trees = cf.trees;
    const float tf = smkov::detail::xgb_float(t);
    const bool t_nan = std::isnan(tf);
    if (n == 1) {
      const float df = smkov::detail::xgb_float(d[0]);
      float margin = cf.intercept;
      for (std::size_t tree = 0; tree < n_trees; ++tree) {
        const detail::CompactNode* node =
            detail::compact_advance_xt(cnodes, croots[tree], tf, t_nan, x);
        if (node->code == kLeaf) {
          margin += node->val;
        } else {
          float lo;
          float hi;
          margin += detail::compact_leaf_d(cnodes, node, tf, df, x, lo, hi);
        }
      }
      out[0] =
          cf.log_link ? smkov::math::exp(static_cast<double>(margin)) : static_cast<double>(margin);
      return;
    }

    struct ActiveD {
      const detail::CompactNode* root;
      float val;
      float lo;
      float hi;
      bool is_nan;
    };
    constexpr std::size_t kStackCap = 256;
    ActiveD stack_buf[kStackCap];
    std::vector<ActiveD> heap_buf;
    ActiveD* active = stack_buf;
    if (n_trees > kStackCap) {
      heap_buf.resize(n_trees);
      active = heap_buf.data();
    }

    float base_margin = cf.intercept;
    std::size_t n_active = 0;
    for (std::size_t tree = 0; tree < n_trees; ++tree) {
      const detail::CompactNode* node =
          detail::compact_advance_xt(cnodes, croots[tree], tf, t_nan, x);
      remember_tree(active, n_active, base_margin, node, node->code == kLeaf, node->val);
    }

    if (n_active == 0) {
      const double v = cf.log_link ? smkov::math::exp(static_cast<double>(base_margin))
                                   : static_cast<double>(base_margin);
      std::fill_n(out, n, v);
      return;
    }

    constexpr float kInf = std::numeric_limits<float>::infinity();
    float df = smkov::detail::xgb_float(d[0]);
    bool d_nan = std::isnan(df);
    float g_lo = -kInf;
    float g_hi = kInf;
    bool g_nan = d_nan;
    float margin = base_margin;
    for (std::size_t i = 0; i < n_active; ++i) {
      ActiveD& a = active[i];
      if (a.root == nullptr) {
        margin += a.val;
        continue;
      }
      a.val = detail::compact_leaf_d(cnodes, a.root, tf, df, x, a.lo, a.hi);
      a.is_nan = d_nan;
      if (!d_nan) {
        if (a.lo > g_lo)
          g_lo = a.lo;
        if (a.hi < g_hi)
          g_hi = a.hi;
      }
      margin += a.val;
    }
    double cur_out =
        cf.log_link ? smkov::math::exp(static_cast<double>(margin)) : static_cast<double>(margin);
    out[0] = cur_out;

    for (int k = 1; k < n; ++k) {
      df = smkov::detail::xgb_float(d[k]);
      d_nan = std::isnan(df);
      if (interval_contains(df, d_nan, g_lo, g_hi, g_nan)) {
        out[k] = cur_out;
        continue;
      }
      g_lo = -kInf;
      g_hi = kInf;
      g_nan = d_nan;
      margin = base_margin;
      for (std::size_t i = 0; i < n_active; ++i) {
        ActiveD& a = active[i];
        if (a.root == nullptr) {
          margin += a.val;
          continue;
        }
        if (!interval_contains(df, d_nan, a.lo, a.hi, a.is_nan)) {
          a.val = detail::compact_leaf_d(cnodes, a.root, tf, df, x, a.lo, a.hi);
          a.is_nan = d_nan;
        }
        if (!d_nan) {
          if (a.lo > g_lo)
            g_lo = a.lo;
          if (a.hi < g_hi)
            g_hi = a.hi;
        }
        margin += a.val;
      }
      cur_out =
          cf.log_link ? smkov::math::exp(static_cast<double>(margin)) : static_cast<double>(margin);
      out[k] = cur_out;
    }
  }

  // Point-list evaluation (along initial point masses): hoist covariate jumps
  // once, fold the fixed prefix in tree order, and maintain per-tree
  // (t, d) validity boxes.
  void predict_points(const double* t, const double* d, int n, const double* x, double* out) const {
    if (n <= 0)
      return;
    struct ActiveTD {
      const double* root;
      float val;
      float t_lo;
      float t_hi;
      float d_lo;
      float d_hi;
      bool t_nan;
      bool d_nan;
    };
    constexpr std::size_t kStackCap = 256;
    ActiveTD stack_buf[kStackCap];
    std::vector<ActiveTD> heap_buf;
    ActiveTD* active = stack_buf;
    if (trees_ > kStackCap) {
      heap_buf.resize(trees_);
      active = heap_buf.data();
    }

    float base_margin = intercept_;
    std::size_t n_active = 0;
    for (std::size_t tree = 0; tree < trees_; ++tree) {
      const double* node = advance_x(node_at(roots_[tree]), x);
      remember_tree(active, n_active, base_margin, node, static_cast<int>(node[0]) == kLeaf,
                    static_cast<float>(node[4]));
    }

    if (n_active == 0) {
      const double v = log_link_ ? smkov::math::exp(static_cast<double>(base_margin))
                                 : static_cast<double>(base_margin);
      std::fill_n(out, n, v);
      return;
    }

    constexpr float kInf = std::numeric_limits<float>::infinity();
    float tf = smkov::detail::xgb_float(t[0]);
    float df = smkov::detail::xgb_float(d[0]);
    bool t_nan = std::isnan(tf);
    bool d_nan = std::isnan(df);
    float gt_lo = -kInf;
    float gt_hi = kInf;
    float gd_lo = -kInf;
    float gd_hi = kInf;
    bool gt_nan = t_nan;
    bool gd_nan = d_nan;
    float margin = base_margin;
    for (std::size_t i = 0; i < n_active; ++i) {
      ActiveTD& a = active[i];
      if (a.root == nullptr) {
        margin += a.val;
        continue;
      }
      a.val = leaf_td(a.root, tf, df, x, a.t_lo, a.t_hi, a.d_lo, a.d_hi);
      a.t_nan = t_nan;
      a.d_nan = d_nan;
      if (!t_nan) {
        if (a.t_lo > gt_lo)
          gt_lo = a.t_lo;
        if (a.t_hi < gt_hi)
          gt_hi = a.t_hi;
      }
      if (!d_nan) {
        if (a.d_lo > gd_lo)
          gd_lo = a.d_lo;
        if (a.d_hi < gd_hi)
          gd_hi = a.d_hi;
      }
      margin += a.val;
    }
    double cur_out =
        log_link_ ? smkov::math::exp(static_cast<double>(margin)) : static_cast<double>(margin);
    out[0] = cur_out;

    for (int k = 1; k < n; ++k) {
      tf = smkov::detail::xgb_float(t[k]);
      df = smkov::detail::xgb_float(d[k]);
      t_nan = std::isnan(tf);
      d_nan = std::isnan(df);
      if (interval_contains(tf, t_nan, gt_lo, gt_hi, gt_nan) &&
          interval_contains(df, d_nan, gd_lo, gd_hi, gd_nan)) {
        out[k] = cur_out;
        continue;
      }
      gt_lo = gd_lo = -kInf;
      gt_hi = gd_hi = kInf;
      gt_nan = t_nan;
      gd_nan = d_nan;
      margin = base_margin;
      for (std::size_t i = 0; i < n_active; ++i) {
        ActiveTD& a = active[i];
        if (a.root == nullptr) {
          margin += a.val;
          continue;
        }
        if (!interval_contains(tf, t_nan, a.t_lo, a.t_hi, a.t_nan) ||
            !interval_contains(df, d_nan, a.d_lo, a.d_hi, a.d_nan)) {
          a.val = leaf_td(a.root, tf, df, x, a.t_lo, a.t_hi, a.d_lo, a.d_hi);
          a.t_nan = t_nan;
          a.d_nan = d_nan;
        }
        if (!t_nan) {
          if (a.t_lo > gt_lo)
            gt_lo = a.t_lo;
          if (a.t_hi < gt_hi)
            gt_hi = a.t_hi;
        }
        if (!d_nan) {
          if (a.d_lo > gd_lo)
            gd_lo = a.d_lo;
          if (a.d_hi < gd_hi)
            gd_hi = a.d_hi;
        }
        margin += a.val;
      }
      cur_out =
          log_link_ ? smkov::math::exp(static_cast<double>(margin)) : static_cast<double>(margin);
      out[k] = cur_out;
    }
  }
};

// Row functions (smkov/plugin.h) of a parameter block `par`; x holds an
// individual's jump targets from prepare_paths().
inline void forest_row(double t, const double* d, int n, const double* x, const double* par,
                       double* out) {
  const Evaluator forest(par);
  forest.predict_row(t, d, n, x, out);
}

inline void forest_points(const double* t, const double* d, int n, const double* x,
                          const double* par, double* out) {
  const Evaluator forest(par);
  forest.predict_points(t, d, n, x, out);
}

// Validated output size (nb * jump_count()) for prepare_paths().
inline std::size_t paths_output_size(const double* par, std::size_t par_len, int nb) {
  if (par == nullptr || par_len < kParHeaderLen)
    fail("internal: invalid XGBoost parameter block");
  const Evaluator forest(par);
  const double cells = static_cast<double>(nb) * static_cast<double>(forest.jump_count());
  if (cells > kMaxPathsCells)
    fail("XGBoost paths need %.0f values; use a smaller `batch_size`.", cells);
  return cells > 0.0 ? static_cast<std::size_t>(cells) : 0u;
}

inline void prepare_paths(const double* par, const double* x, std::size_t x_len, int nb, int nx,
                          int threads, double* out) {
  const Evaluator forest(par);
  const std::size_t jumps = forest.jump_count();
  const double cells = static_cast<double>(nb) * jumps;
  if (cells > kMaxPathsCells)
    fail("XGBoost paths need %.0f values; use a smaller `batch_size`.", cells);
  if (nb < 1 || nx < 1 || x_len < static_cast<std::size_t>(nb) * nx)
    fail("internal: invalid XGBoost input block");
  threads = std::max(1, std::min(threads, nb));
  smkov::threading::for_static(threads, nb, [&](int, int b_beg, int b_end) {
    for (int b = b_beg; b < b_end; ++b) {
      forest.prepare(x + static_cast<std::size_t>(b) * nx,
                     out + static_cast<std::size_t>(b) * jumps);
    }
  });
}

}  // namespace xgboost
}  // namespace smkov

#endif  // SMKOV_XGBOOST_FOREST_H
