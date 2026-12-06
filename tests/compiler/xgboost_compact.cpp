#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "smkov/plugin.h"
#include "smkov/gpu/detail/xgboost_opencl.h"
#include "smkov/xgboost_forest.h"

namespace xgb = smkov::xgboost;
namespace gpu = smkov::gpu::detail;

namespace {

bool approx_equal(double got, double ref, double tol) {
  if (std::isnan(ref)) {
    return std::isnan(got);
  }
  if (std::isnan(got)) {
    return false;
  }
  if (ref == 0.0 && got == 0.0) {
    return std::signbit(got) == std::signbit(ref);
  }
  return std::fabs(got - ref) <= tol * std::max(1.0, std::fabs(ref));
}

xgb::BuiltForest make_depth2_forest(double thr_root, double thr_left, double thr_right, double l0,
                                    double l1, double l2, double l3, bool log_link) {
  // 7-node full binary tree (depth 2):
  //   0: split on t (miss left) -> 1, 2
  //   1: split on d (miss left) -> 3, 4
  //   2: split on d (miss right) -> 5, 6
  //   3..6: leaves
  const double left[] = {1, 3, 5, -1, -1, -1, -1};
  const double right[] = {2, 4, 6, -1, -1, -1, -1};
  const double feat[] = {0, 1, 1, 0, 0, 0, 0};
  const double def_left[] = {1, 1, 0, 0, 0, 0, 0};
  const double val[] = {thr_root, thr_left, thr_right, l0, l1, l2, l3};
  const std::vector<xgb::Tree> trees{{left, right, feat, def_left, val, 7, 0}};
  return xgb::build_forest(trees, {"t", "d"}, 0.5, log_link, "depth2");
}

int test_inplace_aba() {
  const auto forest_a = make_depth2_forest(2.0, 1.0, 3.0, 0.1, 0.2, 0.3, 0.4, true);
  const auto forest_b = make_depth2_forest(2.5, 1.5, 3.5, 1.1, 1.2, 1.3, 1.4, true);
  if (forest_a.params.size() != forest_b.params.size()) {
    std::fprintf(stderr, "ABA fixture size mismatch: %zu vs %zu\n", forest_a.params.size(),
                 forest_b.params.size());
    return 1;
  }

  std::vector<double> par = forest_a.params;
  const double* original_addr = par.data();

  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  const double d_grid[] = {-0.0, 0.0, 0.5, 1.25, 2.0, 3.25, 4.0, nan_val};
  constexpr int kN = 8;
  const double t_vals[] = {1.0, 2.25, 3.0, nan_val};
  const double dummy = 0.0;
  double out[kN];

  // Populate thread_local compact cache with forest A at `par.data()`.
  const xgb::Evaluator eval_a(forest_a.params.data());
  for (double t : t_vals) {
    xgb::forest_row(t, d_grid, kN, &dummy, par.data(), out);
    for (int i = 0; i < kN; ++i) {
      smkov::detail::XgbCoordinate<false> tc(t);
      smkov::detail::XgbCoordinate<false> dc(d_grid[i]);
      const double ref = eval_a.predict(tc, dc, &dummy);
      if (!approx_equal(out[i], ref, 1e-12)) {
        std::fprintf(stderr, "forest A mismatch at t=%g d[%d]=%g: got %.17g ref %.17g\n", t, i,
                     d_grid[i], out[i], ref);
        return 1;
      }
    }
  }

  // Overwrite `par` in place with forest B (same address, same shape/base/log_link).
  std::memcpy(par.data(), forest_b.params.data(), par.size() * sizeof(double));
  if (par.data() != original_addr) {
    std::fprintf(stderr, "ABA fixture buffer address changed unexpectedly\n");
    return 1;
  }

  const xgb::Evaluator eval_b(forest_b.params.data());
  for (double t : t_vals) {
    xgb::forest_row(t, d_grid, kN, &dummy, par.data(), out);
    for (int i = 0; i < kN; ++i) {
      smkov::detail::XgbCoordinate<false> tc(t);
      smkov::detail::XgbCoordinate<false> dc(d_grid[i]);
      const double ref = eval_b.predict(tc, dc, &dummy);
      if (!approx_equal(out[i], ref, 1e-12)) {
        std::fprintf(stderr, "ABA stale cache at t=%g d[%d]=%g: got %.17g ref %.17g\n", t, i,
                     d_grid[i], out[i], ref);
        return 1;
      }
    }
  }
  return 0;
}

int test_negative_zero_identity() {
  // Identity link with -0.0 base and -0.0 leaf must preserve exact sign/value.
  const double leaf[] = {-1};
  const double feat[] = {0};
  const double val_a[] = {-0.0};
  const double val_b[] = {0.25};
  const std::vector<xgb::Tree> ta{{leaf, leaf, feat, feat, val_a, 1, 0}};
  const std::vector<xgb::Tree> tb{{leaf, leaf, feat, feat, val_b, 1, 0}};
  const auto fa = xgb::build_forest(ta, {"d"}, -0.0, false, "negzero_a");
  const auto fb = xgb::build_forest(tb, {"d"}, -0.0, false, "negzero_b");
  std::vector<double> par = fa.params;
  const double d_grid[] = {0.0, 1.0};
  const double dummy = 0.0;
  double out[2];
  xgb::forest_row(0.0, d_grid, 2, &dummy, par.data(), out);
  if (out[0] != 0.0 || !std::signbit(out[0])) {
    std::fprintf(stderr, "expected -0.0, got %g (signbit=%d)\n", out[0],
                 static_cast<int>(std::signbit(out[0])));
    return 1;
  }
  std::memcpy(par.data(), fb.params.data(), par.size() * sizeof(double));
  xgb::forest_row(0.0, d_grid, 2, &dummy, par.data(), out);
  if (out[0] != 0.25 || out[1] != 0.25) {
    std::fprintf(stderr, "expected 0.25 after overwrite, got %g, %g\n", out[0], out[1]);
    return 1;
  }
  return 0;
}

int test_compact_opencl_parity() {
  // Forest with covariate (x), time (t, miss left and miss right), and duration (d, miss left and
  // miss right) splits across 2 trees.
  const double left0[] = {1, 3, 5, -1, -1, -1, -1};
  const double right0[] = {2, 4, 6, -1, -1, -1, -1};
  const double feat0[] = {0, 1, 2, 0, 0, 0, 0};  // x, t, d
  const double def0[] = {1, 1, 0, 0, 0, 0, 0};
  const double val0[] = {10.0, 2.0, 1.5, -0.2, 0.3, 0.5, -0.1};

  const double left1[] = {1, 3, -1, -1, -1};
  const double right1[] = {2, 4, -1, -1, -1};
  const double feat1[] = {1, 2, 0, 0, 0};  // t (miss right), d (miss left)
  const double def1[] = {0, 1, 0, 0, 0};
  const double val1[] = {4.0, 0.75, 0.4, -0.3, 0.8};

  const std::vector<xgb::Tree> trees{{left0, right0, feat0, def0, val0, 7, 0},
                                     {left1, right1, feat1, def1, val1, 5, 0}};
  const auto model = xgb::build_forest(trees, {"x", "t", "d"}, 0.5, true, "parity");
  const auto& cf = xgb::detail::get_compact_forest(model.params.data());

  std::vector<int> gpu_sized;
  std::vector<int> gpu_bfs;
  gpu::pack_xgboost_forest_ints(model.params.data(), model.params.size(), gpu_sized);
  gpu::pack_xgboost_forest_ints(model.params.data(), 0u, gpu_bfs);
  if (gpu_sized != gpu_bfs) {
    std::fprintf(stderr, "pack_xgboost_forest_ints differs between sized and BFS paths\n");
    return 1;
  }

  const std::size_t n_trees = static_cast<std::size_t>(gpu_sized[0]);
  const std::size_t n_nodes = static_cast<std::size_t>(gpu_sized[3]);
  if (n_trees != cf.trees || n_nodes != cf.nodes.size()) {
    std::fprintf(stderr, "compact vs GPU header mismatch: trees %zu vs %zu, nodes %zu vs %zu\n",
                 cf.trees, n_trees, cf.nodes.size(), n_nodes);
    return 1;
  }
  for (std::size_t t = 0; t < n_trees; ++t) {
    if (cf.roots[t] != gpu_sized[4u + t]) {
      std::fprintf(stderr, "root[%zu] mismatch: cpu %d vs gpu %d\n", t, cf.roots[t],
                   gpu_sized[4u + t]);
      return 1;
    }
  }
  const std::size_t node_off = 4u + n_trees;
  for (std::size_t i = 0; i < n_nodes; ++i) {
    const auto& cn = cf.nodes[i];
    std::int32_t cpu_val_bits = 0;
    std::memcpy(&cpu_val_bits, &cn.val, sizeof(cpu_val_bits));
    const int g_code = gpu_sized[node_off + 4u * i + 0u];
    const int g_left = gpu_sized[node_off + 4u * i + 1u];
    const int g_right = gpu_sized[node_off + 4u * i + 2u];
    const int g_val_bits = gpu_sized[node_off + 4u * i + 3u];
    if (cn.code != g_code || cn.left != g_left || cn.right != g_right ||
        cpu_val_bits != g_val_bits) {
      std::fprintf(stderr,
                   "node[%zu] mismatch: cpu (%d,%d,%d,0x%08x) vs gpu (%d,%d,%d,0x%08x)\n", i,
                   cn.code, cn.left, cn.right, static_cast<unsigned>(cpu_val_bits), g_code, g_left,
                   g_right, static_cast<unsigned>(g_val_bits));
      return 1;
    }
  }
  return 0;
}

}  // namespace

int main() {
  if (test_inplace_aba() != 0)
    return 1;
  if (test_negative_zero_identity() != 0)
    return 1;
  if (test_compact_opencl_parity() != 0)
    return 1;
  return 0;
}
