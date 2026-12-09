// OpenCL C 1.2 helper for inline evaluation of packed smkov::xgboost forests
// (strict parity with smkov::xgboost::forest_row).

#ifndef SMKOV_GPU_DETAIL_XGBOOST_OPENCL_H
#define SMKOV_GPU_DETAIL_XGBOOST_OPENCL_H

#include <smkov/xgboost/codegen.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace smkov {
namespace gpu {
namespace detail {

struct XgboostFnRegistry {
  std::mutex mu;
  std::unordered_set<std::uintptr_t> fns;
};

inline XgboostFnRegistry& xgboost_fn_registry() {
  static XgboostFnRegistry reg;
  return reg;
}

inline void register_xgboost_fn(smkov::sm_row_fn fn) {
  if (fn == nullptr || fn == &smkov::xgboost::forest_row)
    return;
  XgboostFnRegistry& reg = xgboost_fn_registry();
  std::lock_guard<std::mutex> lock(reg.mu);
  reg.fns.insert(reinterpret_cast<std::uintptr_t>(fn));
}

inline bool is_xgboost_forest_fn(smkov::sm_row_fn fn) {
  if (fn == nullptr)
    return false;
  if (fn == &smkov::xgboost::forest_row)
    return true;
  XgboostFnRegistry& reg = xgboost_fn_registry();
  std::lock_guard<std::mutex> lock(reg.mu);
  return reg.fns.find(reinterpret_cast<std::uintptr_t>(fn)) != reg.fns.end();
}

inline bool valid_xgboost_par(const double* par) {
  if (par == nullptr)
    return false;
  for (std::size_t i = 0; i < smkov::xgboost::kParHeaderLen; ++i) {
    if (!std::isfinite(par[i]))
      return false;
  }
  return par[0] >= 0.0 && par[3] >= 0.0;
}

inline std::size_t xgboost_node_count(const double* par, std::size_t par_len = 0u) {
  if (!valid_xgboost_par(par))
    return 0u;
  return smkov::xgboost::detail::count_forest_nodes(par, par_len);
}

inline std::size_t xgboost_par_extent(const double* par, std::size_t par_len = 0u) {
  if (!valid_xgboost_par(par))
    return 1u;
  const std::size_t trees = static_cast<std::size_t>(par[0]);
  const std::size_t jumps = static_cast<std::size_t>(par[3]);
  const std::size_t n_nodes = xgboost_node_count(par, par_len);
  return smkov::xgboost::kParHeaderLen + trees + jumps + 6u * n_nodes;
}

// Pack a 48B/node double XGBoost forest buffer into compact 16B/node int32 words
// (4 ints/node: feat_code, left, right, float32 bits) with precomputed float32
// intercept. Eliminates FP64 instructions and shrinks GPU cache footprint 3x.
inline std::size_t pack_xgboost_forest_ints(const double* par, std::size_t par_len,
                                            std::vector<int>& dst) {
  const std::size_t off = dst.size();
  const int n_trees = static_cast<int>(par[0]);
  const int log_link = (par[2] != 0.0) ? 1 : 0;
  const float base_f = smkov::detail::xgb_float(par[1]);
  const float intercept_f = log_link ? std::log(base_f) : base_f;
  const int n_jumps = static_cast<int>(par[3]);
  const std::size_t n_nodes = xgboost_node_count(par, par_len);
  const double* roots = par + smkov::xgboost::kParHeaderLen;
  const double* nodes =
      roots + static_cast<std::size_t>(n_trees) + static_cast<std::size_t>(n_jumps);

  auto f32_to_i32 = [](float v) -> int {
    std::int32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return static_cast<int>(bits);
  };

  dst.reserve(dst.size() + 4u + static_cast<std::size_t>(n_trees) + 4u * n_nodes);
  dst.push_back(n_trees);
  dst.push_back(log_link);
  dst.push_back(f32_to_i32(intercept_f));
  dst.push_back(static_cast<int>(n_nodes));
  for (int t = 0; t < n_trees; ++t) {
    dst.push_back(static_cast<int>(roots[t]));
  }
  for (std::size_t i = 0; i < n_nodes; ++i) {
    const double* nd = nodes + i * 6u;
    const int feat = static_cast<int>(nd[0]);
    const int left = static_cast<int>(nd[1]);
    const int right = static_cast<int>(nd[2]);
    const int miss = static_cast<int>(nd[3]);
    const float val = static_cast<float>(nd[4]);
    const int jslot = static_cast<int>(nd[5]);
    const int code =
        static_cast<int>(smkov::xgboost::detail::encode_compact_node_code(feat, left, miss, jslot));
    dst.push_back(code);
    dst.push_back(left);
    dst.push_back(right);
    dst.push_back(f32_to_i32(val));
  }
  return off;
}

inline std::string xgboost_opencl_constants() {
  char fmax_buf[64];
  char flim_buf[64];
  std::snprintf(fmax_buf, sizeof(fmax_buf), "%.17g", smkov::detail::kXgbFloatMax);
  std::snprintf(flim_buf, sizeof(flim_buf), "%.17g", smkov::detail::kXgbOverflowLimit);
  return "#define SM_XGB_CODE_LEAF (" + std::to_string(smkov::xgboost::detail::kCodeLeaf) + ")\n" +
         "#define SM_XGB_CODE_TIME_MISS_LEFT (" +
         std::to_string(smkov::xgboost::detail::kCodeTimeMissLeft) + ")\n" +
         "#define SM_XGB_CODE_TIME_MISS_RIGHT (" +
         std::to_string(smkov::xgboost::detail::kCodeTimeMissRight) + ")\n" +
         "#define SM_XGB_CODE_DUR_MISS_LEFT (" +
         std::to_string(smkov::xgboost::detail::kCodeDurMissLeft) + ")\n" +
         "#define SM_XGB_CODE_DUR_MISS_RIGHT (" +
         std::to_string(smkov::xgboost::detail::kCodeDurMissRight) + ")\n" +
         "#define SM_XGB_FLOAT_MAX (" + std::string(fmax_buf) + ")\n" +
         "#define SM_XGB_OVERFLOW_LIMIT (" + std::string(flim_buf) + ")\n";
}

inline const char* kXgboostOpenclHelpers = R"CL(
static float sm_xgb_float_cl(sm_real value) {
#ifdef SM_REAL_IS_F32
  return (float)value;
#else
  const double v = (double)value;
  const double mx = SM_XGB_FLOAT_MAX;
  const double lim = SM_XGB_OVERFLOW_LIMIT;
  if (v >= lim) return (float)INFINITY;
  if (v <= -lim) return (float)(-INFINITY);
  if (v > mx) return (float)mx;
  if (v < -mx) return (float)(-mx);
  return (float)v;
#endif
}

static sm_real sm_xgb_eval_cl(sm_real t, sm_real d, __global const int* x_soa,
                              size_t b_idx, __global const int* par_i) {
  const int n_trees = par_i[0];
  const int log_link = par_i[1];
  float margin = as_float(par_i[2]);
  const size_t x_stride = (size_t)x_soa[0];
  __global const int* x_data = x_soa + 1;
  __global const int* roots = par_i + 4;
  __global const int* nodes = roots + (size_t)n_trees;
  const float tf = sm_xgb_float_cl(t);
  const float df = sm_xgb_float_cl(d);
  const int t_nan = isnan(tf);
  const int d_nan = isnan(df);
  for (int tree = 0; tree < n_trees; ++tree) {
    size_t idx = (size_t)roots[tree];
    for (;;) {
      __global const int* node = nodes + idx * 4UL;
      const int code = node[0];
      if (code == SM_XGB_CODE_LEAF) {
        margin += as_float(node[3]);
        break;
      }
      if (code >= 0) {
        idx = (size_t)x_data[(size_t)code * x_stride + b_idx];
      } else {
        const float thr = as_float(node[3]);
        const int is_t =
            (code == SM_XGB_CODE_TIME_MISS_LEFT || code == SM_XGB_CODE_TIME_MISS_RIGHT);
        const int miss_left =
            (code == SM_XGB_CODE_TIME_MISS_LEFT || code == SM_XGB_CODE_DUR_MISS_LEFT);
        const int is_nan = is_t ? t_nan : d_nan;
        const float val = is_t ? tf : df;
        const int go_left = is_nan ? miss_left : (val < thr);
        idx = (size_t)node[go_left ? 1 : 2];
      }
    }
  }
  return log_link ? exp((sm_real)margin) : (sm_real)margin;
}
)CL";

}  // namespace detail
}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_DETAIL_XGBOOST_OPENCL_H
