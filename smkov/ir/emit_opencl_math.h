// OpenCL C arithmetic helpers and float literals.

#ifndef SMKOV_GPU_DETAIL_IR_OPENCL_MATH_H
#define SMKOV_GPU_DETAIL_IR_OPENCL_MATH_H

#include <cmath>
#include <string>

#include <smkov/ir/ir.h>

namespace smkov {
namespace gpu {

namespace detail {

inline const char* kIrOpenclHelpers = R"CL(
static sm_eval sm_pmin(sm_eval a, sm_eval b) { return (isnan(a) || isnan(b)) ? (a + b) : fmin(a, b); }
static sm_eval sm_pmax(sm_eval a, sm_eval b) { return (isnan(a) || isnan(b)) ? (a + b) : fmax(a, b); }
static sm_eval sm_mod(sm_eval a, sm_eval b) {
  if (b == SM_EC(0.0) || isnan(a) || isnan(b) || isinf(a)) return SM_EC(0.0) / SM_EC(0.0);
  const sm_eval tmp = a - floor(a / b) * b;
  return tmp - floor(tmp / b) * b;
}
static sm_eval sm_idiv(sm_eval a, sm_eval b) {
  if (isnan(a) || isnan(b)) return SM_EC(0.0) / SM_EC(0.0);
  const sm_eval q = a / b;
  if (b == SM_EC(0.0) || isinf(q)) return q;
  const sm_eval tmp = a - floor(q) * b;
  return floor(q) + floor(tmp / b);
}
static sm_eval sm_pow_d(sm_eval a, sm_eval b) {
  if (b == SM_EC(0.0)) return SM_EC(1.0);
  if (b == SM_EC(1.0)) return a;
  if (b == SM_EC(2.0)) return a * a;
  if (b == SM_EC(3.0)) return a * a * a;
  if (b == SM_EC(-1.0)) return SM_EC(1.0) / a;
  if (b == SM_EC(-2.0)) return SM_EC(1.0) / (a * a);
  if (isfinite(b) && b == trunc(b) && fabs(b) <= SM_EC(2147483647.0)) {
    return pown(a, (int)b);
  }
  return pow(a, b);
}
// sm_lookup() and sm_interp() of smkov/fastmath.h, for a table in global memory
// and for one built in the kernel.
#define SM_TABLE_FUNCTIONS(suffix, table_type) \
static sm_eval sm_lookup_##suffix(sm_eval idx, table_type tab, int n) { \
  if (n < 1 || isnan(idx)) return SM_EC(0.0) / SM_EC(0.0); \
  return (sm_eval)tab[(int)clamp(idx, SM_EC(0.0), (sm_eval)(n - 1))]; \
} \
static sm_eval sm_interp_##suffix(sm_eval x, table_type tab, int n) { \
  if (n < 1 || isnan(x)) return SM_EC(0.0) / SM_EC(0.0); \
  if (x <= SM_EC(0.0)) return (sm_eval)tab[0]; \
  if (x >= (sm_eval)(n - 1)) return (sm_eval)tab[n - 1]; \
  const int i = (int)x; \
  const sm_eval t0 = (sm_eval)tab[i]; \
  return t0 + (x - (sm_eval)i) * ((sm_eval)tab[i + 1] - t0); \
}
SM_TABLE_FUNCTIONS(d, __global const sm_real*)
SM_TABLE_FUNCTIONS(p, const sm_eval*)
static sm_eval sm_stage_time_d(sm_eval idx, __global const sm_real* tab) {
  return sm_lookup_d(idx, tab + 1, (int)tab[0]);
}
static sm_eval sm_stage_scalar_d(sm_eval n_idx, sm_eval b_val, __global const sm_real* tab) {
  return sm_lookup_d(n_idx * (sm_eval)tab[1] + b_val * (sm_eval)tab[2], tab + 3, (int)tab[0]);
}
static sm_eval sm_stage_row_d(sm_eval n_idx, sm_eval k_idx, sm_eval b_val,
                              __global const sm_real* tab, __global const sm_real* dur_tab) {
  const int nk = (int)dur_tab[0];
  const sm_eval off = n_idx * (sm_eval)tab[1] + b_val * (sm_eval)tab[2];
  if (off >= SM_EC(0.0) && off <= (sm_eval)tab[0] - (sm_eval)nk) {
    return sm_lookup_d(k_idx, tab + 3 + (int)off, nk);
  }
  return SM_EC(0.0) / SM_EC(0.0);
}
)CL";

inline std::string cl_real_lit(double v) {
  if (std::isnan(v))
    return "(SM_EC(0.0) / SM_EC(0.0))";
  if (std::isinf(v))
    return v > 0 ? "(SM_EC(1.0) / SM_EC(0.0))" : "(SM_EC(-1.0) / SM_EC(0.0))";
  std::string s = smkov::ir::format17(v);
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
      s.find('E') == std::string::npos) {
    s += ".0";
  }
  return "SM_EC(" + s + ")";
}

}  // namespace detail

}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_DETAIL_IR_OPENCL_MATH_H
