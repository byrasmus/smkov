// OpenCL C 1.2 helper for inline evaluation of packed smkov::interp_table
// buffers (strict IEEE-754 parity with smkov::interp_table::table_row).

#ifndef SMKOV_GPU_DETAIL_TABLE_OPENCL_H
#define SMKOV_GPU_DETAIL_TABLE_OPENCL_H

#include <smkov/table/table.h>

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>

namespace smkov {
namespace gpu {
namespace detail {

inline bool is_interp_table_fn(smkov::sm_row_fn fn) {
  return fn == &smkov::interp_table::table_row;
}

// The length of a packed table (interp_table::is_packed_table()).
inline std::size_t interp_table_par_extent(const double* par) {
  return static_cast<std::size_t>(std::max(par[smkov::interp_table::kLengthAt],
                                           static_cast<double>(smkov::interp_table::kHeaderLen)));
}

// The positions and rules of table_layout.h as OpenCL constants.
inline std::string table_opencl_constants() {
  namespace tab = smkov::interp_table;
  const std::pair<const char*, int> constants[] = {{"CONSTANT", tab::kConstant},
                                                   {"LEFT", tab::kLeft},
                                                   {"CLAMP", tab::kClamp},
                                                   {"ZERO", tab::kZero},
                                                   {"ERROR", tab::kError},
                                                   {"GROUP_COUNT", tab::kGroupCountAt},
                                                   {"HAS_T", tab::kHasTAt},
                                                   {"HAS_D", tab::kHasDAt},
                                                   {"GROUP_COLUMN", tab::kGroupColumnAt},
                                                   {"T_OFFSET_COLUMN", tab::kTOffsetColumnAt},
                                                   {"T_METHOD", tab::kTMethodAt},
                                                   {"D_METHOD", tab::kDMethodAt},
                                                   {"T_CONTINUITY", tab::kTContinuityAt},
                                                   {"D_CONTINUITY", tab::kDContinuityAt},
                                                   {"T_EXTRAPOLATE", tab::kTExtrapolateAt},
                                                   {"D_EXTRAPOLATE", tab::kDExtrapolateAt},
                                                   {"HAS_MISSING", tab::kHasMissingAt},
                                                   {"MISSING_VALUE", tab::kMissingValueAt},
                                                   {"HEADER_LEN", tab::kHeaderLen},
                                                   {"T_COUNT", tab::kTCountAt},
                                                   {"D_COUNT", tab::kDCountAt},
                                                   {"T_KNOTS", tab::kTKnotsAt},
                                                   {"D_KNOTS", tab::kDKnotsAt},
                                                   {"VALUES", tab::kValuesAt},
                                                   {"T_REGULAR", tab::kTRegularAt},
                                                   {"T_INVERSE_STEP", tab::kTInverseStepAt},
                                                   {"D_REGULAR", tab::kDRegularAt},
                                                   {"D_INVERSE_STEP", tab::kDInverseStepAt},
                                                   {"GROUP_META_LEN", tab::kGroupMetaLen},
                                                   {"LOCATED", tab::detail::kStatusOk},
                                                   {"OUTSIDE_ZERO", tab::detail::kStatusZero},
                                                   {"OUTSIDE_ERROR", tab::detail::kStatusError}};
  std::string out;
  for (const auto& c : constants)
    out += std::string("#define SM_TABLE_") + c.first + " " + std::to_string(c.second) + "\n";
  return out;
}

inline const char* kTableOpenclHelpers = R"CL(
// Where q lies between the knots of one axis: knots i0 and i1 and the weight w
// of i1. Returns SM_TABLE_LOCATED, or why q has no place.
static int sm_table_locate_cl(sm_real q, __global const sm_real* knots, int n, int reg,
                              sm_real inv_step, int method, int cont, int extrap,
                              int* i0_out, int* i1_out, sm_real* w_out) {
  *i0_out = 0;
  *i1_out = 0;
  *w_out = SM_C(0.0);
  if (isnan(q)) return SM_TABLE_OUTSIDE_ERROR;
  const sm_real k_first = knots[0];
  const sm_real k_last = knots[n - 1];
  const int below = q < k_first;
  if (below || q > k_last) {
    if (extrap == SM_TABLE_ZERO) return SM_TABLE_OUTSIDE_ZERO;
    if (extrap == SM_TABLE_ERROR) return SM_TABLE_OUTSIDE_ERROR;
    if (extrap == SM_TABLE_CLAMP || method == SM_TABLE_CONSTANT || n <= 1) {
      *i0_out = below ? 0 : n - 1;
      *i1_out = *i0_out;
      return SM_TABLE_LOCATED;
    }
    const int i = below ? 0 : n - 2;
    *i0_out = i;
    *i1_out = i + 1;
    *w_out = (q - knots[i]) / (knots[i + 1] - knots[i]);
    return SM_TABLE_LOCATED;
  }
  if (q == k_first) return SM_TABLE_LOCATED;
  if (q == k_last) {
    *i0_out = n - 1;
    *i1_out = n - 1;
    return SM_TABLE_LOCATED;
  }
  const int left_interval = method == SM_TABLE_CONSTANT && cont == SM_TABLE_LEFT;
  int i = 0;
  if (reg != 0) {
    i = clamp((int)floor((q - k_first) * inv_step), 0, n - 2);
    while (i > 0 && !(left_interval ? knots[i] < q : knots[i] <= q)) --i;
    while (i + 1 < n - 1 && (left_interval ? knots[i + 1] < q : knots[i + 1] <= q)) ++i;
  } else {
    int hi = n - 1;
    while (i + 1 < hi) {
      const int mid = i + ((hi - i) >> 1);
      if (left_interval ? knots[mid] < q : knots[mid] <= q) i = mid;
      else hi = mid;
    }
  }
  if (method == SM_TABLE_CONSTANT) {
    *i0_out = left_interval ? i + 1 : i;
    *i1_out = *i0_out;
    return SM_TABLE_LOCATED;
  }
  *i0_out = i;
  if (q == knots[i]) {
    *i1_out = i;
    return SM_TABLE_LOCATED;
  }
  *i1_out = i + 1;
  *w_out = (q - knots[i]) / (knots[i + 1] - knots[i]);
  return SM_TABLE_LOCATED;
}

static sm_real sm_table_eval_cl(sm_real t, sm_real d, __global const sm_real* x,
                                __global const sm_real* par) {
  const sm_real nan_value = SM_C(0.0) / SM_C(0.0);
  const int group_column = (int)par[SM_TABLE_GROUP_COLUMN];
  const int t_offset_column = (int)par[SM_TABLE_T_OFFSET_COLUMN];
  int g = 0;
  if (group_column >= 0) {
    const sm_real raw_g = x[group_column];
    if (isnan(raw_g)) return nan_value;
    const sm_real n_groups = par[SM_TABLE_GROUP_COUNT];
    if (!(raw_g >= SM_C(0.0) && raw_g < n_groups && floor(raw_g) == raw_g)) {
      return (par[SM_TABLE_HAS_MISSING] != SM_C(0.0)) ? par[SM_TABLE_MISSING_VALUE] : nan_value;
    }
    g = (int)raw_g;
  }
  __global const sm_real* meta = par + SM_TABLE_HEADER_LEN + (size_t)g * SM_TABLE_GROUP_META_LEN;
  __global const sm_real* values = par + (size_t)meta[SM_TABLE_VALUES];

  // An axis the table does not have holds one value: position 0, weight 0.
  int ti0 = 0;
  int ti1 = 0;
  sm_real tw = SM_C(0.0);
  if (par[SM_TABLE_HAS_T] != SM_C(0.0)) {
    const sm_real t_at = (t_offset_column >= 0) ? (t + x[t_offset_column]) : t;
    const int status = sm_table_locate_cl(
        t_at, par + (size_t)meta[SM_TABLE_T_KNOTS], (int)meta[SM_TABLE_T_COUNT],
        meta[SM_TABLE_T_REGULAR] != SM_C(0.0), meta[SM_TABLE_T_INVERSE_STEP],
        (int)par[SM_TABLE_T_METHOD], (int)par[SM_TABLE_T_CONTINUITY],
        (int)par[SM_TABLE_T_EXTRAPOLATE], &ti0, &ti1, &tw);
    if (status != SM_TABLE_LOCATED)
      return (status == SM_TABLE_OUTSIDE_ZERO) ? SM_C(0.0) : nan_value;
  }
  int di0 = 0;
  int di1 = 0;
  sm_real dw = SM_C(0.0);
  if (par[SM_TABLE_HAS_D] != SM_C(0.0)) {
    const int status = sm_table_locate_cl(
        d, par + (size_t)meta[SM_TABLE_D_KNOTS], (int)meta[SM_TABLE_D_COUNT],
        meta[SM_TABLE_D_REGULAR] != SM_C(0.0), meta[SM_TABLE_D_INVERSE_STEP],
        (int)par[SM_TABLE_D_METHOD], (int)par[SM_TABLE_D_CONTINUITY],
        (int)par[SM_TABLE_D_EXTRAPOLATE], &di0, &di1, &dw);
    if (status != SM_TABLE_LOCATED)
      return (status == SM_TABLE_OUTSIDE_ZERO) ? SM_C(0.0) : nan_value;
  }
  const size_t n_d = (size_t)meta[SM_TABLE_D_COUNT];
  __global const sm_real* row0 = values + (size_t)ti0 * n_d;
  const sm_real v0 = (di0 == di1) ? row0[di0] : (row0[di0] + dw * (row0[di1] - row0[di0]));
  if (ti0 == ti1) return v0;
  __global const sm_real* row1 = values + (size_t)ti1 * n_d;
  const sm_real v1 = (di0 == di1) ? row1[di0] : (row1[di0] + dw * (row1[di1] - row1[di0]));
  return v0 + tw * (v1 - v0);
}
)CL";

}  // namespace detail
}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_DETAIL_TABLE_OPENCL_H
