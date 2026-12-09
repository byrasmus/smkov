// Bytecode dispatch and generated-code helper entry points.

#ifndef SMKOV_JIT_DETAIL_EVAL_DISPATCH_H
#define SMKOV_JIT_DETAIL_EVAL_DISPATCH_H

#include <smkov/jit/eval_simd.h>

namespace smkov {
namespace jit {
namespace detail {

inline void dispatch_bc(const BytecodeView& bc, double t_scalar, const double* t_vec,
                        const double* d_vec, int n, const double* x, const double* par,
                        int par_head_base, double* out) {
#if SM_X86_DISPATCH
  if (smkov::detail::cpu_has_avx2_fma()) {
    eval_bc_avx2(bc, t_scalar, t_vec, d_vec, n, x, par, par_head_base, out);
    return;
  }
#endif
  eval_bc_base(bc, t_scalar, t_vec, d_vec, n, x, par, par_head_base, out);
}

inline void dispatch_bc_multi(const IrProgram& prog, const BytecodeView& bc, double t,
                              const double* d, int n, const double* x, const double* par,
                              double* out, int out_stride) {
#if SM_X86_DISPATCH
  if (smkov::detail::cpu_has_avx2_fma()) {
    eval_bc_multi_avx2(prog, bc, t, d, n, x, par, out, out_stride);
    return;
  }
#endif
  eval_bc_multi_base(prog, bc, t, d, n, x, par, out, out_stride);
}

// Scalar math helpers (pointer-based C ABI for prologue calls).
inline void jit_exp_1(const double* in, double* out) {
  *out = smkov::math::exp(*in);
}
inline void jit_expm1_1(const double* in, double* out) {
  *out = smkov::math::expm1(*in);
}
inline void jit_log_1(const double* in, double* out) {
  *out = smkov::math::log(*in);
}
inline void jit_log1p_1(const double* in, double* out) {
  *out = smkov::math::log1p(*in);
}
inline void jit_sin_1(const double* in, double* out) {
  *out = smkov::math::sin(*in);
}
inline void jit_cos_1(const double* in, double* out) {
  *out = smkov::math::cos(*in);
}
inline void jit_tanh_1(const double* in, double* out) {
  *out = smkov::math::tanh(*in);
}
inline void jit_pow_1(const double* a, const double* b, double* out) {
  *out = std::pow(*a, *b);
}
inline void jit_mod_1(const double* a, const double* b, double* out) {
  *out = sm_r_ops::mod(*a, *b);
}
inline void jit_idiv_1(const double* a, const double* b, double* out) {
  *out = sm_r_ops::intdiv(*a, *b);
}

#ifdef SM_JIT_AVX2_ATTR
#define SM_JIT_TBL_ATTR SM_JIT_AVX2_ATTR
#else
#define SM_JIT_TBL_ATTR
#endif

inline void jit_lookup_1(const double* idx, const double* tab, int len, double* out) {
  eval_table(OP_LOOKUP, idx, 1, tab, len, out);
}
inline void jit_interp_1(const double* idx, const double* tab, int len, double* out) {
  eval_table(OP_INTERP, idx, 1, tab, len, out);
}
SM_JIT_TBL_ATTR inline void jit_lookup_4(const double* idx, const double* tab, int len,
                                         double* out) {
  eval_table(OP_LOOKUP, idx, 4, tab, len, out);
}
SM_JIT_TBL_ATTR inline void jit_interp_4(const double* idx, const double* tab, int len,
                                         double* out) {
  eval_table(OP_INTERP, idx, 4, tab, len, out);
}

// Staged-table C-ABI helpers called by the x86-64 JIT.
inline void jit_stage_time_1(const double* t_idx, const double* time_tab, double* out) {
  eval_table(OP_LOOKUP, t_idx, 1, time_tab + 1, static_cast<int>(time_tab[0]), out);
}
SM_JIT_TBL_ATTR inline void jit_stage_time_4(const double* t_idx4, const double* time_tab,
                                             double* out4) {
  eval_table(OP_LOOKUP, t_idx4, 4, time_tab + 1, static_cast<int>(time_tab[0]), out4);
}
inline void jit_stage_scalar_1(const double* t_idx, const double* b_val, const double* tab,
                               double* out) {
  const double idx = (*t_idx) * tab[1] + (*b_val) * tab[2];
  eval_table(OP_LOOKUP, &idx, 1, tab + 3, static_cast<int>(tab[0]), out);
}
SM_JIT_TBL_ATTR inline void jit_stage_scalar_4(const double* t_idx4, const double* b_val,
                                               const double* tab, double* out4) {
  double idx[4];
  for (int i = 0; i < 4; ++i)
    idx[i] = t_idx4[i] * tab[1] + (*b_val) * tab[2];
  eval_table(OP_LOOKUP, idx, 4, tab + 3, static_cast<int>(tab[0]), out4);
}
SM_JIT_TBL_ATTR inline void jit_stage_dur_4(const double* k4, const double* dur_tab, double* out4) {
  stage_load_tile(k4, 4, dur_tab + 1, static_cast<int>(dur_tab[0]), out4);
}
// Reads t_idx from out4[0] and b_val from out4[1] before writing out4[0..3]
// (keeps 4-argument C ABI identical across Win64 and SysV).
SM_JIT_TBL_ATTR inline void jit_stage_row_4(const double* k4, const double* tab,
                                            const double* dur_tab, double* out4) {
  const double n_idx = out4[0];
  const double b_val = out4[1];
  const int nk = static_cast<int>(dur_tab[0]);
  stage_row_tile(k4, 4, tab, n_idx * tab[1] + b_val * tab[2], nk, out4);
}
// Points-mode variant: `kt8[0..3]` holds k_idx, `kt8[4..7]` holds t_idx, and
// `out4[0]` holds b_val before writing `out4[0..3]`.
SM_JIT_TBL_ATTR inline void jit_stage_row_pts_4(const double* kt8, const double* tab,
                                                const double* dur_tab, double* out4) {
  const double b_val = out4[0];
  const int nk = static_cast<int>(dur_tab[0]);
  for (int i = 0; i < 4; ++i)
    stage_row_tile(kt8 + i, 1, tab, kt8[4 + i] * tab[1] + b_val * tab[2], nk, out4 + i);
}

#undef SM_JIT_TBL_ATTR

}  // namespace detail
}  // namespace jit
}  // namespace smkov

#endif  // SMKOV_JIT_DETAIL_EVAL_DISPATCH_H
