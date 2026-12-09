// Portable SIMD evaluator for lowered IR programs (Step 1 / zero-W^X fallback)
// and C-ABI SIMD math helpers called by the in-process JIT.
//
// Evaluates any IrProgram / BytecodeView over a row (scalar t, vector d[0..n))
// or point list (vector t[0..n), vector d[0..n)) using smkov::simd::pack<W>
// with runtime AVX2+FMA dispatch (SM_X86_DISPATCH) and portable SSE2/NEON/
// scalar fallback. Zero heap allocation on the hot path for standard graphs.

#ifndef SMKOV_JIT_EVAL_H
#define SMKOV_JIT_EVAL_H

#include <smkov/jit/eval_dispatch.h>

namespace smkov {
namespace jit {

// Stateless sm_row_fn / sm_points_fn entry points for the portable SIMD IR
// interpreter. `par` layout: [bytecode_offset, head_0, ..., head_{P-1}, values..., bytecode...].
inline void ir_row_eval(double t, const double* d, int n, const double* x, const double* par,
                        double* out) {
  if (n <= 0)
    return;
  const double* bc_root = par + static_cast<std::ptrdiff_t>(par[0]);
  if (bc_root[0] != kBytecodeMagic) {
    smkov::detail::fail_row(out, n);
    return;
  }
  BytecodeView v;
  if (!detail::view_one(bc_root + 2, v)) {
    smkov::detail::fail_row(out, n);
    return;
  }
  detail::dispatch_bc(v, t, nullptr, d, n, x, par, /*par_head_base=*/1, out);
}

inline void ir_points_eval(const double* t, const double* d, int n, const double* x,
                           const double* par, double* out) {
  if (n <= 0)
    return;
  const double* bc_root = par + static_cast<std::ptrdiff_t>(par[0]);
  if (bc_root[0] != kBytecodeMagic) {
    smkov::detail::fail_row(out, n);
    return;
  }
  const std::ptrdiff_t pts_off = static_cast<std::ptrdiff_t>(bc_root[1]);
  BytecodeView v;
  if (!detail::view_one(bc_root + pts_off, v)) {
    smkov::detail::fail_row(out, n);
    return;
  }
  detail::dispatch_bc(v, 0.0, t, d, n, x, par, /*par_head_base=*/1, out);
}

// Direct C++ evaluation of a lowered IrProgram with standard `par` layout
// (par[0..P-1] are 0-based parameter offsets).
inline void eval_row(const IrProgram& prog, double t, const double* d, int n, const double* x,
                     const double* par, double* out) {
  if (!prog.ok || n <= 0)
    return;
  std::vector<double> buf;
  detail::encode_one(prog, buf);
  BytecodeView v;
  if (!detail::view_one(buf.data(), v))
    return;
  detail::dispatch_bc(v, t, nullptr, d, n, x, par, /*par_head_base=*/0, out);
}

inline void eval_points(const IrProgram& prog, const double* t, const double* d, int n,
                        const double* x, const double* par, double* out) {
  if (!prog.ok || n <= 0)
    return;
  std::vector<double> buf;
  detail::encode_one(prog, buf);
  BytecodeView v;
  if (!detail::view_one(buf.data(), v))
    return;
  detail::dispatch_bc(v, 0.0, t, d, n, x, par, /*par_head_base=*/0, out);
}

// Multi-output row function ABI: writes output m (0..M-1) to out[m * out_stride + k].
typedef void (*sm_multi_row_fn)(double t, const double* d, int n, const double* x,
                                const double* par, double* out, int out_stride);

// Direct portable evaluation of a multi-output IrProgram (single pass over shared trunk).
// When `pre_bc` is non-null, reuses pre-encoded bytecode (zero heap allocation on hot path).
inline void eval_multi_row(const IrProgram& prog, double t, const double* d, int n, const double* x,
                           const double* par, double* out, int out_stride,
                           const BytecodeView* pre_bc = nullptr) {
  if (!prog.ok || n <= 0 || prog.result_slots.empty())
    return;
  std::vector<double> buf;
  BytecodeView bc_local;
  const BytecodeView* bcp = pre_bc;
  if (bcp == nullptr) {
    detail::encode_one(prog, buf);
    if (!detail::view_one(buf.data(), bc_local))
      return;
    bcp = &bc_local;
  }
  detail::dispatch_bc_multi(prog, *bcp, t, d, n, x, par, out, out_stride);
}

}  // namespace jit
}  // namespace smkov

#endif  // SMKOV_JIT_EVAL_H
