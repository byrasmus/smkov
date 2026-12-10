// Portable SIMD evaluator for lowered IR programs (Step 1 / zero-W^X fallback)
// and C-ABI SIMD math helpers called by the in-process JIT.
//
// Evaluates any IrProgram / BytecodeView over a row (scalar t, vector d[0..n))
// or point list (vector t[0..n), vector d[0..n)) using smkov::simd::pack<W>
// with runtime AVX2+FMA dispatch (SM_X86_DISPATCH) and portable SSE2/NEON/
// scalar fallback. Zero heap allocation on the hot path for standard graphs.

#ifndef SMKOV_JIT_EVAL_H
#define SMKOV_JIT_EVAL_H

#include <smkov/base/fastmath.h>
#include <smkov/cpu/plugin.h>
#include <smkov/ir/lane_ops.h>
#include <smkov/jit/program.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace smkov {
namespace jit {
namespace detail {

constexpr int kEvalTile = 32;
constexpr int kStackScalarCap = 256;
constexpr int kStackVecSlotsCap = 64;

// Call `use` with the operation of a unary opcode, or of a binary one, and
// return true; false for any other opcode.
template <class Use>
SM_INLINE bool with_unary_op(Op op, const Use& use) {
  switch (op) {
    case OP_NEG:
      use(lanes::Neg());
      return true;
    case OP_ABS:
      use(lanes::Abs());
      return true;
    case OP_SQRT:
      use(lanes::Sqrt());
      return true;
    case OP_EXP:
      use(lanes::Exp());
      return true;
    case OP_EXPM1:
      use(lanes::Expm1());
      return true;
    case OP_LOG:
      use(lanes::Log());
      return true;
    case OP_LOG1P:
      use(lanes::Log1p());
      return true;
    case OP_SIN:
      use(lanes::Sin());
      return true;
    case OP_COS:
      use(lanes::Cos());
      return true;
    case OP_TANH:
      use(lanes::Tanh());
      return true;
    case OP_FLOOR:
      use(lanes::Floor());
      return true;
    case OP_CEIL:
      use(lanes::Ceil());
      return true;
    case OP_TRUNC:
      use(lanes::Trunc());
      return true;
    case OP_NOT:
      use(lanes::Not());
      return true;
    default:
      return false;
  }
}

template <class Use>
SM_INLINE bool with_binary_op(Op op, const Use& use) {
  switch (op) {
    case OP_ADD:
      use(lanes::Add());
      return true;
    case OP_SUB:
      use(lanes::Sub());
      return true;
    case OP_MUL:
      use(lanes::Mul());
      return true;
    case OP_DIV:
      use(lanes::Div());
      return true;
    case OP_POW:
      use(lanes::Pow());
      return true;
    case OP_MIN:
      use(lanes::Min());
      return true;
    case OP_MAX:
      use(lanes::Max());
      return true;
    case OP_MOD:
      use(lanes::Mod());
      return true;
    case OP_IDIV:
      use(lanes::IntDiv());
      return true;
    case OP_LT:
      use(lanes::Less());
      return true;
    case OP_LE:
      use(lanes::LessEqual());
      return true;
    case OP_GT:
      use(lanes::Greater());
      return true;
    case OP_GE:
      use(lanes::GreaterEqual());
      return true;
    case OP_EQ:
      use(lanes::Equal());
      return true;
    case OP_NE:
      use(lanes::NotEqual());
      return true;
    case OP_AND:
      use(lanes::And());
      return true;
    case OP_OR:
      use(lanes::Or());
      return true;
    default:
      return false;
  }
}

// Multiply-accumulate ops use the same contraction rule for both scalar double
// and SIMD pack<W> so body and tail stay bit-identical on every ISA build.
struct MulAdd {
  template <class R>
  SM_INLINE R operator()(const R& a, const R& b, const R& c) const {
    return a * b + c;
  }
};
struct MulSub {
  template <class R>
  SM_INLINE R operator()(const R& a, const R& b, const R& c) const {
    return a * b - c;
  }
};
struct NegMulAdd {
  template <class R>
  SM_INLINE R operator()(const R& a, const R& b, const R& c) const {
    return c - a * b;
  }
};

// sm_lookup(), sm_interp(), or sm_find_interval() at each of the m positions in `at`.
inline void eval_table(Op op, const double* at, int m, const double* table, int len, double* out,
                       int flags = 0) {
  if (op == OP_LOOKUP) {
    for (int j = 0; j < m; ++j)
      out[j] = smkov::math::sm_lookup(table, at[j], len);
  } else if (op == OP_INTERP) {
    for (int j = 0; j < m; ++j)
      out[j] = smkov::math::sm_interp(table, at[j], len);
  } else {
    for (int j = 0; j < m; ++j)
      out[j] = smkov::math::sm_find_interval(table, at[j], len, flags);
  }
}

inline int resolve_par_table_len(const double* par, int par_head_base, int par_idx, int par_off,
                                 int stored_len) {
  if (stored_len >= 0)
    return stored_len;
  const int start = static_cast<int>(par[par_head_base + par_idx]);
  const int stop = static_cast<int>(par[par_head_base + par_idx + 1]);
  const int len = stop - start - par_off;
  return len > 0 ? len : 0;
}

// Room for n doubles: on the stack up to `Stack` of them, else on the heap.
template <int Stack>
class Scratch {
 public:
  explicit Scratch(int n) {
    if (n > Stack) {
      heap_.resize(static_cast<std::size_t>(n));
      data_ = heap_.data();
    }
  }
  Scratch(const Scratch&) = delete;
  Scratch& operator=(const Scratch&) = delete;
  double* data() {
    return data_;
  }

 private:
  alignas(32) double stack_[Stack];
  std::vector<double> heap_;
  double* data_ = stack_;
};

// Run prologue scalar instructions from a BytecodeView into `sval`.
inline void run_prologue_bc(const BytecodeView& bc, double t_scalar, const double* x,
                            const double* par, int par_head_base, double* sval) {
  for (int i = 0; i < bc.n_prologue; ++i) {
    const double* in = bc.prologue + static_cast<std::ptrdiff_t>(i) * 5;
    const Op op = static_cast<Op>(static_cast<int>(in[0]));
    const int dst = static_cast<int>(in[1]);
    const int a = static_cast<int>(in[2]);
    const int b = static_cast<int>(in[3]);
    const int c = static_cast<int>(in[4]);
    switch (op) {
      case OP_CONST:
        sval[dst] = bc.consts[a];
        break;
      case OP_T:
        sval[dst] = t_scalar;
        break;
      case OP_DATA:
        sval[dst] = x[a];
        break;
      case OP_PARAM: {
        const std::ptrdiff_t base = static_cast<std::ptrdiff_t>(par[par_head_base + a]);
        sval[dst] = par[base + b];
        break;
      }
      case OP_FMA:
        sval[dst] = MulAdd()(sval[a], sval[b], sval[c]);
        break;
      case OP_FMS:
        sval[dst] = MulSub()(sval[a], sval[b], sval[c]);
        break;
      case OP_FNMA:
        sval[dst] = NegMulAdd()(sval[a], sval[b], sval[c]);
        break;
      case OP_IFELSE:
        sval[dst] = lanes::IfElse()(sval[a], sval[b], sval[c]);
        break;
      case OP_DOT_SPAN: {
        const double* dp = bc.base + static_cast<std::ptrdiff_t>(bc.scalar_dots_off[a]);
        const int par_idx = static_cast<int>(dp[0]);
        const int init_slot = static_cast<int>(dp[2]);
        const int len = static_cast<int>(dp[3]);
        const double* args = dp + 4;
        const double* offs = args + len;
        const double* pbase = par + static_cast<std::ptrdiff_t>(par[par_head_base + par_idx]);
        double acc = (init_slot >= 0) ? sval[init_slot] : 0.0;
        for (int j = 0; j < len; ++j) {
          acc = acc + sval[static_cast<int>(args[j])] * pbase[static_cast<int>(offs[j])];
        }
        sval[dst] = acc;
        break;
      }
      case OP_TABLE_LEN: {
        const double start = par[par_head_base + a];
        const double stop = par[par_head_base + a + 1];
        sval[dst] = stop >= start ? (stop - start) : 0.0;
        break;
      }
      case OP_LOOKUP:
      case OP_INTERP:
      case OP_FIND_INTERVAL: {
        const double* tp = bc.base + static_cast<std::ptrdiff_t>(bc.tables_off[b]);
        const int par_idx = static_cast<int>(tp[0]);
        const int par_off = static_cast<int>(tp[1]);
        const int stored_len = static_cast<int>(tp[2]);
        if (par_idx >= 0) {
          const int len = resolve_par_table_len(par, par_head_base, par_idx, par_off, stored_len);
          const double* tab =
              par + static_cast<std::ptrdiff_t>(par[par_head_base + par_idx]) + par_off;
          eval_table(op, &sval[a], 1, tab, len, &sval[dst], c);
        } else {
          const int ne = static_cast<int>(tp[4]);
          const double* slots = tp + 5;
          Scratch<64> tab(ne);
          for (int j = 0; j < ne; ++j)
            tab.data()[j] = sval[static_cast<int>(slots[j])];
          eval_table(op, &sval[a], 1, tab.data(), ne, &sval[dst], c);
        }
        break;
      }
      case OP_STAGE_TIME: {
        const double* tab = par + static_cast<std::ptrdiff_t>(par[par_head_base + a]);
        sval[dst] = smkov::math::sm_lookup(tab + 1, t_scalar, static_cast<int>(tab[0]));
        break;
      }
      case OP_STAGE_SCALAR: {
        const double* tab = par + static_cast<std::ptrdiff_t>(par[par_head_base + a]);
        const double idx = t_scalar * tab[1] + x[b] * tab[2];
        sval[dst] = smkov::math::sm_lookup(tab + 3, idx, static_cast<int>(tab[0]));
        break;
      }
      default:
        if (!with_unary_op(op, [&](const auto& f) { sval[dst] = f(sval[a]); }) &&
            !with_binary_op(op, [&](const auto& f) { sval[dst] = f(sval[a], sval[b]); }))
          sval[dst] = std::numeric_limits<double>::quiet_NaN();
        break;
    }
  }
}

// ---- C-ABI math and table helper shims for the in-process JIT --------------

#if defined(__x86_64__) && SM_HAVE_SIMD
#if defined(__AVX2__)
#define SM_JIT_AVX2_ATTR SM_FLATTEN
#elif SM_X86_DISPATCH
#define SM_JIT_AVX2_ATTR __attribute__((target("avx2,fma"), flatten))
#endif
#endif

#ifdef SM_JIT_AVX2_ATTR
// Unary 4-wide AVX2 math helpers: read 4 doubles from `in`, write 4 to `out`.
// Pointer-only C ABI avoids Win64 vs SysV YMM calling-convention differences.
SM_JIT_AVX2_ATTR inline void jit_exp_4(const double* in, double* out) {
  smkov::math::exp(smkov::simd::pack<4>::load(in)).store(out);
}
SM_JIT_AVX2_ATTR inline void jit_expm1_4(const double* in, double* out) {
  smkov::math::expm1(smkov::simd::pack<4>::load(in)).store(out);
}
SM_JIT_AVX2_ATTR inline void jit_log_4(const double* in, double* out) {
  smkov::math::log(smkov::simd::pack<4>::load(in)).store(out);
}
SM_JIT_AVX2_ATTR inline void jit_log1p_4(const double* in, double* out) {
  smkov::math::log1p(smkov::simd::pack<4>::load(in)).store(out);
}
SM_JIT_AVX2_ATTR inline void jit_sin_4(const double* in, double* out) {
  smkov::math::sin(smkov::simd::pack<4>::load(in)).store(out);
}
SM_JIT_AVX2_ATTR inline void jit_cos_4(const double* in, double* out) {
  smkov::math::cos(smkov::simd::pack<4>::load(in)).store(out);
}
SM_JIT_AVX2_ATTR inline void jit_tanh_4(const double* in, double* out) {
  smkov::math::tanh(smkov::simd::pack<4>::load(in)).store(out);
}
SM_JIT_AVX2_ATTR inline void jit_pow_4(const double* a, const double* b, double* out) {
  smkov::math::pow(smkov::simd::pack<4>::load(a), smkov::simd::pack<4>::load(b)).store(out);
}
SM_JIT_AVX2_ATTR inline void jit_mod_4(const double* a, const double* b, double* out) {
  sm_r_ops::mod(smkov::simd::pack<4>::load(a), smkov::simd::pack<4>::load(b)).store(out);
}
SM_JIT_AVX2_ATTR inline void jit_idiv_4(const double* a, const double* b, double* out) {
  sm_r_ops::intdiv(smkov::simd::pack<4>::load(a), smkov::simd::pack<4>::load(b)).store(out);
}
#endif  // SM_JIT_AVX2_ATTR

}  // namespace detail
}  // namespace jit
}  // namespace smkov

namespace smkov {
namespace jit {
namespace detail {

#if SM_HAVE_SIMD
constexpr int kEvalLanes = SM_NATIVE_WIDTH;
#else
constexpr int kEvalLanes = 1;
#endif

// The entries of a staged row at the m duration indices in idx. They are
// usually consecutive, and then one copy.
SM_INLINE void stage_load_tile(const double* idx, int m, const double* row, int nk, double* dp) {
  if (m > 0 && nk > 0) {
    const double first = idx[0];
    if (first >= 0.0 && first <= static_cast<double>(nk - m)) {
      const int s = static_cast<int>(first);
      if (first == static_cast<double>(s) && idx[m - 1] == static_cast<double>(s + m - 1)) {
        bool contig = true;
        for (int j = 1; j < m - 1; ++j) {
          if (idx[j] != static_cast<double>(s + j)) {
            contig = false;
            break;
          }
        }
        if (contig) {
          std::memcpy(dp, row + s, static_cast<std::size_t>(m) * sizeof(double));
          return;
        }
      }
    }
  }
  for (int j = 0; j < m; ++j)
    dp[j] = smkov::math::sm_lookup(row, idx[j], nk);
}

// As stage_load_tile() for the row that starts at offset `off` of a staged
// table; NaN when the table has no such row.
SM_INLINE void stage_row_tile(const double* idx, int m, const double* tab, double off, int nk,
                              double* dp) {
  if (off >= 0.0 && off <= tab[0] - static_cast<double>(nk))
    stage_load_tile(idx, m, tab + 3 + static_cast<std::ptrdiff_t>(off), nk, dp);
  else
    std::fill_n(dp, m, std::numeric_limits<double>::quiet_NaN());
}

// exp() ... tanh() of a tile. The AVX2 helpers are compiled once and called.
template <int W>
inline void apply_math_tile(Op op, const double* ap, double* __restrict__ dp, int m) {
  int k = 0;
#ifdef SM_JIT_AVX2_ATTR
  if constexpr (W == 4) {
    using fn_t = void (*)(const double*, double*);
    const fn_t fn = op == OP_EXP     ? &jit_exp_4
                    : op == OP_EXPM1 ? &jit_expm1_4
                    : op == OP_LOG   ? &jit_log_4
                    : op == OP_LOG1P ? &jit_log1p_4
                    : op == OP_SIN   ? &jit_sin_4
                    : op == OP_COS   ? &jit_cos_4
                                     : &jit_tanh_4;
    for (; k + 4 <= m; k += 4)
      fn(ap + k, dp + k);
  }
#endif
  with_unary_op(op,
                [&](const auto& f) { lanes::map<W>(dp + k, m - k, f, lanes::Each<W>{ap + k}); });
}

template <int W>
inline void apply_pow_tile(const double* ap, const double* bp, double* __restrict__ dp, int m) {
  int k = 0;
#ifdef SM_JIT_AVX2_ATTR
  if constexpr (W == 4) {
    for (; k + 4 <= m; k += 4)
      jit_pow_4(ap + k, bp + k, dp + k);
  }
#endif
  lanes::map<W>(dp + k, m - k, lanes::Pow(), lanes::Each<W>{ap + k}, lanes::Each<W>{bp + k});
}

struct DotScratch {
  std::vector<const double*> ap_heap;
  std::vector<double> w_heap;
  std::vector<double> tail_x;
  std::vector<const double*> tail_ptrs;
};

template <int W>
SM_INLINE void run_loop_tile(const BytecodeView& bc, double t_scalar, const double* t_vec,
                             const double* d_vec, int m, const double* x, const double* par,
                             int par_head_base, const double* sval, double* vbuf, double* out,
                             DotScratch& dot_scratch) {
#if SM_HAVE_SIMD
  typedef smkov::simd::pack<W> P;
#endif

  auto slot_ptr = [&](int vslot) -> double* {
    return vbuf + static_cast<std::size_t>(static_cast<int>(bc.vec_phys[vslot])) * kEvalTile;
  };
  auto slot = [&](int vslot) { return lanes::Each<W>{slot_ptr(vslot)}; };

  for (int i = 0; i < bc.n_loop; ++i) {
    const double* in = bc.loop + static_cast<std::ptrdiff_t>(i) * 5;
    const Op op = static_cast<Op>(static_cast<int>(in[0]));
    const int dst = static_cast<int>(in[1]);
    const int a = static_cast<int>(in[2]);
    const int b = static_cast<int>(in[3]);
    const int c = static_cast<int>(in[4]);
    double* __restrict__ dp = slot_ptr(dst);

    switch (op) {
      case OP_D:
        lanes::map<W>(dp, m, lanes::Copy(), lanes::Each<W>{d_vec});
        break;
      case OP_T:
        lanes::map<W>(dp, m, lanes::Copy(), lanes::Each<W>{t_vec});
        break;
      case OP_DATA:
        lanes::map<W>(dp, m, lanes::Copy(),
                      lanes::Each<W>{d_vec + static_cast<std::ptrdiff_t>(a) * kXBatchTile});
        break;
      case OP_BROADCAST:
        lanes::fill<W>(dp, m, sval[a]);
        break;
      case OP_ADD:
        lanes::map<W>(dp, m, lanes::Add(), slot(a), slot(b));
        break;
      case OP_SUB:
        lanes::map<W>(dp, m, lanes::Sub(), slot(a), slot(b));
        break;
      case OP_MUL:
        lanes::map<W>(dp, m, lanes::Mul(), slot(a), slot(b));
        break;
      case OP_DIV:
        lanes::map<W>(dp, m, lanes::Div(), slot(a), slot(b));
        break;
      case OP_MIN:
        lanes::map<W>(dp, m, lanes::Min(), slot(a), slot(b));
        break;
      case OP_MAX:
        lanes::map<W>(dp, m, lanes::Max(), slot(a), slot(b));
        break;
      case OP_MOD:
        lanes::map<W>(dp, m, lanes::Mod(), slot(a), slot(b));
        break;
      case OP_IDIV:
        lanes::map<W>(dp, m, lanes::IntDiv(), slot(a), slot(b));
        break;
      case OP_LT:
        lanes::map<W>(dp, m, lanes::Less(), slot(a), slot(b));
        break;
      case OP_LE:
        lanes::map<W>(dp, m, lanes::LessEqual(), slot(a), slot(b));
        break;
      case OP_GT:
        lanes::map<W>(dp, m, lanes::Greater(), slot(a), slot(b));
        break;
      case OP_GE:
        lanes::map<W>(dp, m, lanes::GreaterEqual(), slot(a), slot(b));
        break;
      case OP_EQ:
        lanes::map<W>(dp, m, lanes::Equal(), slot(a), slot(b));
        break;
      case OP_NE:
        lanes::map<W>(dp, m, lanes::NotEqual(), slot(a), slot(b));
        break;
      case OP_AND:
        lanes::map<W>(dp, m, lanes::And(), slot(a), slot(b));
        break;
      case OP_OR:
        lanes::map<W>(dp, m, lanes::Or(), slot(a), slot(b));
        break;
      case OP_NEG:
        lanes::map<W>(dp, m, lanes::Neg(), slot(a));
        break;
      case OP_ABS:
        lanes::map<W>(dp, m, lanes::Abs(), slot(a));
        break;
      case OP_SQRT:
        lanes::map<W>(dp, m, lanes::Sqrt(), slot(a));
        break;
      case OP_FLOOR:
        lanes::map<W>(dp, m, lanes::Floor(), slot(a));
        break;
      case OP_CEIL:
        lanes::map<W>(dp, m, lanes::Ceil(), slot(a));
        break;
      case OP_TRUNC:
        lanes::map<W>(dp, m, lanes::Trunc(), slot(a));
        break;
      case OP_NOT:
        lanes::map<W>(dp, m, lanes::Not(), slot(a));
        break;
      case OP_FMA:
        lanes::map<W>(dp, m, MulAdd(), slot(a), slot(b), slot(c));
        break;
      case OP_FMS:
        lanes::map<W>(dp, m, MulSub(), slot(a), slot(b), slot(c));
        break;
      case OP_FNMA:
        lanes::map<W>(dp, m, NegMulAdd(), slot(a), slot(b), slot(c));
        break;
      case OP_IFELSE:
        lanes::map<W>(dp, m, lanes::IfElse(), slot(a), slot(b), slot(c));
        break;
      case OP_EXP:
      case OP_EXPM1:
      case OP_LOG:
      case OP_LOG1P:
      case OP_SIN:
      case OP_COS:
      case OP_TANH:
        apply_math_tile<W>(op, slot_ptr(a), dp, m);
        break;
      case OP_POW:
        apply_pow_tile<W>(slot_ptr(a), slot_ptr(b), dp, m);
        break;
      case OP_DOT_SPAN: {
        // Group up to 4 consecutive OP_DOT_SPAN ops sharing identical input slots
        // so dense neural-net layers load each input tile once per 4 outputs.
        const double* dot0 = bc.base + static_cast<std::ptrdiff_t>(bc.vec_dots_off[a]);
        const int len = static_cast<int>(dot0[3]);
        const double* args0 = dot0 + 4;
        int grp = 1;
        while (grp < 4 && (i + grp) < bc.n_loop) {
          const double* nin = bc.loop + static_cast<std::ptrdiff_t>(i + grp) * 5;
          if (static_cast<Op>(static_cast<int>(nin[0])) != OP_DOT_SPAN)
            break;
          const int na = static_cast<int>(nin[2]);
          const double* ndot = bc.base + static_cast<std::ptrdiff_t>(bc.vec_dots_off[na]);
          if (static_cast<int>(ndot[3]) != len)
            break;
          const double* nargs = ndot + 4;
          bool same = true;
          for (int j = 0; j < len; ++j) {
            if (nargs[j] != args0[j]) {
              same = false;
              break;
            }
          }
          if (!same)
            break;
          ++grp;
        }

        const double* ap_stack[64];
        const double** aps = ap_stack;
        if (len > 64) {
          if (dot_scratch.ap_heap.size() < static_cast<std::size_t>(len)) {
            dot_scratch.ap_heap.resize(static_cast<std::size_t>(len));
          }
          aps = dot_scratch.ap_heap.data();
        }
        alignas(32) double w_stack[4 * 64];
        double* ws = w_stack;
        const std::size_t w_need = static_cast<std::size_t>(grp) * static_cast<std::size_t>(len);
        if (w_need > 4u * 64u) {
          if (dot_scratch.w_heap.size() < w_need) {
            dot_scratch.w_heap.resize(w_need);
          }
          ws = dot_scratch.w_heap.data();
        }
        for (int j = 0; j < len; ++j) {
          aps[j] = slot_ptr(static_cast<int>(args0[j]));
        }
        double* dps[4];
        double inits[4];
        for (int g = 0; g < grp; ++g) {
          const double* gin = bc.loop + static_cast<std::ptrdiff_t>(i + g) * 5;
          dps[g] = slot_ptr(static_cast<int>(gin[1]));
          const double* gdot =
              bc.base + static_cast<std::ptrdiff_t>(bc.vec_dots_off[static_cast<int>(gin[2])]);
          const int par_idx = static_cast<int>(gdot[0]);
          const int init_slot = static_cast<int>(gdot[2]);
          const double* offs = gdot + 4 + len;
          const double* pbase = par + static_cast<std::ptrdiff_t>(par[par_head_base + par_idx]);
          inits[g] = (init_slot >= 0) ? sval[init_slot] : 0.0;
          double* wg = ws + static_cast<std::size_t>(g) * len;
          for (int j = 0; j < len; ++j) {
            wg[j] = pbase[static_cast<int>(offs[j])];
          }
        }
        if (grp == 4) {
          const double* w0 = ws;
          const double* w1 = ws + len;
          const double* w2 = ws + 2 * len;
          const double* w3 = ws + 3 * len;
          int k = 0;
#if SM_HAVE_SIMD
          for (; k + 2 * W <= m; k += 2 * W) {
            P a00(inits[0]), a01(inits[0]);
            P a10(inits[1]), a11(inits[1]);
            P a20(inits[2]), a21(inits[2]);
            P a30(inits[3]), a31(inits[3]);
            for (int j = 0; j < len; ++j) {
              const P x0 = P::load(aps[j] + k);
              const P x1 = P::load(aps[j] + k + W);
              const P p0(w0[j]), p1(w1[j]), p2(w2[j]), p3(w3[j]);
              a00 = a00 + x0 * p0;
              a01 = a01 + x1 * p0;
              a10 = a10 + x0 * p1;
              a11 = a11 + x1 * p1;
              a20 = a20 + x0 * p2;
              a21 = a21 + x1 * p2;
              a30 = a30 + x0 * p3;
              a31 = a31 + x1 * p3;
            }
            a00.store(dps[0] + k);
            a01.store(dps[0] + k + W);
            a10.store(dps[1] + k);
            a11.store(dps[1] + k + W);
            a20.store(dps[2] + k);
            a21.store(dps[2] + k + W);
            a30.store(dps[3] + k);
            a31.store(dps[3] + k + W);
          }
          for (; k + W <= m; k += W) {
            P a0(inits[0]), a1(inits[1]), a2(inits[2]), a3(inits[3]);
            for (int j = 0; j < len; ++j) {
              const P xv = P::load(aps[j] + k);
              a0 = a0 + xv * P(w0[j]);
              a1 = a1 + xv * P(w1[j]);
              a2 = a2 + xv * P(w2[j]);
              a3 = a3 + xv * P(w3[j]);
            }
            a0.store(dps[0] + k);
            a1.store(dps[1] + k);
            a2.store(dps[2] + k);
            a3.store(dps[3] + k);
          }
          if (k < m) {
            const int rem = m - k;
            P a0(inits[0]), a1(inits[1]), a2(inits[2]), a3(inits[3]);
            for (int j = 0; j < len; ++j) {
              alignas(32) double buf[W] = {};
              for (int l = 0; l < rem; ++l) {
                buf[l] = aps[j][k + l];
              }
              const P xv = P::load(buf);
              a0 = a0 + xv * P(w0[j]);
              a1 = a1 + xv * P(w1[j]);
              a2 = a2 + xv * P(w2[j]);
              a3 = a3 + xv * P(w3[j]);
            }
            alignas(32) double r0[W], r1[W], r2[W], r3[W];
            a0.store(r0);
            a1.store(r1);
            a2.store(r2);
            a3.store(r3);
            for (int l = 0; l < rem; ++l) {
              dps[0][k + l] = r0[l];
              dps[1][k + l] = r1[l];
              dps[2][k + l] = r2[l];
              dps[3][k + l] = r3[l];
            }
          }
#else
          for (; k < m; ++k) {
            double a0 = inits[0], a1 = inits[1], a2 = inits[2], a3 = inits[3];
            for (int j = 0; j < len; ++j) {
              const double xv = aps[j][k];
              a0 = a0 + xv * w0[j];
              a1 = a1 + xv * w1[j];
              a2 = a2 + xv * w2[j];
              a3 = a3 + xv * w3[j];
            }
            dps[0][k] = a0;
            dps[1][k] = a1;
            dps[2][k] = a2;
            dps[3][k] = a3;
          }
#endif
          i += 3;
          break;
        }
        for (int g = 0; g < grp; ++g) {
          double* dg = dps[g];
          const double* wg = ws + static_cast<std::size_t>(g) * len;
          const double init_v = inits[g];
#if SM_HAVE_SIMD
          // Run full packs and the single padded tail pack through the exact
          // same inner loop so every compiler emits identical FMA contraction.
          for (int kg = 0; kg < m; kg += W) {
            const bool full = (kg + W <= m);
            const double* const* src = aps;
            int off = kg;
            if (!full) {
              const int rem = m - kg;
              const std::size_t need = static_cast<std::size_t>(len) * static_cast<std::size_t>(W);
              if (dot_scratch.tail_x.size() < need) {
                dot_scratch.tail_x.resize(need);
              }
              if (dot_scratch.tail_ptrs.size() < static_cast<std::size_t>(len)) {
                dot_scratch.tail_ptrs.resize(static_cast<std::size_t>(len));
              }
              for (int j = 0; j < len; ++j) {
                double* row = dot_scratch.tail_x.data() + static_cast<std::size_t>(j) * W;
                for (int l = 0; l < W; ++l) {
                  row[l] = aps[j][kg + (l < rem ? l : 0)];
                }
                dot_scratch.tail_ptrs[static_cast<std::size_t>(j)] = row;
              }
              src = dot_scratch.tail_ptrs.data();
              off = 0;
            }
            P acc(init_v);
            for (int j = 0; j < len; ++j) {
              acc = acc + P::load(src[j] + off) * P(wg[j]);
            }
            if (full) {
              acc.store(dg + kg);
            } else {
              alignas(32) double res[W];
              acc.store(res);
              const int rem = m - kg;
              for (int l = 0; l < rem; ++l) {
                dg[kg + l] = res[l];
              }
            }
          }
#else
          for (int kg = 0; kg < m; ++kg) {
            double acc = init_v;
            for (int j = 0; j < len; ++j) {
              acc = acc + aps[j][kg] * wg[j];
            }
            dg[kg] = acc;
          }
#endif
        }
        i += grp - 1;
        break;
      }
      case OP_LOOKUP:
      case OP_INTERP:
      case OP_FIND_INTERVAL: {
        const double* ap = slot_ptr(a);
        const double* tp = bc.base + static_cast<std::ptrdiff_t>(bc.tables_off[b]);
        const int par_idx = static_cast<int>(tp[0]);
        const int par_off = static_cast<int>(tp[1]);
        const int stored_len = static_cast<int>(tp[2]);
        if (par_idx >= 0) {
          const int len = resolve_par_table_len(par, par_head_base, par_idx, par_off, stored_len);
          const double* tab =
              par + static_cast<std::ptrdiff_t>(par[par_head_base + par_idx]) + par_off;
          eval_table(op, ap, m, tab, len, dp, c);
        } else {
          const bool vec_elems = static_cast<int>(tp[3]) != 0;
          const int ne = static_cast<int>(tp[4]);
          const double* slots = tp + 5;
          Scratch<64> tab(ne);
          if (!vec_elems) {
            for (int e = 0; e < ne; ++e)
              tab.data()[e] = sval[static_cast<int>(slots[e])];
            eval_table(op, ap, m, tab.data(), ne, dp, c);
          } else {
            for (int j = 0; j < m; ++j) {
              for (int e = 0; e < ne; ++e)
                tab.data()[e] = slot_ptr(static_cast<int>(slots[e]))[j];
              eval_table(op, ap + j, 1, tab.data(), ne, dp + j, c);
            }
          }
        }
        break;
      }
      case OP_STAGE_TIME: {
        const double* tab = par + static_cast<std::ptrdiff_t>(par[par_head_base + a]);
        const int len = static_cast<int>(tab[0]);
        stage_load_tile(t_vec, m, tab + 1, len, dp);
        break;
      }
      case OP_STAGE_DUR: {
        const double* dur = par + static_cast<std::ptrdiff_t>(par[par_head_base + a]);
        const int nk = static_cast<int>(dur[0]);
        stage_load_tile(d_vec, m, dur + 1, nk, dp);
        break;
      }
      case OP_STAGE_SCALAR: {
        const double* tab = par + static_cast<std::ptrdiff_t>(par[par_head_base + a]);
        const int len = static_cast<int>(tab[0]);
        const double sn = tab[1];
        const double sb = tab[2];
        const double bv = x[b];
        for (int j = 0; j < m; ++j)
          dp[j] = smkov::math::sm_lookup(tab + 3, t_vec[j] * sn + bv * sb, len);
        break;
      }
      case OP_STAGE_ROW: {
        const double* tab = par + static_cast<std::ptrdiff_t>(par[par_head_base + a]);
        const double* dur = par + static_cast<std::ptrdiff_t>(par[par_head_base + c]);
        const int nk = static_cast<int>(dur[0]);
        const double sn = tab[1];
        const double sb = tab[2];
        const double bv = x[b];
        if (!t_vec) {
          stage_row_tile(d_vec, m, tab, t_scalar * sn + bv * sb, nk, dp);
        } else {
          for (int j = 0; j < m; ++j)
            stage_row_tile(d_vec + j, 1, tab, t_vec[j] * sn + bv * sb, nk, dp + j);
        }
        break;
      }
      default:
        for (int j = 0; j < m; ++j)
          dp[j] = std::numeric_limits<double>::quiet_NaN();
        break;
    }
  }
  if (out != nullptr) {
    const double* res = slot_ptr(bc.result_slot);
    for (int j = 0; j < m; ++j)
      out[j] = res[j];
  }
}

SM_INLINE bool fill_multi_scalar_results(const BytecodeView& bc, const double* sval, int n,
                                         double* out, int out_stride) {
  bool any_vec = false;
  for (int result = 0; result < bc.n_results; ++result) {
    const int slot = static_cast<int>(bc.result_slots[result]);
    if (static_cast<int>(bc.result_is_vecs[result]) != 0) {
      any_vec = true;
    } else {
      double* row = out + static_cast<std::ptrdiff_t>(result) * out_stride;
      std::fill_n(row, n, sval[slot]);
    }
  }
  return any_vec;
}

SM_INLINE void copy_multi_vector_results(const BytecodeView& bc, const double* vbuf, int n,
                                         double* out, int out_stride) {
  for (int result = 0; result < bc.n_results; ++result) {
    if (static_cast<int>(bc.result_is_vecs[result]) != 0) {
      const int vslot = static_cast<int>(bc.result_slots[result]);
      const auto slot = static_cast<std::size_t>(static_cast<int>(bc.vec_phys[vslot]));
      std::copy_n(vbuf + slot * kEvalTile, n,
                  out + static_cast<std::ptrdiff_t>(result) * out_stride);
    }
  }
}

template <int W, bool Multi = false>
SM_INLINE void eval_bytecode(const BytecodeView& bc, double t_scalar, const double* t_vec,
                             const double* d_vec, int n, const double* x, const double* par,
                             int par_head_base, double* out, int out_stride = 0) {
  if (n <= 0)
    return;
  Scratch<kStackScalarCap> scalars(bc.n_scalar);
  double* sval = scalars.data();
  run_prologue_bc(bc, t_scalar, x, par, par_head_base, sval);
  if constexpr (Multi) {
    if (!fill_multi_scalar_results(bc, sval, n, out, out_stride))
      return;
  } else if (!bc.result_is_vec) {
    const double val = sval[bc.result_slot];
    for (int k = 0; k < n; ++k)
      out[k] = val;
    return;
  }
  Scratch<kStackVecSlotsCap * kEvalTile> vectors(bc.max_live_vec * kEvalTile);
  double* vbuf = vectors.data();
  DotScratch dot_scratch;
  for (int off = 0; off < n; off += kEvalTile) {
    const int m = std::min(kEvalTile, n - off);
    run_loop_tile<W>(bc, t_scalar, t_vec ? t_vec + off : nullptr, d_vec + off, m, x, par,
                     par_head_base, sval, vbuf, Multi ? nullptr : out + off, dot_scratch);
    if constexpr (Multi)
      copy_multi_vector_results(bc, vbuf, m, out + off, out_stride);
  }
}

inline void eval_bc_base(const BytecodeView& bc, double t_scalar, const double* t_vec,
                         const double* d_vec, int n, const double* x, const double* par,
                         int par_head_base, double* out) {
  eval_bytecode<kEvalLanes>(bc, t_scalar, t_vec, d_vec, n, x, par, par_head_base, out);
}

inline void eval_bc_multi_base(const BytecodeView& bc, double t, const double* d, int n,
                               const double* x, const double* par, int par_head_base, double* out,
                               int out_stride) {
  eval_bytecode<kEvalLanes, true>(bc, t, nullptr, d, n, x, par, par_head_base, out, out_stride);
}

#if SM_X86_DISPATCH
__attribute__((target("avx2,fma"))) inline void eval_bc_avx2(const BytecodeView& bc,
                                                             double t_scalar, const double* t_vec,
                                                             const double* d_vec, int n,
                                                             const double* x, const double* par,
                                                             int par_head_base, double* out) {
  eval_bytecode<4>(bc, t_scalar, t_vec, d_vec, n, x, par, par_head_base, out);
}

__attribute__((target("avx2,fma"))) inline void eval_bc_multi_avx2(
    const BytecodeView& bc, double t, const double* d, int n, const double* x, const double* par,
    int par_head_base, double* out, int out_stride) {
  eval_bytecode<4, true>(bc, t, nullptr, d, n, x, par, par_head_base, out, out_stride);
}
#endif

}  // namespace detail
}  // namespace jit
}  // namespace smkov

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

inline void dispatch_bc_multi(const BytecodeView& bc, double t, const double* d, int n,
                              const double* x, const double* par, int par_head_base, double* out,
                              int out_stride) {
#if SM_X86_DISPATCH
  if (smkov::detail::cpu_has_avx2_fma()) {
    eval_bc_multi_avx2(bc, t, d, n, x, par, par_head_base, out, out_stride);
    return;
  }
#endif
  eval_bc_multi_base(bc, t, d, n, x, par, par_head_base, out, out_stride);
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

template <int Flags>
inline void jit_find_interval_1(const double* x, const double* tab, int len, double* out) {
  eval_table(OP_FIND_INTERVAL, x, 1, tab, len, out, Flags);
}
template <int Flags>
SM_JIT_TBL_ATTR inline void jit_find_interval_4(const double* x, const double* tab, int len,
                                                double* out) {
  eval_table(OP_FIND_INTERVAL, x, 4, tab, len, out, Flags);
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

// Stateless sm_multi_row_fn entry point for the portable SIMD IR interpreter.
// `par` layout: [bytecode_offset, head_0, ..., head_{P-1}, values..., bytecode...].
inline void ir_multi_row_eval(double t, const double* d, int n, const double* x, const double* par,
                              double* out, int out_stride) {
  if (n <= 0)
    return;
  const double* bc_root = par + static_cast<std::ptrdiff_t>(par[0]);
  if (bc_root[0] != kBytecodeMagic) {
    smkov::detail::fail_row(out, n);
    return;
  }
  BytecodeView v;
  if (!detail::view_one(bc_root + 2, v) || v.n_results <= 0) {
    smkov::detail::fail_row(out, n);
    return;
  }
  detail::dispatch_bc_multi(v, t, d, n, x, par, /*par_head_base=*/1, out, out_stride);
}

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
  detail::dispatch_bc_multi(*bcp, t, d, n, x, par, /*par_head_base=*/0, out, out_stride);
}

}  // namespace jit
}  // namespace smkov

#endif  // SMKOV_JIT_EVAL_H
