// SIMD execution of bytecode tiles.

#ifndef SMKOV_JIT_DETAIL_EVAL_SIMD_H
#define SMKOV_JIT_DETAIL_EVAL_SIMD_H

#include <cstring>

#include <smkov/jit/eval_scalar.h>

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
      case OP_INTERP: {
        const double* ap = slot_ptr(a);
        const double* tp = bc.base + static_cast<std::ptrdiff_t>(bc.tables_off[b]);
        const int par_idx = static_cast<int>(tp[0]);
        const int par_off = static_cast<int>(tp[1]);
        const int len = static_cast<int>(tp[2]);
        if (par_idx >= 0) {
          const double* tab =
              par + static_cast<std::ptrdiff_t>(par[par_head_base + par_idx]) + par_off;
          eval_table(op, ap, m, tab, len, dp);
        } else {
          const bool vec_elems = static_cast<int>(tp[3]) != 0;
          const int ne = static_cast<int>(tp[4]);
          const double* slots = tp + 5;
          Scratch<64> tab(ne);
          if (!vec_elems) {
            for (int e = 0; e < ne; ++e)
              tab.data()[e] = sval[static_cast<int>(slots[e])];
            eval_table(op, ap, m, tab.data(), ne, dp);
          } else {
            for (int j = 0; j < m; ++j) {
              for (int e = 0; e < ne; ++e)
                tab.data()[e] = slot_ptr(static_cast<int>(slots[e]))[j];
              eval_table(op, ap + j, 1, tab.data(), ne, dp + j);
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

SM_INLINE bool fill_multi_scalar_results(const IrProgram& prog, const double* sval, int n,
                                         double* out, int out_stride) {
  bool any_vec = false;
  for (std::size_t result = 0; result < prog.result_slots.size(); ++result) {
    if (prog.result_is_vecs[result]) {
      any_vec = true;
    } else {
      double* row = out + static_cast<std::ptrdiff_t>(result) * out_stride;
      std::fill_n(row, n, sval[prog.result_slots[result]]);
    }
  }
  return any_vec;
}

SM_INLINE void copy_multi_vector_results(const IrProgram& prog, const double* vbuf, int n,
                                         double* out, int out_stride) {
  for (std::size_t result = 0; result < prog.result_slots.size(); ++result) {
    if (prog.result_is_vecs[result]) {
      const auto slot = static_cast<std::size_t>(prog.vec_phys[prog.result_slots[result]]);
      std::copy_n(vbuf + slot * kEvalTile, n,
                  out + static_cast<std::ptrdiff_t>(result) * out_stride);
    }
  }
}

template <int W, bool Multi = false>
SM_INLINE void eval_bytecode(const BytecodeView& bc, double t_scalar, const double* t_vec,
                             const double* d_vec, int n, const double* x, const double* par,
                             int par_head_base, double* out, const IrProgram* prog = nullptr,
                             int out_stride = 0) {
  if (n <= 0)
    return;
  Scratch<kStackScalarCap> scalars(bc.n_scalar);
  double* sval = scalars.data();
  run_prologue_bc(bc, t_scalar, x, par, par_head_base, sval);
  if constexpr (Multi) {
    if (!fill_multi_scalar_results(*prog, sval, n, out, out_stride))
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
      copy_multi_vector_results(*prog, vbuf, m, out + off, out_stride);
  }
}

inline void eval_bc_base(const BytecodeView& bc, double t_scalar, const double* t_vec,
                         const double* d_vec, int n, const double* x, const double* par,
                         int par_head_base, double* out) {
  eval_bytecode<kEvalLanes>(bc, t_scalar, t_vec, d_vec, n, x, par, par_head_base, out);
}

inline void eval_bc_multi_base(const IrProgram& prog, const BytecodeView& bc, double t,
                               const double* d, int n, const double* x, const double* par,
                               double* out, int out_stride) {
  eval_bytecode<kEvalLanes, true>(bc, t, nullptr, d, n, x, par, 0, out, &prog, out_stride);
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
    const IrProgram& prog, const BytecodeView& bc, double t, const double* d, int n,
    const double* x, const double* par, double* out, int out_stride) {
  eval_bytecode<4, true>(bc, t, nullptr, d, n, x, par, 0, out, &prog, out_stride);
}
#endif

}  // namespace detail
}  // namespace jit
}  // namespace smkov

#endif  // SMKOV_JIT_DETAIL_EVAL_SIMD_H
