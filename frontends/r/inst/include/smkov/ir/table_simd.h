// Pointwise arithmetic of IR table instructions.

#ifndef SMKOV_DETAIL_IR_TABLE_SIMD_H
#define SMKOV_DETAIL_IR_TABLE_SIMD_H

#include <smkov/ir/table_ops.h>
#include <smkov/ir/lane_ops.h>

namespace smkov {
namespace table {
namespace detail {

// Keep a product rounded before it is added to or subtracted from something.
// A value is then the same whether a node is fused with its product or not,
// whichever axes it is computed on, and with or without FMA instructions.
SM_INLINE double rounded(double x) {
#if defined(__SSE2__)
  __asm__("" : "+x"(x));
#elif defined(__aarch64__)
  __asm__("" : "+w"(x));
#elif defined(__GNUC__) || defined(__clang__)
  __asm__("" : "+m"(x));
#endif
  return x;
}

#if SM_HAVE_SIMD
template <int W>
SM_INLINE smkov::simd::pack<W> rounded(smkov::simd::pack<W> p) {
#if defined(__SSE2__)
  __asm__("" : "+x"(p.v));
#elif defined(__aarch64__)
  __asm__("" : "+w"(p.v));
#elif defined(__GNUC__) || defined(__clang__)
  __asm__("" : "+m"(p.v));
#endif
  return p;
}
#endif

// The NaN operand when there is one, and the first of two equal operands.
struct TableMin {
  template <class R>
  SM_INLINE R operator()(const R& a, const R& b) const {
    return sm::select(b < a || b != b, b, a);
  }
};
struct TableMax {
  template <class R>
  SM_INLINE R operator()(const R& a, const R& b) const {
    return sm::select(b > a || b != b, b, a);
  }
};
// sm_r_ops::mod() and intdiv() with rounded products.
struct TableMod {
  template <class R>
  SM_INLINE R operator()(const R& a, const R& b) const {
    const R rest = a - rounded(sm::floor(a / b) * b);
    return rest - rounded(sm::floor(rest / b) * b);
  }
};
struct TableIntDiv {
  template <class R>
  SM_INLINE R operator()(const R& a, const R& b) const {
    const R q = a / b;
    const R rest = a - rounded(sm::floor(q) * b);
    return sm::select(b == 0.0, q, sm::floor(q) + sm::floor(rest / b));
  }
};
struct TableMulAdd {
  template <class R>
  SM_INLINE R operator()(const R& a, const R& b, const R& c) const {
    return rounded(a * b) + c;
  }
};
struct TableMulSub {
  template <class R>
  SM_INLINE R operator()(const R& a, const R& b, const R& c) const {
    return rounded(a * b) - c;
  }
};
struct TableNegMulAdd {
  template <class R>
  SM_INLINE R operator()(const R& a, const R& b, const R& c) const {
    return c - rounded(a * b);
  }
};
struct Square {
  template <class R>
  SM_INLINE R operator()(const R& a) const {
    return a * a;
  }
};
struct Reciprocal {
  template <class R>
  SM_INLINE R operator()(const R& a) const {
    return 1.0 / a;
  }
};
struct ReciprocalSquare {
  template <class R>
  SM_INLINE R operator()(const R& a) const {
    return 1.0 / (a * a);
  }
};

// a^b, with a constant exponent of -2, -1, 0, 1 or 2 written out.
template <int W>
SM_INLINE void table_pow(double* __restrict__ dest, const double* a, int da, const double* b,
                         int db, int n) {
  if (db)
    lanes::map_binary<W>(dest, n, lanes::Pow(), a, da, b, db);
  else if (b[0] == 0.0)
    lanes::fill<W>(dest, n, 1.0);
  else if (b[0] == 1.0)
    lanes::map_unary<W>(dest, n, lanes::Copy(), a, da);
  else if (b[0] == 2.0)
    lanes::map_unary<W>(dest, n, Square(), a, da);
  else if (b[0] == -1.0)
    lanes::map_unary<W>(dest, n, Reciprocal(), a, da);
  else if (b[0] == -2.0)
    lanes::map_unary<W>(dest, n, ReciprocalSquare(), a, da);
  else
    lanes::map_binary<W>(dest, n, lanes::Pow(), a, da, b, db);
}

// dest[i] = op(a[i * da], b[i * db]) for i < n. Every operation is IEEE-754
// double arithmetic lane by lane, so the result does not depend on W.
template <int W>
SM_INLINE void ir_arith(int op, double* __restrict__ dest, const double* a, int da, const double* b,
                        int db, int n) {
  using namespace lanes;
  switch (op) {
    case IR_ADD:
      return map_binary<W>(dest, n, Add(), a, da, b, db);
    case IR_SUB:
      return map_binary<W>(dest, n, Sub(), a, da, b, db);
    case IR_MUL:
      return map_binary<W>(dest, n, Mul(), a, da, b, db);
    case IR_DIV:
      return map_binary<W>(dest, n, Div(), a, da, b, db);
    case IR_NEG:
      return map_unary<W>(dest, n, Neg(), a, da);
    case IR_ABS:
      return map_unary<W>(dest, n, Abs(), a, da);
    case IR_MIN:
      return map_binary<W>(dest, n, TableMin(), a, da, b, db);
    case IR_MAX:
      return map_binary<W>(dest, n, TableMax(), a, da, b, db);
    case IR_SQRT:
      return map_unary<W>(dest, n, Sqrt(), a, da);
    case IR_LT:
      return map_binary<W>(dest, n, Less(), a, da, b, db);
    case IR_LE:
      return map_binary<W>(dest, n, LessEqual(), a, da, b, db);
    case IR_GT:
      return map_binary<W>(dest, n, Greater(), a, da, b, db);
    case IR_GE:
      return map_binary<W>(dest, n, GreaterEqual(), a, da, b, db);
    case IR_EQ:
      return map_binary<W>(dest, n, Equal(), a, da, b, db);
    case IR_NE:
      return map_binary<W>(dest, n, NotEqual(), a, da, b, db);
    case IR_FLOOR:
      return map_unary<W>(dest, n, Floor(), a, da);
    case IR_CEIL:
      return map_unary<W>(dest, n, Ceil(), a, da);
    case IR_TRUNC:
      return map_unary<W>(dest, n, Trunc(), a, da);
    case IR_NOT:
      return map_unary<W>(dest, n, Not(), a, da);
    case IR_AND:
      return map_binary<W>(dest, n, And(), a, da, b, db);
    case IR_OR:
      return map_binary<W>(dest, n, Or(), a, da, b, db);
    case IR_POW:
      return table_pow<W>(dest, a, da, b, db, n);
    case IR_MOD:
      return map_binary<W>(dest, n, TableMod(), a, da, b, db);
    case IR_IDIV:
      return map_binary<W>(dest, n, TableIntDiv(), a, da, b, db);
    default:
      break;
  }
}

// As ir_arith() for IR_IFELSE and the fused IR_FMA, IR_FMS and IR_FNMA.
template <int W>
SM_INLINE void ir_tern(int op, double* __restrict__ dest, const double* a, int da, const double* b,
                       int db, const double* c, int dc, int n) {
  using namespace lanes;
  switch (op) {
    case IR_IFELSE:
      return map_ternary<W>(dest, n, IfElse(), a, da, b, db, c, dc);
    case IR_FMA:
      return map_ternary<W>(dest, n, TableMulAdd(), a, da, b, db, c, dc);
    case IR_FMS:
      return map_ternary<W>(dest, n, TableMulSub(), a, da, b, db, c, dc);
    case IR_FNMA:
      return map_ternary<W>(dest, n, TableNegMulAdd(), a, da, b, db, c, dc);
    default:
      break;
  }
}

template <int W>
SM_INLINE bool ir_has_nan(const double* p, int n) {
  int i = 0;
#if SM_HAVE_SIMD
  for (; i + W <= n; i += W) {
    const auto v = smkov::simd::pack<W>::load(p + i);
    if (__builtin_expect(smkov::simd::any(v != v), 0))
      return true;
  }
#endif
  for (; i < n; ++i) {
    if (std::isnan(p[i]))
      return true;
  }
  return false;
}

#if SM_HAVE_SIMD
constexpr int kTableLanes = SM_NATIVE_WIDTH;
#else
constexpr int kTableLanes = 1;
#endif

SM_FLATTEN inline void ir_arith_base(int op, double* dest, const double* a, int da, const double* b,
                                     int db, int n) {
  ir_arith<kTableLanes>(op, dest, a, da, b, db, n);
}
SM_FLATTEN inline void ir_tern_base(int op, double* dest, const double* a, int da, const double* b,
                                    int db, const double* c, int dc, int n) {
  ir_tern<kTableLanes>(op, dest, a, da, b, db, c, dc, n);
}
SM_FLATTEN inline bool ir_has_nan_base(const double* p, int n) {
  return ir_has_nan<kTableLanes>(p, n);
}
#if SM_X86_DISPATCH
#define SM_TABLE_AVX2 __attribute__((target("avx2,fma"), flatten)) inline
SM_TABLE_AVX2 void ir_arith_avx2(int op, double* dest, const double* a, int da, const double* b,
                                 int db, int n) {
  ir_arith<4>(op, dest, a, da, b, db, n);
}
SM_TABLE_AVX2 void ir_tern_avx2(int op, double* dest, const double* a, int da, const double* b,
                                int db, const double* c, int dc, int n) {
  ir_tern<4>(op, dest, a, da, b, db, c, dc, n);
}
SM_TABLE_AVX2 bool ir_has_nan_avx2(const double* p, int n) {
  return ir_has_nan<4>(p, n);
}
#undef SM_TABLE_AVX2
#endif

}  // namespace detail
}  // namespace table
}  // namespace smkov

#endif  // SMKOV_DETAIL_IR_TABLE_SIMD_H
