// Validation, dispatch, and execution of an IR table program.

#ifndef SMKOV_IR_TABLE_H
#define SMKOV_IR_TABLE_H

#include <smkov/ir/lane_ops.h>

namespace smkov {
namespace table {

// ---- the IR table interpreter -----------------------------------------------------

// Operations of an IR table program. Node i reads nodes x and y < i (unary
// operations read x); comparisons give 1 or 0, NaN when an operand is NaN;
// IR_MIN and IR_MAX give the NaN operand when there is one, as R's pmin()
// and pmax().
enum IrOp {
  IR_INPUT = 0,    // input x
  IR_LITERAL = 1,  // the node's literal
  IR_ADD = 2,
  IR_SUB = 3,
  IR_MUL = 4,
  IR_DIV = 5,
  IR_NEG = 6,
  IR_ABS = 7,
  IR_MIN = 8,
  IR_MAX = 9,
  IR_MATH = 10,  // IR_MATH + MathFunction: exp, log, log1p, expm1, sin, cos, tanh
  IR_SQRT = 17,
  IR_LT = 18,
  IR_LE = 19,
  IR_GT = 20,
  IR_GE = 21,
  IR_EQ = 22,
  IR_NE = 23,
  IR_FLOOR = 24,
  IR_CEIL = 25,
  IR_TRUNC = 26,
  IR_NOT = 27,
  IR_AND = 28,
  IR_OR = 29,
  IR_POW = 30,
  IR_MOD = 31,
  IR_IDIV = 32,
  IR_IFELSE = 33,
  // Internal peephole-fused ops (never passed in by callers; used only in Count=false):
  IR_FMA = 34,  // a * b + c
  IR_FMS = 35,  // a * b - c
  IR_FNMA = 36  // c - a * b
};

// The largest program IrTable runs.
constexpr int kIrMaxNodes = 192;

// The axes of a two-axis table (`rows` slow, `cols` fast, row-major) a
// value varies over: one value, one per row, one per column or one per
// point.
enum IrAxes { IR_UNIFORM = 0, IR_ROWS = 1, IR_COLS = 2, IR_GRID = 3 };

// One input of a program: `len` values over `axes` (IrAxes). With axes -1,
// one value or one value per table point.
struct IrInput {
  const double* v = nullptr;
  std::size_t len = 0;
  int axes = -1;
};

namespace detail {
inline bool table_unary(int op) {
  return op == IR_NEG || op == IR_ABS || op == IR_SQRT || (op >= IR_MATH && op < IR_SQRT) ||
         (op >= IR_FLOOR && op <= IR_NOT);
}

}  // namespace detail

}  // namespace table
}  // namespace smkov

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

namespace smkov {
namespace table {

// A program of `nodes` operations op[i](x[i], y[i]) with literal[i], in
// dependency order, over a table of `rows` x `cols` points (a single row of
// `size` points for the one-axis form). Each node is computed on the axes
// its inputs vary over: once for the whole table, once per row or once per
// column, or at every point. The last node is the result. Every value is the
// same whichever axes it is computed on: an operation computes one value
// from its operands' values, and vector_math() does not depend on an
// element's position.
class IrTable {
 public:
  IrTable(const int* op, const int* x, const int* y, int nodes, const double* literals,
          const IrInput* inputs, int n_inputs, int size)
      : IrTable(op, x, y, nodes, literals, inputs, n_inputs, 1, size) {}

  IrTable(const int* op, const int* x, const int* y, int nodes, const double* literals,
          const IrInput* inputs, int n_inputs, int rows, int cols)
      : nodes_(nodes), rows_(rows), cols_(cols) {
    if (nodes < 1 || nodes > kIrMaxNodes || rows < 1 || cols < 1 || n_inputs < 0)
      fail("internal: invalid table IR");
    size_ = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    std::array<int, kIrMaxNodes> input_axes_stack{};
    std::vector<int> input_axes_heap;
    int* input_axes = input_axes_stack.data();
    if (n_inputs > kIrMaxNodes) {
      input_axes_heap.assign(static_cast<std::size_t>(n_inputs), IR_UNIFORM);
      input_axes = input_axes_heap.data();
    }
    for (int j = 0; j < n_inputs; ++j) {
      const IrInput& in = inputs[j];
      int a = in.axes;
      if (a < 0)
        a = in.len == 1 ? IR_UNIFORM : IR_GRID;
      if (a > IR_GRID)
        fail("internal: invalid table IR input axes");
      if (in.len == 1)
        a = IR_UNIFORM;
      if (in.v == nullptr || in.len != extent(a))
        inputs_ok_ = false;
      input_axes[j] = a;
    }
    for (int i = 0; i < nodes; ++i) {
      Slot s{op[i], x[i], y[i], 0, IR_UNIFORM, nullptr, -1};
      if (s.op == IR_INPUT) {
        if (s.x < 0 || s.x >= n_inputs)
          fail("internal: invalid table IR input");
        s.source = inputs[s.x].v;
        s.axes = input_axes[s.x];
      } else if (s.op == IR_LITERAL) {
        s.source = literals + i;
      } else if (s.op == IR_IFELSE) {
        s.z = static_cast<int>(literals[i]);
        if (s.x < 0 || s.x >= i || s.y < 0 || s.y >= i || s.z < 0 || s.z >= i) {
          fail("internal: invalid table IR operation");
        }
        s.axes = slots_[s.x].axes | slots_[s.y].axes | slots_[s.z].axes;
      } else {
        if (s.op < IR_ADD || s.op > IR_IDIV || s.x < 0 || s.x >= i || s.y < 0 || s.y >= i) {
          fail("internal: invalid table IR operation");
        }
        s.axes = slots_[s.x].axes | (detail::table_unary(s.op) ? 0 : slots_[s.y].axes);
      }
      if (s.axes == IR_GRID && s.source == nullptr && i < nodes - 1)
        s.work_slot = n_work_slots_++;
      slots_[i] = s;
    }
    // Build a peephole-fused schedule for Count=false: fuse single-use IR_GRID
    // multiplications feeding IR_ADD/IR_SUB into one ternary IR_FMA/IR_FMS/IR_FNMA
    // pass, cutting intermediate buffer traffic and work slots.
    fused_slots_ = slots_;
    fused_skip_.fill(false);
    std::array<int, kIrMaxNodes> uses{};
    for (int i = 0; i < nodes; ++i) {
      const Slot& s = slots_[i];
      if (s.source != nullptr)
        continue;
      ++uses[s.x];
      if (!detail::table_unary(s.op))
        ++uses[s.y];
      if (s.op == IR_IFELSE)
        ++uses[s.z];
    }
    auto can_fuse_mul = [&](int idx) -> bool {
      return idx >= 0 && idx < nodes - 1 && uses[idx] == 1 && !fused_skip_[idx] &&
             fused_slots_[idx].op == IR_MUL && fused_slots_[idx].axes == IR_GRID &&
             fused_slots_[idx].source == nullptr;
    };
    for (int i = 0; i < nodes; ++i) {
      Slot& s = fused_slots_[i];
      if (s.axes != IR_GRID || s.source != nullptr)
        continue;
      if (s.op == IR_ADD) {
        if (can_fuse_mul(s.x)) {
          const Slot& m = fused_slots_[s.x];
          fused_skip_[s.x] = true;
          s.op = IR_FMA;
          s.z = s.y;
          s.x = m.x;
          s.y = m.y;
        } else if (can_fuse_mul(s.y)) {
          const Slot& m = fused_slots_[s.y];
          fused_skip_[s.y] = true;
          s.op = IR_FMA;
          s.z = s.x;
          s.x = m.x;
          s.y = m.y;
        }
      } else if (s.op == IR_SUB) {
        if (can_fuse_mul(s.x)) {
          const Slot& m = fused_slots_[s.x];
          fused_skip_[s.x] = true;
          s.op = IR_FMS;
          s.z = s.y;
          s.x = m.x;
          s.y = m.y;
        } else if (can_fuse_mul(s.y)) {
          const Slot& m = fused_slots_[s.y];
          fused_skip_[s.y] = true;
          s.op = IR_FNMA;
          s.z = s.x;
          s.x = m.x;
          s.y = m.y;
        }
      }
    }
    fused_work_slots_ = 0;
    for (int i = 0; i < nodes - 1; ++i) {
      Slot& s = fused_slots_[i];
      if (!fused_skip_[i] && s.axes == IR_GRID && s.source == nullptr) {
        s.work_slot = fused_work_slots_++;
      } else {
        s.work_slot = -1;
      }
    }
  }

  // false when an input has another number of values than its axes give:
  // the caller evaluates the function itself.
  bool inputs_ok() const {
    return inputs_ok_;
  }
  // The result is one value rather than one per point.
  bool uniform() const {
    return slots_[nodes_ - 1].axes == IR_UNIFORM;
  }
  std::size_t length() const {
    return uniform() ? 1 : size_;
  }

  // Writes length() values to out, row by row. With Count, visits[i] and
  // padding[i] (nodes values each) gain the values node i computed, padding
  // lanes included, and the padding alone. false when the result has a
  // missing value: the caller evaluates the function itself.
  template <bool Count>
  bool run(double* out, double* visits = nullptr, double* padding = nullptr,
           int threads = 1) const {
    if (!inputs_ok_)
      fail("internal: table IR inputs of the wrong length");
    // the nodes on fewer than both axes, each over its own axes
    std::array<std::size_t, kIrMaxNodes> start{};
    std::size_t total = 0;
    for (int i = 0; i < nodes_; ++i) {
      const Slot& s = slots_[i];
      if (s.source == nullptr && s.axes != IR_GRID) {
        start[i] = total;
        total += extent(s.axes);
      }
    }
    std::vector<double> small(total);
    std::array<const double*, kIrMaxNodes> values{};
    for (int i = 0; i < nodes_; ++i) {
      const Slot& s = slots_[i];
      if (s.source != nullptr) {
        values[i] = s.source;
      } else if (s.axes != IR_GRID) {
        double* dest = small.data() + start[i];
        values[i] = dest;
        const int n = static_cast<int>(extent(s.axes));
        // a unary operation reads its operand twice
        const int y = detail::table_unary(s.op) ? s.x : s.y;
        const int z = s.op == IR_IFELSE ? s.z : y;
        const int width = compute(s, dest, values[s.x], step(s.x, s.axes), values[y],
                                  step(y, s.axes), values[z], step(z, s.axes), n);
        if constexpr (Count)
          tally(visits, padding, i, n, width);
      }
    }
    const Slot& last = slots_[nodes_ - 1];
    if (last.axes != IR_GRID) {
      const double* result = values[nodes_ - 1];
      if (last.axes == IR_UNIFORM) {
        out[0] = result[0];
        return !std::isnan(out[0]);
      }
      if (last.axes == IR_ROWS) {
        for (int r = 0; r < rows_; ++r) {
          if (std::isnan(result[r]))
            return false;
          std::fill_n(out + static_cast<std::size_t>(r) * cols_, cols_, result[r]);
        }
      } else {
        for (int c = 0; c < cols_; ++c)
          if (std::isnan(result[c]))
            return false;
        for (int r = 0; r < rows_; ++r) {
          std::copy_n(result, cols_, out + static_cast<std::size_t>(r) * cols_);
        }
      }
      return true;
    }
    if constexpr (!Count) {
      // Only parallelise IR table evaluation across rows when the expression
      // contains expensive elementary math (exp/log/sin/cos/tanh/sqrt) on a
      // grid large enough to amortise OpenMP fork/join and page-fault costs.
      // Pure arithmetic tables are memory-bandwidth bound and run faster on
      // one AVX2 thread without multi-thread page-fault contention.
      bool has_math = false;
      for (int i = 0; i < nodes_; ++i) {
        const Slot& s = slots_[i];
        if (s.axes == IR_GRID && ((s.op >= IR_MATH && s.op <= IR_SQRT) || s.op == IR_POW)) {
          has_math = true;
          break;
        }
      }
      if (has_math && threads > 1 && size_ >= 16384 && rows_ >= 4) {
        const int max_useful = static_cast<int>(size_ / 16384);
        const int team = std::max(1, std::min({threads, rows_ / 2, max_useful}));
        if (team > 1) {
          std::atomic<int> bad{0};
          smkov::threading::run_team(team, [this, out, &values, &bad](int tid, int nt) {
            const int r_beg = static_cast<int>(static_cast<long long>(rows_) * tid / nt);
            const int r_end = static_cast<int>(static_cast<long long>(rows_) * (tid + 1) / nt);
            if (r_end > r_beg &&
                !run_rows<false>(r_beg, r_end, out, values.data(), nullptr, nullptr)) {
              bad.store(1, std::memory_order_relaxed);
            }
          });
          return bad.load(std::memory_order_relaxed) == 0;
        }
      }
    }
    return run_rows<Count>(0, rows_, out, values.data(), visits, padding);
  }

 private:
  struct Slot {
    int op;
    int x;
    int y;
    int z;
    int axes;
    const double* source;
    int work_slot;
  };

  template <bool Count>
  bool run_rows(int r_beg, int r_end, double* out, const double* const* values, double* visits,
                double* padding) const {
    // Process one row (or chunk of a row) when cols_ >= 16 so IR_COLS and
    // IR_ROWS operands read directly without copying or integer division.
    // Pack multiple short rows only when cols_ < 16.
    const int block = 256;
    const auto& prog = Count ? slots_ : fused_slots_;
    const int n_work = Count ? n_work_slots_ : fused_work_slots_;
    const Slot& last = prog[nodes_ - 1];
    std::vector<double> work(static_cast<std::size_t>(n_work) * block);
    const int whole_rows = cols_ < 16 ? block / cols_ : 0;
    std::vector<double> spread(whole_rows > 1 ? static_cast<std::size_t>(nodes_) * block : 0);
    std::array<int, kIrMaxNodes> spread_at;
    spread_at.fill(-1);
    std::array<const double*, kIrMaxNodes> at{};
    std::size_t offset = static_cast<std::size_t>(r_beg) * cols_;
    const std::size_t end = static_cast<std::size_t>(r_end) * cols_;
    int blocks = 0;
    for (; offset < end; ++blocks) {
      const int r0 = static_cast<int>(offset / cols_);
      const int c0 = static_cast<int>(offset % cols_);
      const int n_rows = whole_rows ? std::min(whole_rows, r_end - r0) : 1;
      const int count = whole_rows ? n_rows * cols_ : std::min(block, cols_ - c0);
      const bool one_row = whole_rows == 0 || n_rows == 1;
      // the value of node j at the block's points, with its step
      const auto operand = [&](int j, int& stride) -> const double* {
        const Slot& s = slots_[j];
        stride = s.axes == IR_UNIFORM ? 0 : 1;
        if (s.axes == IR_UNIFORM)
          return values[j];
        if (s.axes == IR_GRID)
          return at[j];
        if (one_row) {
          if (s.axes == IR_COLS)
            return values[j] + c0;
          stride = 0;
          return values[j] + r0;
        }
        double* buf = spread.data() + static_cast<std::size_t>(j) * block;
        if (spread_at[j] != blocks) {
          spread_at[j] = blocks;
          if (s.axes == IR_COLS) {
            for (int r = 0; r < n_rows; ++r) {
              std::copy_n(values[j], cols_, buf + static_cast<std::size_t>(r) * cols_);
            }
          } else {
            for (int r = 0; r < n_rows; ++r) {
              std::fill_n(buf + static_cast<std::size_t>(r) * cols_, cols_, values[j][r0 + r]);
            }
          }
        }
        return buf;
      };
      for (int i = 0; i < nodes_; ++i) {
        if constexpr (!Count) {
          if (fused_skip_[i])
            continue;
        }
        const Slot& s = prog[i];
        if (s.axes != IR_GRID)
          continue;
        if (s.source != nullptr) {
          at[i] = s.source + offset;
          continue;
        }
        double* dest = i == nodes_ - 1
                           ? out + offset
                           : work.data() + static_cast<std::size_t>(s.work_slot) * block;
        at[i] = dest;
        int da = 0;
        int db = 0;
        int dc = 0;
        const double* a = operand(s.x, da);
        const bool unary = detail::table_unary(s.op);
        const double* b = unary ? a : operand(s.y, db);
        if (unary)
          db = da;
        const bool ternary = s.op == IR_IFELSE || (s.op >= IR_FMA && s.op <= IR_FNMA);
        const double* c = ternary ? operand(s.z, dc) : b;
        if (!ternary)
          dc = db;
        const int width = compute(s, dest, a, da, b, db, c, dc, count);
        if constexpr (Count)
          tally(visits, padding, i, count, width);
      }
      if (last.source != nullptr)
        std::copy_n(at[nodes_ - 1], count, out + offset);
      if (has_nan(out + offset, count))
        return false;
      offset += static_cast<std::size_t>(count);
    }
    return true;
  }

  static bool has_nan(const double* p, int n) {
#if SM_X86_DISPATCH
    if (smkov::detail::cpu_has_avx2_fma())
      return detail::ir_has_nan_avx2(p, n);
#endif
    return detail::ir_has_nan_base(p, n);
  }

  std::size_t extent(int axes) const {
    return axes == IR_UNIFORM ? 1 : axes == IR_ROWS ? rows_ : axes == IR_COLS ? cols_ : size_;
  }
  // the step of operand j in a node over `axes` (its own or fewer)
  int step(int j, int axes) const {
    return slots_[j].axes == axes ? 1 : 0;
  }

  // op(a, b) over n values; the number of values computed together
  static int compute(const Slot& s, double* dest, const double* a, int da, const double* b, int db,
                     const double* c, int dc, int n) {
    if (s.op >= IR_MATH && s.op < IR_SQRT)
      return vector_math(a, dest, n, s.op - IR_MATH);
    const bool ternary = s.op >= IR_IFELSE;
#if SM_X86_DISPATCH
    if (smkov::detail::cpu_has_avx2_fma()) {
      if (ternary)
        detail::ir_tern_avx2(s.op, dest, a, da, b, db, c, dc, n);
      else
        detail::ir_arith_avx2(s.op, dest, a, da, b, db, n);
      return 1;
    }
#endif
    if (ternary)
      detail::ir_tern_base(s.op, dest, a, da, b, db, c, dc, n);
    else
      detail::ir_arith_base(s.op, dest, a, da, b, db, n);
    return 1;
  }

  static void tally(double* visits, double* padding, int i, int n, int width) {
    const int physical = ((n + width - 1) / width) * width;
    visits[i] += physical;
    padding[i] += physical - n;
  }

  int nodes_;
  int rows_;
  int cols_;
  int n_work_slots_ = 0;
  int fused_work_slots_ = 0;
  std::size_t size_ = 0;
  bool inputs_ok_ = true;
  std::array<Slot, kIrMaxNodes> slots_{};
  std::array<Slot, kIrMaxNodes> fused_slots_{};
  std::array<bool, kIrMaxNodes> fused_skip_{};
};

}  // namespace table
}  // namespace smkov

#endif  // SMKOV_IR_TABLE_H
