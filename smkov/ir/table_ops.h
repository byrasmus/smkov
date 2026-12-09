// Operations and input layout of the IR table interpreter.

#ifndef SMKOV_DETAIL_IR_TABLE_OPS_H
#define SMKOV_DETAIL_IR_TABLE_OPS_H

#include <smkov/ir/tabulate_math.h>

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

#endif  // SMKOV_DETAIL_IR_TABLE_OPS_H
