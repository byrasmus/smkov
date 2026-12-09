// Instruction and workspace types for lowered IR.

#ifndef SMKOV_JIT_DETAIL_PROGRAM_TYPES_H
#define SMKOV_JIT_DETAIL_PROGRAM_TYPES_H

#include <smkov/base/error.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <smkov/ir/ir.h>
#include <smkov/ir/opt.h>

namespace smkov {
namespace jit {

// Operations of a lowered IR program.
enum Op : std::uint8_t {
  OP_CONST = 0,   // dst = consts[a]
  OP_T = 1,       // dst = t (scalar in row mode, vector in points mode)
  OP_D = 2,       // dst = d (vector)
  OP_DATA = 3,    // dst = x[a] (scalar)
  OP_PARAM = 4,   // dst = par[(ptrdiff_t)par[par_off + a] + b] (scalar)
  OP_ADD = 5,     // dst = a + b
  OP_SUB = 6,     // dst = a - b
  OP_MUL = 7,     // dst = a * b
  OP_DIV = 8,     // dst = a / b
  OP_NEG = 9,     // dst = -a
  OP_ABS = 10,    // dst = |a|
  OP_SQRT = 11,   // dst = sqrt(a)
  OP_FMA = 12,    // dst = a * b + c
  OP_FMS = 13,    // dst = a * b - c
  OP_FNMA = 14,   // dst = c - a * b
  OP_EXP = 15,    // dst = exp(a)
  OP_EXPM1 = 16,  // dst = expm1(a)
  OP_LOG = 17,    // dst = log(a)
  OP_LOG1P = 18,  // dst = log1p(a)
  OP_SIN = 19,    // dst = sin(a)
  OP_COS = 20,    // dst = cos(a)
  OP_TANH = 21,   // dst = tanh(a)
  OP_POW = 22,    // dst = pow(a, b)
  OP_FLOOR = 23,  // dst = floor(a)
  OP_CEIL = 24,   // dst = ceil(a)
  OP_TRUNC = 25,  // dst = trunc(a)
  OP_MIN = 26,    // dst = pmin(a, b) (NaN-propagating)
  OP_MAX = 27,    // dst = pmax(a, b) (NaN-propagating)
  OP_MOD = 28,    // dst = R %% (a, b)
  OP_IDIV = 29,   // dst = R %/% (a, b)
  OP_LT = 30,     // dst = (a < b) ? 1 : 0 (NaN if either NaN)
  OP_LE = 31,
  OP_GT = 32,
  OP_GE = 33,
  OP_EQ = 34,
  OP_NE = 35,
  OP_NOT = 36,           // R !a
  OP_AND = 37,           // R a & b (three-valued)
  OP_OR = 38,            // R a | b (three-valued)
  OP_IFELSE = 39,        // R ifelse(a, b, c)
  OP_BROADCAST = 40,     // dst_vec = broadcast(scalar[a])
  OP_DOT_SPAN = 41,      // dst = dot(dot_spans[a]) (scalar or vector)
  OP_LOOKUP = 42,        // dst = sm_lookup(table_spans[b], a)
  OP_INTERP = 43,        // dst = sm_interp(table_spans[b], a)
  OP_STAGE_TIME = 44,    // dst = sm_lookup(time_tab(a)+1, t_idx, time_tab(a)[0])
  OP_STAGE_DUR = 45,     // dst = stage_load(dur_tab(a)+1, d_idx, dur_tab(a)[0])
  OP_STAGE_SCALAR = 46,  // dst = sm_lookup(tab(a)+3, t_idx*sn + x[b]*sb, len)
  OP_STAGE_ROW = 47      // dst = stage_load(tab(a)+3+off(t_idx,x[b]), d_idx, nk(c))
};

using smkov::ir::StageConfig;

struct Inst {
  Op op = OP_CONST;
  int dst = -1;  // virtual SSA slot (scalar index in prologue, vector index in loop)
  int a = -1;
  int b = -1;
  int c = -1;
};

// Dot product against a contiguous parameter span:
//   sum_j args[j] * par[(ptrdiff_t)par[par_base + par_idx] + par_offset + j] + init
// Used for neural-net dense layers and polynomial coefficient vectors so large
// parameter blocks do not expand into hundreds of OP_PARAM instructions.
struct DotSpan {
  int par_idx = 0;           // index into param_names
  int par_offset = 0;        // 0-based start offset inside that parameter vector
  int init_slot = -1;        // optional scalar slot added to sum (-1 for 0.0)
  std::vector<int> args;     // virtual slots (scalar in prologue, vector in loop)
  std::vector<int> offsets;  // element offsets inside parameter vector (same length as args)
};

// Lookup/interpolation table: either a contiguous parameter span (par_idx >= 0)
// or a list of evaluated virtual slots (par_idx < 0).
struct TableSpan {
  int par_idx = -1;
  int par_offset = 0;
  int len = 0;
  bool vec_elems = false;  // when par_idx < 0: true if elem_slots are vector slots
  std::vector<int> elem_slots;
};

// Stride (in doubles) between adjacent covariates in transposed x-batch SoA tiles.
constexpr int kXBatchTile = 64;

struct IrProgram {
  bool ok = false;
  bool points_mode = false;   // false: row_fn(t scalar, d vec); true: points_fn(t vec, d vec)
  bool x_batch_mode = false;  // true: x_batch_fn(0, x_soa, n, x, par, out) vectorises across x
  bool uses_t = false;
  bool uses_d = false;
  bool result_is_vec = false;
  int result_slot = -1;  // virtual slot for single-output (result_slots[0])
  std::vector<int> result_slots;
  std::vector<char> result_is_vecs;
  int n_data = 0;
  int n_params = 0;
  int n_scalar = 0;
  int n_vec = 0;
  int max_live_vec = 0;  // physical vector slots needed after liveness reuse
  std::vector<double> consts;
  std::vector<Inst> prologue;
  std::vector<Inst> loop;
  std::vector<DotSpan> scalar_dots;
  std::vector<DotSpan> vec_dots;
  std::vector<TableSpan> tables;
  // Physical slot assignment for each virtual vector slot (0..max_live_vec-1)
  // and last loop-instruction index where each virtual vector slot is read.
  std::vector<int> vec_phys;
  std::vector<int> vec_last_use;
};

}  // namespace jit
}  // namespace smkov

#endif  // SMKOV_JIT_DETAIL_PROGRAM_TYPES_H
