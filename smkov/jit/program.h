// smkov IR lowering for in-process row/points evaluation and JIT compilation.
//
// Lowers any smkov::ir::Graph (IR contract v2) into a flat, hoisted 3-address
// SSA program (IrProgram):
//   * prologue instructions compute duration-independent (row mode) or
//     time+duration-independent (points mode) subexpressions once in scalar
//     FP64;
//   * loop instructions compute varying subexpressions in SIMD packs with
//     peephole FMA fusion, whole-power lowering, mixed-axis dot splitting and
//     contiguous parameter-span dot/lookup/interp descriptors;
//   * linear-scan liveness assigns compact physical vector slots for both the
//     portable SIMD interpreter and the machine-code JIT.
//
// Also encodes/decodes an IrProgram pair (row + points) into finite IEEE-754
// doubles so the stateless pure-C++ sm_row_fn / sm_points_fn fallback can read
// its program directly from `par` with zero global state.

#ifndef SMKOV_JIT_PROGRAM_H
#define SMKOV_JIT_PROGRAM_H

#include <smkov/base/error.h>
#include <smkov/base/fastmath.h>
#include <smkov/ir/lowering.h>
#include <smkov/ir/opt.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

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
  OP_STAGE_ROW = 47,     // dst = stage_load(tab(a)+3+off(t_idx,x[b]), d_idx, nk(c))
  OP_TABLE_LEN = 48,     // dst = par[par_off + a + 1] - par[par_off + a] (scalar)
  OP_FIND_INTERVAL = 49  // dst = sm_find_interval(table_spans[b], a, flags = c)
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
  bool padded_grid = false;   // JIT only: padded d followed by columns of precomputed values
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

namespace smkov {
namespace jit {

// ---- stateless bytecode encoding (finite IEEE-754 doubles in `par`) ---------

// Magic tag identifying an encoded IrProgram pair in `par`.
constexpr double kBytecodeMagic = 197382461.0;

// Zero-allocation read-only view over an encoded IrProgram in `par`.
struct BytecodeView {
  bool points_mode = false;
  bool result_is_vec = false;
  int result_slot = 0;
  int n_scalar = 0;
  int n_vec = 0;
  int max_live_vec = 0;
  int n_consts = 0;
  int n_prologue = 0;
  int n_loop = 0;
  int n_scalar_dots = 0;
  int n_vec_dots = 0;
  int n_tables = 0;
  int n_results = 0;
  const double* base = nullptr;
  const double* consts = nullptr;
  const double* prologue = nullptr;  // n_prologue * 5
  const double* loop = nullptr;      // n_loop * 5
  const double* vec_phys = nullptr;  // n_vec
  const double* result_slots = nullptr;
  const double* result_is_vecs = nullptr;
  const double* scalar_dots_off = nullptr;
  const double* vec_dots_off = nullptr;
  const double* tables_off = nullptr;
};

namespace detail {

inline void push_int(std::vector<double>& out, int v) {
  out.push_back(static_cast<double>(v));
}

inline void encode_one(const IrProgram& p, std::vector<double>& out) {
  const std::size_t start = out.size();
  push_int(out, p.points_mode ? 1 : 0);
  push_int(out, p.result_is_vec ? 1 : 0);
  push_int(out, p.result_slot);
  push_int(out, p.n_scalar);
  push_int(out, p.n_vec);
  push_int(out, p.max_live_vec);
  push_int(out, static_cast<int>(p.consts.size()));
  push_int(out, static_cast<int>(p.prologue.size()));
  push_int(out, static_cast<int>(p.loop.size()));
  push_int(out, static_cast<int>(p.scalar_dots.size()));
  push_int(out, static_cast<int>(p.vec_dots.size()));
  push_int(out, static_cast<int>(p.tables.size()));
  push_int(out, static_cast<int>(p.result_slots.size()));
  for (double c : p.consts)
    out.push_back(c);
  for (const auto& in : p.prologue) {
    push_int(out, static_cast<int>(in.op));
    push_int(out, in.dst);
    push_int(out, in.a);
    push_int(out, in.b);
    push_int(out, in.c);
  }
  for (const auto& in : p.loop) {
    push_int(out, static_cast<int>(in.op));
    push_int(out, in.dst);
    push_int(out, in.a);
    push_int(out, in.b);
    push_int(out, in.c);
  }
  for (int ph : p.vec_phys)
    push_int(out, ph);
  for (int slot : p.result_slots)
    push_int(out, slot);
  for (bool is_vec : p.result_is_vecs)
    push_int(out, is_vec ? 1 : 0);
  const std::size_t sd_off_pos = out.size();
  for (std::size_t i = 0; i < p.scalar_dots.size(); ++i)
    push_int(out, 0);
  const std::size_t vd_off_pos = out.size();
  for (std::size_t i = 0; i < p.vec_dots.size(); ++i)
    push_int(out, 0);
  const std::size_t tb_off_pos = out.size();
  for (std::size_t i = 0; i < p.tables.size(); ++i)
    push_int(out, 0);

  auto write_dots = [&](const std::vector<DotSpan>& ds, std::size_t off_pos) {
    for (std::size_t i = 0; i < ds.size(); ++i) {
      out[off_pos + i] = static_cast<double>(out.size() - start);
      const auto& d = ds[i];
      push_int(out, d.par_idx);
      push_int(out, d.par_offset);
      push_int(out, d.init_slot);
      push_int(out, static_cast<int>(d.args.size()));
      for (int s : d.args)
        push_int(out, s);
      for (int o : d.offsets)
        push_int(out, o);
    }
  };
  write_dots(p.scalar_dots, sd_off_pos);
  write_dots(p.vec_dots, vd_off_pos);
  for (std::size_t i = 0; i < p.tables.size(); ++i) {
    out[tb_off_pos + i] = static_cast<double>(out.size() - start);
    const auto& ts = p.tables[i];
    push_int(out, ts.par_idx);
    push_int(out, ts.par_offset);
    push_int(out, ts.len);
    push_int(out, ts.vec_elems ? 1 : 0);
    push_int(out, static_cast<int>(ts.elem_slots.size()));
    for (int s : ts.elem_slots)
      push_int(out, s);
  }
}

inline bool view_one(const double* p, BytecodeView& v) {
  v.base = p;
  v.points_mode = static_cast<int>(p[0]) != 0;
  v.result_is_vec = static_cast<int>(p[1]) != 0;
  v.result_slot = static_cast<int>(p[2]);
  v.n_scalar = static_cast<int>(p[3]);
  v.n_vec = static_cast<int>(p[4]);
  v.max_live_vec = static_cast<int>(p[5]);
  v.n_consts = static_cast<int>(p[6]);
  v.n_prologue = static_cast<int>(p[7]);
  v.n_loop = static_cast<int>(p[8]);
  v.n_scalar_dots = static_cast<int>(p[9]);
  v.n_vec_dots = static_cast<int>(p[10]);
  v.n_tables = static_cast<int>(p[11]);
  v.n_results = static_cast<int>(p[12]);
  if (v.n_scalar < 0 || v.n_vec < 0 || v.max_live_vec < 0 || v.n_consts < 0 || v.n_prologue < 0 ||
      v.n_loop < 0 || v.n_scalar_dots < 0 || v.n_vec_dots < 0 || v.n_tables < 0 ||
      v.n_results < 0) {
    return false;
  }
  const double* cur = p + 13;
  v.consts = cur;
  cur += v.n_consts;
  v.prologue = cur;
  cur += static_cast<std::ptrdiff_t>(v.n_prologue) * 5;
  v.loop = cur;
  cur += static_cast<std::ptrdiff_t>(v.n_loop) * 5;
  v.vec_phys = cur;
  cur += v.n_vec;
  v.result_slots = cur;
  cur += v.n_results;
  v.result_is_vecs = cur;
  cur += v.n_results;
  v.scalar_dots_off = cur;
  cur += v.n_scalar_dots;
  v.vec_dots_off = cur;
  cur += v.n_vec_dots;
  v.tables_off = cur;
  return true;
}

}  // namespace detail

// Encode row and points programs together into one finite-double vector.
// Layout: [kBytecodeMagic, points_rel_offset, <row_program>, <points_program>].
inline std::vector<double> encode_bytecode(const IrProgram& row_prog,
                                           const IrProgram& points_prog) {
  std::vector<double> out;
  out.push_back(kBytecodeMagic);
  out.push_back(0.0);  // placeholder for points_rel_offset
  detail::encode_one(row_prog, out);
  out[1] = static_cast<double>(out.size());
  detail::encode_one(points_prog, out);
  return out;
}

// Layout: [kBytecodeMagic, 0, <multi_row_program>].
inline std::vector<double> encode_multi_bytecode(const IrProgram& prog) {
  std::vector<double> out;
  out.push_back(kBytecodeMagic);
  out.push_back(0.0);
  detail::encode_one(prog, out);
  return out;
}

}  // namespace jit
}  // namespace smkov

namespace smkov {
namespace jit {

namespace detail {

inline bool inst_has_b(Op op) {
  return (op >= OP_ADD && op <= OP_DIV) || (op >= OP_FMA && op <= OP_FNMA) || op == OP_POW ||
         (op >= OP_MIN && op <= OP_NE) || op == OP_AND || op == OP_OR || op == OP_IFELSE;
}

inline bool inst_has_c(Op op) {
  return (op >= OP_FMA && op <= OP_FNMA) || op == OP_IFELSE;
}

inline bool inst_reads_a(Op op) {
  return (op >= OP_ADD && op != OP_BROADCAST && op != OP_DOT_SPAN && op < OP_STAGE_TIME) ||
         op == OP_FIND_INTERVAL;
}

// How often each slot is read (by instructions, dot spans, live outputs and
// the table spans with vector elements `vec_tables`) and the instruction
// that defines it (-1 if none): what a peephole fusion may remove.
struct SlotUses {
  std::vector<int> uses;
  std::vector<int> def_at;
};

inline SlotUses slot_uses(const std::vector<Inst>& code, int n_slots,
                          const std::vector<int>& live_outs, const std::vector<DotSpan>& dots,
                          const std::vector<TableSpan>& tables, bool vec_tables) {
  SlotUses r{std::vector<int>(static_cast<std::size_t>(n_slots), 0),
             std::vector<int>(static_cast<std::size_t>(n_slots), -1)};
  std::vector<int>& uses = r.uses;
  for (int rs : live_outs) {
    if (rs >= 0 && rs < n_slots)
      ++uses[rs];
  }
  for (std::size_t i = 0; i < code.size(); ++i) {
    const Inst& in = code[i];
    if (in.dst >= 0 && in.dst < n_slots)
      r.def_at[in.dst] = static_cast<int>(i);
    if (inst_reads_a(in.op) && in.a >= 0)
      ++uses[in.a];
    if (inst_has_b(in.op) && in.b >= 0)
      ++uses[in.b];
    if (inst_has_c(in.op) && in.c >= 0)
      ++uses[in.c];
  }
  for (const auto& ds : dots) {
    for (int s : ds.args)
      if (s >= 0 && s < n_slots)
        ++uses[s];
  }
  for (const auto& ts : tables) {
    if (ts.par_idx < 0 && ts.vec_elems == vec_tables) {
      for (int s : ts.elem_slots)
        if (s >= 0 && s < n_slots)
          ++uses[s];
    }
  }
  return r;
}

// Remove the instructions marked dead, keeping the order of the others.
inline void drop_dead(std::vector<Inst>& code, const std::vector<char>& dead) {
  std::vector<Inst> compact;
  compact.reserve(code.size());
  for (std::size_t i = 0; i < code.size(); ++i) {
    if (!dead[i])
      compact.push_back(code[i]);
  }
  code.swap(compact);
}

// Peephole FMA fusion on a flat SSA instruction list (either prologue or loop).
// Fuses single-use OP_MUL feeding OP_ADD/OP_SUB into OP_FMA/OP_FMS/OP_FNMA.
inline void fuse_fma(std::vector<Inst>& code, int n_slots, const std::vector<int>& live_outs,
                     const std::vector<DotSpan>& dots, const std::vector<TableSpan>& tables,
                     bool is_vec) {
  if (code.empty() || n_slots <= 0)
    return;
  SlotUses su = slot_uses(code, n_slots, live_outs, dots, tables, is_vec);
  const std::vector<int>& uses = su.uses;
  const std::vector<int>& def_at = su.def_at;
  std::vector<char> dead(code.size(), 0);
  // Preserve the separately rounded phase. A one-ulp shift at large angles
  // can change a small trigonometric residual by many relative ulps.
  std::vector<char> phase(code.size(), 0);
  for (const Inst& in : code) {
    if (in.op == OP_SIN || in.op == OP_COS) {
      const int producer = def_at[in.a];
      if (producer >= 0)
        phase[producer] = 1;
    }
  }
  auto can_fuse_mul = [&](int slot) -> int {
    if (slot < 0 || slot >= n_slots || uses[slot] != 1)
      return -1;
    const int idx = def_at[slot];
    if (idx < 0 || dead[idx] || code[idx].op != OP_MUL)
      return -1;
    return idx;
  };
  for (std::size_t i = 0; i < code.size(); ++i) {
    Inst& in = code[i];
    if (phase[i])
      continue;
    if (in.op == OP_ADD) {
      int mi = can_fuse_mul(in.a);
      if (mi >= 0) {
        dead[mi] = 1;
        in.op = OP_FMA;
        in.c = in.b;
        in.a = code[mi].a;
        in.b = code[mi].b;
      } else if ((mi = can_fuse_mul(in.b)) >= 0) {
        dead[mi] = 1;
        in.op = OP_FMA;
        in.c = in.a;
        in.a = code[mi].a;
        in.b = code[mi].b;
      }
    } else if (in.op == OP_SUB) {
      int mi = can_fuse_mul(in.a);
      if (mi >= 0) {
        dead[mi] = 1;
        in.op = OP_FMS;
        in.c = in.b;
        in.a = code[mi].a;
        in.b = code[mi].b;
      } else if ((mi = can_fuse_mul(in.b)) >= 0) {
        dead[mi] = 1;
        in.op = OP_FNMA;
        in.c = in.a;
        in.a = code[mi].a;
        in.b = code[mi].b;
      }
    }
  }
  drop_dead(code, dead);
}

// Fuse single-use OP_DOT_SPAN + OP_BROADCAST(scalar) into DotSpan::init_slot,
// eliminating separate bias broadcasts and vector additions on neural-net layers.
inline void fuse_dot_bias(std::vector<Inst>& code, int n_slots, const std::vector<int>& live_outs,
                          std::vector<DotSpan>& dots, const std::vector<TableSpan>& tables) {
  if (code.empty() || n_slots <= 0 || dots.empty())
    return;
  SlotUses su = slot_uses(code, n_slots, live_outs, dots, tables, true);
  std::vector<int>& uses = su.uses;
  const std::vector<int>& def_at = su.def_at;
  std::vector<char> dead(code.size(), 0);
  auto match_dot = [&](int slot) -> int {
    if (slot < 0 || slot >= n_slots || uses[slot] != 1)
      return -1;
    const int idx = def_at[slot];
    if (idx < 0 || dead[idx] || code[idx].op != OP_DOT_SPAN)
      return -1;
    if (dots[code[idx].a].init_slot >= 0)
      return -1;
    return idx;
  };
  auto match_bcast = [&](int slot) -> int {
    if (slot < 0 || slot >= n_slots)
      return -1;
    const int idx = def_at[slot];
    if (idx < 0 || dead[idx] || code[idx].op != OP_BROADCAST)
      return -1;
    return idx;
  };
  bool any = false;
  for (std::size_t i = 0; i < code.size(); ++i) {
    Inst& in = code[i];
    if (in.op != OP_ADD)
      continue;
    int di = match_dot(in.a);
    int bi = (di >= 0) ? match_bcast(in.b) : -1;
    int b_slot = in.b;
    if (di < 0 || bi < 0) {
      di = match_dot(in.b);
      bi = (di >= 0) ? match_bcast(in.a) : -1;
      b_slot = in.a;
    }
    if (di < 0 || bi < 0)
      continue;
    const int dot_id = code[di].a;
    dots[dot_id].init_slot = code[bi].a;
    dead[di] = 1;
    in.op = OP_DOT_SPAN;
    in.a = dot_id;
    in.b = -1;
    in.c = -1;
    if (--uses[b_slot] == 0)
      dead[bi] = 1;
    any = true;
  }
  if (!any)
    return;
  drop_dead(code, dead);
}

// Compute last use of each virtual vector slot in `prog.loop` and assign
// reusable physical slots (greedy first-free).
inline void assign_vec_slots(IrProgram& prog) {
  const int nv = prog.n_vec;
  prog.vec_last_use.assign(static_cast<std::size_t>(nv), -1);
  prog.vec_phys.assign(static_cast<std::size_t>(nv), -1);
  if (nv == 0) {
    prog.max_live_vec = 0;
    return;
  }
  const int ninst = static_cast<int>(prog.loop.size());
  for (int i = 0; i < ninst; ++i) {
    const Inst& in = prog.loop[i];
    auto mark = [&](int s) {
      if (s >= 0 && s < nv && i > prog.vec_last_use[s])
        prog.vec_last_use[s] = i;
    };
    if (inst_reads_a(in.op))
      mark(in.a);
    if (inst_has_b(in.op))
      mark(in.b);
    if (inst_has_c(in.op))
      mark(in.c);
    if (in.op == OP_DOT_SPAN) {
      for (int s : prog.vec_dots[in.a].args)
        mark(s);
    }
    if ((in.op == OP_LOOKUP || in.op == OP_INTERP || in.op == OP_FIND_INTERVAL) &&
        prog.tables[in.b].par_idx < 0 && prog.tables[in.b].vec_elems) {
      for (int s : prog.tables[in.b].elem_slots)
        mark(s);
    }
  }
  for (std::size_t m = 0; m < prog.result_slots.size(); ++m) {
    if (prog.result_is_vecs[m] && prog.result_slots[m] >= 0 && prog.result_slots[m] < nv) {
      prog.vec_last_use[prog.result_slots[m]] = ninst;
    }
  }
  std::vector<int> free_at;  // instruction index when physical slot becomes free
  for (int i = 0; i < ninst; ++i) {
    const int dst = prog.loop[i].dst;
    if (dst < 0 || dst >= nv)
      continue;
    int chosen = -1;
    // A slot whose last use is strictly before i is already free; a slot whose
    // last use equals i can be reused only after i reads it, so keep dst
    // distinct from live-at-i inputs (safe for all ops including ternary FMA).
    for (int p = 0; p < static_cast<int>(free_at.size()); ++p) {
      if (free_at[p] < i) {
        chosen = p;
        break;
      }
    }
    if (chosen < 0) {
      chosen = static_cast<int>(free_at.size());
      free_at.push_back(-1);
    }
    prog.vec_phys[dst] = chosen;
    free_at[chosen] = std::max(i, prog.vec_last_use[dst]);
  }
  prog.max_live_vec = static_cast<int>(free_at.size());
}

// Group up to 4 loop OP_DOT_SPAN instructions that share the exact same
// parameter block and input vector so x86_64.h can emit a single 4-output
// tiled FMA pass (loading each input vector element once across all 4 outputs).
inline void group_shared_dots(std::vector<Inst>& loop, const std::vector<DotSpan>& dots) {
  const std::size_t n = loop.size();
  if (n < 2)
    return;
  std::vector<char> placed(n, 0);
  std::vector<Inst> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (placed[i])
      continue;
    placed[i] = 1;
    out.push_back(loop[i]);
    if (loop[i].op != OP_DOT_SPAN)
      continue;
    const DotSpan& d0 = dots[loop[i].a];
    if (d0.args.size() < 4)
      continue;
    int grouped = 1;
    for (std::size_t k = i + 1; k < n && grouped < 4; ++k) {
      if (placed[k] || loop[k].op != OP_DOT_SPAN)
        continue;
      const DotSpan& dk = dots[loop[k].a];
      // Same input vector and parameter block guarantees all inputs of `dk`
      // are already computed at position `i` (SSA invariant).
      if (dk.par_idx == d0.par_idx && dk.args == d0.args) {
        placed[k] = 1;
        out.push_back(loop[k]);
        ++grouped;
      }
    }
  }
  loop = std::move(out);
}

}  // namespace detail

}  // namespace jit
}  // namespace smkov

namespace smkov {
namespace jit {

// Lower a pre-staged graph (`smkov::ir::staged_graph`) into row, point, or
// x-batch instructions. Sharing the staged graph across lowering modes avoids
// repeating IR optimization during JIT compilation.
inline IrProgram lower_staged_ir(const smkov::ir::StagedGraph& staged,
                                 const std::vector<std::string>& data_names,
                                 const std::vector<std::string>& param_names,
                                 bool points_mode = false, const StageConfig& stage = StageConfig{},
                                 bool x_batch_mode = false, int grid_tiles = 0) {
  IrProgram prog;
  prog.padded_grid = grid_tiles > 0;
  if (x_batch_mode && (points_mode || stage.active))
    return prog;
  if (stage.active && stage.cuts.size() != stage.cut_varies_d.size())
    return prog;
  const smkov::ir::Graph& g = staged.g;
  const std::vector<int>& outs = staged.outs;
  if (outs.empty())
    return prog;
  prog.points_mode = points_mode;
  prog.x_batch_mode = x_batch_mode;
  prog.n_data = static_cast<int>(data_names.size());
  prog.n_params = static_cast<int>(param_names.size());

  std::unordered_map<std::string, int> data_map;
  std::unordered_map<std::string, int> param_map;
  for (int i = 0; i < prog.n_data; ++i)
    data_map[data_names[i]] = i;
  for (int i = 0; i < prog.n_params; ++i)
    param_map[param_names[i]] = i;

  const int gn = g.size();
  const std::vector<int>& cut_idx = staged.cut_of;
  const int dur_par_idx = stage.duration_par();
  const std::vector<int>& nodes = staged.nodes;

  // Classify each reachable graph node as scalar (prologue) or vector (loop).
  std::vector<char> is_vec(static_cast<std::size_t>(gn), 0);
  for (int id : nodes) {
    if (cut_idx[id] >= 0) {
      is_vec[id] = (stage.cut_varies_d[cut_idx[id]] || points_mode) ? 1 : 0;
      continue;
    }
    const std::string& o = g.op[id];
    if (o == "leaf") {
      const std::string base = smkov::ir::leaf_base(g.name[id]);
      if (base == "t")
        prog.uses_t = true;
      if (base == "d")
        prog.uses_d = true;
      if (x_batch_mode) {
        if (base == "t" || base == "d" ||
            (!smkov::ir::has_index(g.name[id]) && data_map.count(base)))
          is_vec[id] = 1;
      } else if (base == "d" || (points_mode && base == "t")) {
        is_vec[id] = 1;
      }
    } else if (o != "const" && o != "ext" && o != "table" && o != "ext_table") {
      for (int a : g.args[id]) {
        if (is_vec[a]) {
          is_vec[id] = 1;
          break;
        }
      }
    }
  }

  // Virtual slots assigned to graph nodes; scalar nodes also cache their
  // broadcast vector slot when lifted into the loop.
  std::vector<int> s_slot(static_cast<std::size_t>(gn), -1);
  std::vector<int> v_slot(static_cast<std::size_t>(gn), -1);
  std::vector<int> lifted_from_scalar;  // scalar slot -> vector slot (-1 if none)

  auto add_const = [&](double v) -> int {
    // Deduplicate bitwise-identical constants (preserves -0.0 and NaN).
    std::uint64_t vb = 0;
    std::memcpy(&vb, &v, sizeof vb);
    for (std::size_t i = 0; i < prog.consts.size(); ++i) {
      std::uint64_t cb = 0;
      std::memcpy(&cb, &prog.consts[i], sizeof cb);
      if (cb == vb)
        return static_cast<int>(i);
    }
    prog.consts.push_back(v);
    return static_cast<int>(prog.consts.size()) - 1;
  };

  auto emit_scalar = [&](Op op, int a = -1, int b = -1, int c = -1) -> int {
    const int dst = prog.n_scalar++;
    prog.prologue.push_back(Inst{op, dst, a, b, c});
    lifted_from_scalar.push_back(-1);
    return dst;
  };

  auto emit_vec = [&](Op op, int a = -1, int b = -1, int c = -1) -> int {
    const int dst = prog.n_vec++;
    prog.loop.push_back(Inst{op, dst, a, b, c});
    return dst;
  };

  auto emit_op = [&](bool vec, Op op, int a = -1, int b = -1, int c = -1) -> int {
    return vec ? emit_vec(op, a, b, c) : emit_scalar(op, a, b, c);
  };

  auto lift_scalar = [&](int sc) -> int {
    if (lifted_from_scalar[sc] >= 0)
      return lifted_from_scalar[sc];
    const int vs = emit_vec(OP_BROADCAST, sc);
    lifted_from_scalar[sc] = vs;
    return vs;
  };

  auto get_arg = [&](int graph_id, bool need_vec) -> int {
    if (!need_vec)
      return s_slot[graph_id];
    if (is_vec[graph_id])
      return v_slot[graph_id];
    return lift_scalar(s_slot[graph_id]);
  };

  auto emit_const_slot = [&](bool vec, double val) -> int {
    const int sc = emit_scalar(OP_CONST, add_const(val));
    return vec ? lift_scalar(sc) : sc;
  };

  auto emit_ipow = [&](bool vec, int base_slot, int p) -> int {
    if (p == 0)
      return emit_const_slot(vec, 1.0);
    if (p == 1)
      return base_slot;
    const bool neg = p < 0;
    int e = neg ? -p : p;
    int acc = -1;
    int cur = base_slot;
    while (e > 0) {
      if (e & 1)
        acc = (acc < 0) ? cur : emit_op(vec, OP_MUL, acc, cur);
      e >>= 1;
      if (e > 0)
        cur = emit_op(vec, OP_MUL, cur, cur);
    }
    if (neg) {
      const int one = emit_const_slot(vec, 1.0);
      acc = emit_op(vec, OP_DIV, one, acc);
    }
    return acc;
  };

  auto resolve_param = [&](const std::string& op_name, const std::string& full_name, int& par_idx,
                           int& elem_off) -> bool {
    const std::string base = smkov::ir::leaf_base(full_name);
    const std::string key = (op_name == "ext") ? ("ext:" + base) : base;
    auto it = param_map.find(key);
    if (it == param_map.end())
      return false;
    par_idx = it->second;
    elem_off = smkov::ir::has_index(full_name) ? (smkov::ir::leaf_index(full_name) - 1) : 0;
    return elem_off >= 0;
  };

  // Skip emitting standalone OP_PARAM leaves that are only consumed inside a
  // contiguous VectorSpan of a dot/lookup/interp node.
  std::vector<char> span_only(static_cast<std::size_t>(gn), 0);
  {
    std::vector<int> non_span_uses(static_cast<std::size_t>(gn), 0);
    for (int o : outs)
      non_span_uses[o] = 1;
    for (int id : nodes) {
      if (cut_idx[id] >= 0)
        continue;
      const std::string& o = g.op[id];
      const auto& a = g.args[id];
      if (o == "dot") {
        const std::size_t m = a.size() / 2;
        std::vector<int> L(a.begin(), a.begin() + m), R(a.begin() + m, a.end());
        const bool l_span = smkov::ir::vector_span(g, L).found;
        const bool r_span = smkov::ir::vector_span(g, R).found;
        if (!l_span)
          for (int x : L)
            ++non_span_uses[x];
        if (!r_span || (l_span && r_span)) {
          if (l_span && r_span) {
            // Keep left side as values, right side as span.
            for (int x : L)
              ++non_span_uses[x];
          } else if (!r_span) {
            for (int x : R)
              ++non_span_uses[x];
          }
        }
      } else if (o == "sm_lookup" || o == "sm_interp" || o == "sm_find_interval") {
        if (!a.empty())
          ++non_span_uses[a[0]];
        const bool is_ref = a.size() == 2 && (g.op[a[1]] == "table" || g.op[a[1]] == "ext_table");
        if (!is_ref) {
          std::vector<int> tab(a.begin() + 1, a.end());
          if (!smkov::ir::vector_span(g, tab).found) {
            for (int x : tab)
              ++non_span_uses[x];
          }
        }
      } else if (o == "sm_table_len") {
        // Consumes a table/ext_table node directly by parameter index.
      } else {
        for (int x : a)
          ++non_span_uses[x];
      }
    }
    for (int id : nodes) {
      if ((g.op[id] == "leaf" || g.op[id] == "ext" || g.op[id] == "table" ||
           g.op[id] == "ext_table") &&
          non_span_uses[id] == 0) {
        span_only[id] = 1;
      }
    }
  }

  int t_slot_scalar = -1;
  int t_slot_vec = -1;
  int d_slot_vec = -1;
  std::unordered_map<int, int> data_slot_cache;

  for (int id : nodes) {
    if (span_only[id])
      continue;
    const bool vec = is_vec[id] != 0;
    int dst = -1;

    if (cut_idx[id] >= 0) {
      const int cj = cut_idx[id];
      const int tab_par = stage.table_par(cj);
      if (prog.padded_grid) {
        dst = emit_vec(OP_DATA, (cj + 1) * grid_tiles);
      } else if (stage.cut_varies_d[cj]) {
        dst = emit_vec(OP_STAGE_ROW, tab_par, stage.b_data_col, dur_par_idx);
      } else {
        dst = emit_op(vec, OP_STAGE_SCALAR, tab_par, stage.b_data_col, -1);
      }
      if (vec)
        v_slot[id] = dst;
      else
        s_slot[id] = dst;
      continue;
    }

    const std::string& o = g.op[id];
    const auto& a = g.args[id];

    if (o == "const") {
      dst = emit_scalar(OP_CONST, add_const(g.val[id]));
    } else if (o == "leaf" || o == "ext") {
      const std::string& nm = g.name[id];
      const std::string base = smkov::ir::leaf_base(nm);
      if (x_batch_mode && o == "leaf" && (base == "t" || base == "d")) {
        // The time and the duration are columns after the data.
        int& slot = base == "t" ? t_slot_vec : d_slot_vec;
        if (slot < 0)
          slot = emit_vec(OP_DATA, prog.n_data + (base == "t" ? 0 : 1));
        dst = slot;
      } else if (o == "leaf" && base == "t") {
        if (stage.active && !prog.padded_grid) {
          if (points_mode) {
            if (t_slot_vec < 0)
              t_slot_vec = emit_vec(OP_STAGE_TIME, stage.stage_par_start);
            dst = t_slot_vec;
          } else {
            if (t_slot_scalar < 0)
              t_slot_scalar = emit_scalar(OP_STAGE_TIME, stage.stage_par_start);
            dst = t_slot_scalar;
          }
        } else if (points_mode) {
          if (t_slot_vec < 0)
            t_slot_vec = emit_vec(OP_T);
          dst = t_slot_vec;
        } else {
          if (t_slot_scalar < 0)
            t_slot_scalar = emit_scalar(OP_T);
          dst = t_slot_scalar;
        }
      } else if (o == "leaf" && base == "d") {
        if (stage.active && staged.any_duration_cut && !prog.padded_grid) {
          if (d_slot_vec < 0)
            d_slot_vec = emit_vec(OP_STAGE_DUR, dur_par_idx);
          dst = d_slot_vec;
        } else {
          if (d_slot_vec < 0)
            d_slot_vec = emit_vec(OP_D);
          dst = d_slot_vec;
        }
      } else if (o == "leaf" && !smkov::ir::has_index(nm) && data_map.count(base)) {
        const int col = data_map[base];
        auto it = data_slot_cache.find(col);
        if (it != data_slot_cache.end()) {
          dst = it->second;
        } else {
          dst = x_batch_mode ? emit_vec(OP_DATA, col) : emit_scalar(OP_DATA, col);
          data_slot_cache[col] = dst;
        }
      } else {
        int pi = -1;
        int off = 0;
        if (!resolve_param(o, nm, pi, off))
          return IrProgram();
        dst = emit_scalar(OP_PARAM, pi, off);
      }
    } else if (o == "+" || o == "sum" || o == "*" || o == "prod" || o == "pmin" || o == "min" ||
               o == "pmax" || o == "max") {
      if (a.empty())
        return IrProgram();
      const Op bop = (o == "+" || o == "sum")      ? OP_ADD
                     : (o == "*" || o == "prod")   ? OP_MUL
                     : (o == "pmin" || o == "min") ? OP_MIN
                                                   : OP_MAX;
      dst = get_arg(a[0], vec);
      for (std::size_t k = 1; k < a.size(); ++k) {
        dst = emit_op(vec, bop, dst, get_arg(a[k], vec));
      }
    } else if (o == "-" || o == "/" || o == "%%" || o == "%/%" || o == "<" || o == "<=" ||
               o == ">" || o == ">=" || o == "==" || o == "!=" || o == "&" || o == "|") {
      if (a.size() != 2)
        return IrProgram();
      const Op bop = o == "-"     ? OP_SUB
                     : o == "/"   ? OP_DIV
                     : o == "%%"  ? OP_MOD
                     : o == "%/%" ? OP_IDIV
                     : o == "<"   ? OP_LT
                     : o == "<="  ? OP_LE
                     : o == ">"   ? OP_GT
                     : o == ">="  ? OP_GE
                     : o == "=="  ? OP_EQ
                     : o == "!="  ? OP_NE
                     : o == "&"   ? OP_AND
                                  : OP_OR;
      dst = emit_op(vec, bop, get_arg(a[0], vec), get_arg(a[1], vec));
    } else if (o == "^") {
      if (a.size() != 2)
        return IrProgram();
      int exp_n = 0;
      if (g.op[a[1]] == "const" && smkov::ir::whole_power(g.val[a[1]], exp_n)) {
        dst = emit_ipow(vec, get_arg(a[0], vec), exp_n);
      } else {
        dst = emit_op(vec, OP_POW, get_arg(a[0], vec), get_arg(a[1], vec));
      }
    } else if (o == "neg" || o == "abs" || o == "sqrt" || o == "exp" || o == "expm1" ||
               o == "log" || o == "log1p" || o == "sin" || o == "cos" || o == "tanh" ||
               o == "floor" || o == "ceiling" || o == "trunc" || o == "not") {
      if (a.size() != 1)
        return IrProgram();
      const Op uop = o == "neg"       ? OP_NEG
                     : o == "abs"     ? OP_ABS
                     : o == "sqrt"    ? OP_SQRT
                     : o == "exp"     ? OP_EXP
                     : o == "expm1"   ? OP_EXPM1
                     : o == "log"     ? OP_LOG
                     : o == "log1p"   ? OP_LOG1P
                     : o == "sin"     ? OP_SIN
                     : o == "cos"     ? OP_COS
                     : o == "tanh"    ? OP_TANH
                     : o == "floor"   ? OP_FLOOR
                     : o == "ceiling" ? OP_CEIL
                     : o == "trunc"   ? OP_TRUNC
                                      : OP_NOT;
      dst = emit_op(vec, uop, get_arg(a[0], vec));
    } else if (o == "ifelse") {
      if (a.size() != 3)
        return IrProgram();
      dst = emit_op(vec, OP_IFELSE, get_arg(a[0], vec), get_arg(a[1], vec), get_arg(a[2], vec));
    } else if (o == "dot") {
      if (a.size() < 2 || (a.size() % 2) != 0)
        return IrProgram();
      const std::size_t m = a.size() / 2;
      std::vector<int> L(a.begin(), a.begin() + m);
      std::vector<int> R(a.begin() + m, a.end());
      const smkov::ir::VectorSpan r_span = smkov::ir::vector_span(g, R);
      const smkov::ir::VectorSpan l_span =
          r_span.found ? smkov::ir::VectorSpan{} : smkov::ir::vector_span(g, L);
      if (r_span.found || l_span.found) {
        const smkov::ir::VectorSpan& sp = r_span.found ? r_span : l_span;
        const std::vector<int>& vals = r_span.found ? L : R;
        const std::string key = (sp.op == "ext") ? ("ext:" + sp.name) : sp.name;
        auto it = param_map.find(key);
        if (it == param_map.end())
          return IrProgram();
        const int pi = it->second;
        // Split into duration-free (prologue) and varying (loop) dot terms.
        DotSpan s_dot;
        DotSpan v_dot;
        s_dot.par_idx = pi;
        s_dot.par_offset = sp.offset;
        v_dot.par_idx = pi;
        v_dot.par_offset = sp.offset;
        for (std::size_t j = 0; j < m; ++j) {
          if (is_vec[vals[j]]) {
            v_dot.args.push_back(v_slot[vals[j]]);
            v_dot.offsets.push_back(sp.offset + static_cast<int>(j));
          } else {
            s_dot.args.push_back(s_slot[vals[j]]);
            s_dot.offsets.push_back(sp.offset + static_cast<int>(j));
          }
        }
        int init_s = -1;
        if (!s_dot.args.empty()) {
          const int sdi = static_cast<int>(prog.scalar_dots.size());
          prog.scalar_dots.push_back(std::move(s_dot));
          init_s = emit_scalar(OP_DOT_SPAN, sdi);
        }
        if (!vec) {
          dst = (init_s >= 0) ? init_s : emit_scalar(OP_CONST, add_const(0.0));
        } else {
          v_dot.init_slot = init_s;
          const int vdi = static_cast<int>(prog.vec_dots.size());
          prog.vec_dots.push_back(std::move(v_dot));
          dst = emit_vec(OP_DOT_SPAN, vdi);
        }
      } else {
        // General dot: split duration-free pairs into prologue, varying into loop.
        int s_acc = -1;
        for (std::size_t j = 0; j < m; ++j) {
          if (!is_vec[L[j]] && !is_vec[R[j]]) {
            const int prod = emit_scalar(OP_MUL, s_slot[L[j]], s_slot[R[j]]);
            s_acc = (s_acc < 0) ? prod : emit_scalar(OP_ADD, s_acc, prod);
          }
        }
        if (!vec) {
          dst = (s_acc >= 0) ? s_acc : emit_scalar(OP_CONST, add_const(0.0));
        } else {
          int v_acc = (s_acc >= 0) ? lift_scalar(s_acc) : -1;
          for (std::size_t j = 0; j < m; ++j) {
            if (is_vec[L[j]] || is_vec[R[j]]) {
              const int prod = emit_vec(OP_MUL, get_arg(L[j], true), get_arg(R[j], true));
              v_acc = (v_acc < 0) ? prod : emit_vec(OP_ADD, v_acc, prod);
            }
          }
          dst = (v_acc >= 0) ? v_acc : emit_const_slot(true, 0.0);
        }
      }
    } else if (o == "sm_table_len") {
      if (a.size() != 1)
        return IrProgram();
      const int tid = a[0];
      if (g.op[tid] != "table" && g.op[tid] != "ext_table")
        return IrProgram();
      const std::string key = (g.op[tid] == "ext_table") ? ("ext:" + g.name[tid]) : g.name[tid];
      auto it = param_map.find(key);
      if (it == param_map.end())
        return IrProgram();
      dst = emit_scalar(OP_TABLE_LEN, it->second);
    } else if (o == "sm_lookup" || o == "sm_interp" || o == "sm_find_interval") {
      if (a.size() < 2)
        return IrProgram();
      TableSpan ts;
      const bool is_ref = a.size() == 2 && (g.op[a[1]] == "table" || g.op[a[1]] == "ext_table");
      if (is_ref) {
        const int tid = a[1];
        const std::string key = (g.op[tid] == "ext_table") ? ("ext:" + g.name[tid]) : g.name[tid];
        auto it = param_map.find(key);
        if (it == param_map.end())
          return IrProgram();
        ts.par_idx = it->second;
        ts.par_offset = 0;
        ts.len = -1;  // dynamic runtime length from par[head + par_idx + 1] - par[head + par_idx]
      } else {
        std::vector<int> tab(a.begin() + 1, a.end());
        ts.len = static_cast<int>(tab.size());
        const smkov::ir::VectorSpan sp = smkov::ir::vector_span(g, tab);
        if (sp.found) {
          const std::string key = (sp.op == "ext") ? ("ext:" + sp.name) : sp.name;
          auto it = param_map.find(key);
          if (it == param_map.end())
            return IrProgram();
          ts.par_idx = it->second;
          ts.par_offset = sp.offset;
        } else {
          bool any_v = false;
          for (int tid : tab)
            if (is_vec[tid])
              any_v = true;
          ts.vec_elems = any_v;
          ts.elem_slots.reserve(tab.size());
          for (int tid : tab)
            ts.elem_slots.push_back(get_arg(tid, any_v));
        }
      }
      const int ti = static_cast<int>(prog.tables.size());
      prog.tables.push_back(std::move(ts));
      if (o == "sm_find_interval") {
        const int flags =
            std::isnan(g.val[id]) ? 0 : (static_cast<int>(g.val[id]) & math::kIntervalFlagMask);
        dst = emit_op(vec, OP_FIND_INTERVAL, get_arg(a[0], vec), ti, flags);
      } else {
        const Op lop = (o == "sm_lookup") ? OP_LOOKUP : OP_INTERP;
        dst = emit_op(vec, lop, get_arg(a[0], vec), ti);
      }
    } else {
      return IrProgram();
    }

    if (vec)
      v_slot[id] = dst;
    else
      s_slot[id] = dst;
  }

  prog.result_slots.reserve(outs.size());
  prog.result_is_vecs.reserve(outs.size());
  std::vector<int> live_scalar_outs;
  std::vector<int> live_vec_outs;
  for (int o : outs) {
    const bool rv = is_vec[o] != 0;
    const int rs = rv ? v_slot[o] : s_slot[o];
    if (rs < 0)
      return IrProgram();
    prog.result_is_vecs.push_back(rv ? 1 : 0);
    prog.result_slots.push_back(rs);
    if (rv)
      live_vec_outs.push_back(rs);
    else
      live_scalar_outs.push_back(rs);
  }
  prog.result_is_vec = prog.result_is_vecs[0] != 0;
  prog.result_slot = prog.result_slots[0];

  // The loop reads prologue values through broadcasts and dot start values.
  // They must survive the prologue, so fusion may not fold them into a sum.
  for (const Inst& in : prog.loop) {
    if (in.op == OP_BROADCAST)
      live_scalar_outs.push_back(in.a);
  }
  for (const DotSpan& dot : prog.vec_dots)
    live_scalar_outs.push_back(dot.init_slot);

  // Peephole FMA fusion in both prologue and loop, then group shared dense-layer
  // dots into 4-output tiles before physical vector slot assignment.
  detail::fuse_fma(prog.prologue, prog.n_scalar, live_scalar_outs, prog.scalar_dots, prog.tables,
                   false);
  detail::fuse_fma(prog.loop, prog.n_vec, live_vec_outs, prog.vec_dots, prog.tables, true);
  detail::fuse_dot_bias(prog.loop, prog.n_vec, live_vec_outs, prog.vec_dots, prog.tables);
  detail::group_shared_dots(prog.loop, prog.vec_dots);

  // Assign reusable physical vector slots for loop temporaries.
  detail::assign_vec_slots(prog);
  prog.ok = true;
  return prog;
}

// Lower `g` (one or more roots `outs`, 0-based) with `data_names` (columns in
// `x`), `param_names` (entries in `par` offset table; environment captures use
// the "ext:" prefix), and optional `stage` cuts. Returns `ok = false` if an
// unsupported node or unbound input is encountered.
inline IrProgram lower_ir_multi(const smkov::ir::Graph& g_in, const std::vector<int>& outs_in,
                                const std::vector<std::string>& data_names,
                                const std::vector<std::string>& param_names,
                                bool points_mode = false, const StageConfig& stage = StageConfig{},
                                bool x_batch_mode = false) {
  if (outs_in.empty())
    return IrProgram{};
  if (x_batch_mode && (points_mode || stage.active))
    return IrProgram{};
  for (int o : outs_in) {
    if (o < 0 || o >= g_in.size())
      return IrProgram{};
  }
  if (stage.active && stage.cuts.size() != stage.cut_varies_d.size())
    return IrProgram{};
  const smkov::ir::StagedGraph staged = smkov::ir::staged_graph(g_in, outs_in, stage);
  return lower_staged_ir(staged, data_names, param_names, points_mode, stage, x_batch_mode);
}

inline IrProgram lower_ir(const smkov::ir::Graph& g, int out,
                          const std::vector<std::string>& data_names,
                          const std::vector<std::string>& param_names, bool points_mode = false,
                          const StageConfig& stage = StageConfig{}, bool x_batch_mode = false) {
  return lower_ir_multi(g, {out}, data_names, param_names, points_mode, stage, x_batch_mode);
}

}  // namespace jit
}  // namespace smkov

#endif  // SMKOV_JIT_PROGRAM_H
