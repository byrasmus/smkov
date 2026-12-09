// Dependency analysis and shared-dot grouping.

#ifndef SMKOV_JIT_DETAIL_PROGRAM_LOWERING_HELPERS_H
#define SMKOV_JIT_DETAIL_PROGRAM_LOWERING_HELPERS_H

#include <smkov/jit/program_types.h>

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
  return op >= OP_ADD && op != OP_BROADCAST && op != OP_DOT_SPAN && op < OP_STAGE_TIME;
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
    if ((in.op == OP_LOOKUP || in.op == OP_INTERP) && prog.tables[in.b].par_idx < 0 &&
        prog.tables[in.b].vec_elems) {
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

#endif  // SMKOV_JIT_DETAIL_PROGRAM_LOWERING_HELPERS_H
