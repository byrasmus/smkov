// Lower an IR graph into row and point instructions.

#ifndef SMKOV_JIT_DETAIL_PROGRAM_LOWERING_H
#define SMKOV_JIT_DETAIL_PROGRAM_LOWERING_H

#include <smkov/jit/lowering_helpers.h>

namespace smkov {
namespace jit {

// Lower a pre-staged graph (`smkov::ir::staged_graph`) into row, point, or
// x-batch instructions. Sharing the staged graph across lowering modes avoids
// repeating IR optimization during JIT compilation.
inline IrProgram lower_staged_ir(const smkov::ir::StagedGraph& staged,
                                 const std::vector<std::string>& data_names,
                                 const std::vector<std::string>& param_names,
                                 bool points_mode = false, const StageConfig& stage = StageConfig{},
                                 bool x_batch_mode = false) {
  IrProgram prog;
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
    } else if (o != "const" && o != "ext") {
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
      } else if (o == "sm_lookup" || o == "sm_interp") {
        if (!a.empty())
          ++non_span_uses[a[0]];
        std::vector<int> tab(a.begin() + 1, a.end());
        if (!smkov::ir::vector_span(g, tab).found) {
          for (int x : tab)
            ++non_span_uses[x];
        }
      } else {
        for (int x : a)
          ++non_span_uses[x];
      }
    }
    for (int id : nodes) {
      if ((g.op[id] == "leaf" || g.op[id] == "ext") && non_span_uses[id] == 0) {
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
      if (stage.cut_varies_d[cj]) {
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
        if (stage.active) {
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
        if (stage.active && staged.any_duration_cut) {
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
    } else if (o == "sm_lookup" || o == "sm_interp") {
      if (a.size() < 2)
        return IrProgram();
      std::vector<int> tab(a.begin() + 1, a.end());
      TableSpan ts;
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
      const int ti = static_cast<int>(prog.tables.size());
      prog.tables.push_back(std::move(ts));
      const Op lop = (o == "sm_lookup") ? OP_LOOKUP : OP_INTERP;
      dst = emit_op(vec, lop, get_arg(a[0], vec), ti);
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

#endif  // SMKOV_JIT_DETAIL_PROGRAM_LOWERING_H
