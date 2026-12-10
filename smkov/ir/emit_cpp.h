// C++ source generation for compiled row functions.

#ifndef SMKOV_DETAIL_IR_CPP_EMIT_H
#define SMKOV_DETAIL_IR_CPP_EMIT_H

#include <smkov/ir/axes.h>

#include <functional>

namespace smkov {
namespace ir {

// ---- C++ source -------------------------------------------------------------------------

// What a compiled argument reads: a plain value and/or elements up to `index`
// (one-based) of a vector.
struct InputUse {
  bool plain = false;
  int index = 0;
  bool cond = false;
  bool table = false;
};

// A number from the function's environment, passed as hidden parameter `cpp`.
struct ConstUse {
  std::string cpp;
  bool plain = false;
  int index = 0;
  int length = 0;
  bool table = false;
};

// The C++ body of a compiled row function (to_cpp()). Each needed node is
// one local `v<id>`; a value that depends on `t` or `d` has the SIMD type
// `real`, any other is a `double`, lifted where the two meet. Arguments are
// `r_a<position>` (data columns, scalar parameters; element i of a
// parameter vector as `r_a<position>_[i]`), numbers from the environment
// `r_c<j>`. Staged cuts read `sm_rows` (duration-dependent) or `sm_staged`.
struct Cpp {
  int out = -1;      // the node the source computes
  std::string code;  // lines, the last a return
  std::vector<std::string> args;
  std::vector<std::pair<std::string, InputUse>> used;    // in first use order
  std::vector<std::pair<std::string, ConstUse>> consts;  // in first use order
  bool uses_t = false;
  bool uses_d = false;
  bool conditional = false;
  // per operation that has a line: its id in the source, operation, line
  // number and the inputs it depends on
  std::vector<int> node;
  std::vector<int> line;
  std::vector<std::string> node_op;
  std::vector<Axes> node_inputs;
};

namespace detail {

inline bool contains(const std::vector<std::string>& v, const std::string& x) {
  return std::find(v.begin(), v.end(), x) != v.end();
}

inline std::string literal(double x) {
  if (std::isinf(x))
    return x > 0 ? "(__builtin_inf())" : "(-__builtin_inf())";
  if (std::isnan(x))
    return "(__builtin_nan(\"\"))";
  std::string s = format17(x);
  if (s.find_first_of(".eEn") == std::string::npos)
    s += ".0";
  return std::signbit(x) ? "(" + s + ")" : s;
}

// Stop unless `op` is an operation of the IR with a number of operands it takes.
inline void check_operation(const std::string& op, std::size_t operands) {
  static const std::unordered_map<std::string, std::size_t> exact = {
      {"const", 0},   {"leaf", 0},  {"ext", 0}, {"table", 0}, {"ext_table", 0}, {"sm_table_len", 1},
      {"neg", 1},     {"not", 1},   {"abs", 1}, {"exp", 1},   {"expm1", 1},     {"log", 1},
      {"log1p", 1},   {"sqrt", 1},  {"sin", 1}, {"cos", 1},   {"tanh", 1},      {"floor", 1},
      {"ceiling", 1}, {"trunc", 1}, {"+", 2},   {"-", 2},     {"*", 2},         {"/", 2},
      {"<", 2},       {"<=", 2},    {">", 2},   {">=", 2},    {"==", 2},        {"!=", 2},
      {"&", 2},       {"|", 2},     {"^", 2},   {"%%", 2},    {"%/%", 2},       {"ifelse", 3}};
  const auto it = exact.find(op);
  if (it != exact.end()) {
    if (operands != it->second)
      fail("internal: IR operation %s takes %d operands", op.c_str(), static_cast<int>(it->second));
  } else if (op == "pmin" || op == "min" || op == "pmax" || op == "max" || op == "sum" ||
             op == "prod") {
    if (operands == 0)
      fail("internal: IR operation %s requires operands", op.c_str());
  } else if (op == "sm_lookup" || op == "sm_interp" || op == "sm_find_interval") {
    if (operands < 2)
      fail("internal: IR operation %s requires an index and a table", op.c_str());
  } else if (op == "dot") {
    if (operands == 0 || operands % 2 != 0)
      fail("internal: IR operation dot requires two vectors of the same length");
  } else {
    fail("the IR operation %s has no C++ form", op.c_str());
  }
}

}  // namespace detail

// The C++ source of node `out` of a trace. `formals` are the function's
// argument names in order (they number the `r_a<i>` arguments). With `part`,
// the source covers only what `out` needs, numbered in operand order, and its
// arguments are the leaves it reads (sorted bytewise); `cuts` are nodes read
// from staged tables instead of computed (`duration_cuts` those that vary
// over duration). Throws smkov::error for an operation without a C++ form.
inline Cpp to_cpp(const Trace& tr, int out, const std::vector<std::string>& formals,
                  bool part = false, const std::vector<int>& cuts = {},
                  const std::vector<int>& duration_cuts = {}, bool emit_code = true) {
  using detail::contains;
  const Graph& g = tr.g;
  const int n = g.size();
  Cpp rc;
  rc.out = out;
  std::vector<std::string> args = formals;
  const std::vector<int> nodes = part ? part_order(g, {out}, cuts) : reachable(g, {out});
  std::vector<int> id(n);
  for (int i = 0; i < n; ++i)
    id[i] = i + 1;
  if (part) {
    std::vector<std::string> bases;
    for (int i : nodes) {
      if (g.op[i] != "leaf" && g.op[i] != "table")
        continue;
      const std::string b = leaf_base(g.name[i]);
      if (!contains(bases, b))
        bases.push_back(b);
    }
    std::sort(bases.begin(), bases.end());
    args = bases;
    for (std::size_t j = 0; j < nodes.size(); ++j)
      id[nodes[j]] = static_cast<int>(j) + 1;
  }
  std::vector<char> vary_d(n, 0), vary_t(n, 0), ready(n, 0), emitted_dot(n, 0);
  std::vector<std::string> code(n);
  std::vector<int> node_line(n, 0);
  std::vector<std::string> lines;
  std::map<std::string, std::string> arrays;
  std::vector<int> cut(n, 0);
  for (std::size_t j = 0; j < cuts.size(); ++j)
    if (cut[cuts[j]] == 0)
      cut[cuts[j]] = static_cast<int>(j) + 1;
  const auto val_type = [](bool vd, bool vt) {
    return std::string(vd ? "real" : (vt ? "treal" : "double"));
  };
  const auto lift = [&](int j, bool td, bool tt) {
    if (td && !vary_d[j])
      return "real(" + code[j] + ")";
    if (!td && tt && !vary_t[j])
      return "treal(" + code[j] + ")";
    return code[j];
  };
  const auto arg_position = [&](const std::string& base) {
    const auto it = std::find(args.begin(), args.end(), base);
    return it == args.end() ? std::string("NA") : format_int(it - args.begin() + 1);
  };
  const auto used_of = [&](const std::string& base) -> InputUse& {
    for (auto& u : rc.used)
      if (u.first == base)
        return u.second;
    rc.used.emplace_back(base, InputUse());
    return rc.used.back().second;
  };
  const auto const_of = [&](const std::string& base) -> ConstUse& {
    for (auto& c : rc.consts)
      if (c.first == base)
        return c.second;
    ConstUse c;
    c.cpp = "r_c" + format_int(static_cast<long long>(rc.consts.size()) + 1);
    const auto len = tr.ext_lengths.find(base);
    if (len == tr.ext_lengths.end())
      fail("internal: no length for the environment value '%s'", base.c_str());
    c.length = len->second;
    rc.consts.emplace_back(base, c);
    return rc.consts.back().second;
  };
  const auto has_const = [&](const std::string& base) {
    for (const auto& c : rc.consts)
      if (c.first == base)
        return true;
    return false;
  };
  const auto emit_array = [&](const std::vector<int>& ids,
                              const std::string& local_name) -> std::string {
    const VectorSpan span = vector_span(g, ids);
    if (span.found) {
      const std::string prefix =
          span.op == "ext" ? const_of(span.name).cpp : "r_a" + arg_position(span.name);
      return "(" + prefix + "_ + " + format_int(span.offset) + ")";
    }
    std::string key;
    for (std::size_t j = 0; j < ids.size(); ++j)
      key += (j ? "," : "") + format_int(ids[j] + 1);
    const auto hit = arrays.find(key);
    if (hit != arrays.end())
      return hit->second;
    bool ad = false;
    bool at = false;
    for (int id_i : ids) {
      ad = ad || vary_d[id_i];
      at = at || vary_t[id_i];
    }
    std::string entries;
    for (std::size_t j = 0; j < ids.size(); ++j)
      entries += (j ? ", " : "") + lift(ids[j], ad, at);
    lines.push_back("const " + val_type(ad, at) + " " + local_name + "[] = {" + entries + "};");
    arrays.emplace(key, local_name);
    return local_name;
  };
  if (!emit_code) {
    // Fast metadata-only path for in-process JIT lowering: validates every op
    // and gathers args/used/consts/uses_t/uses_d without building C++ strings
    // or per-node input-axis sets.
    for (int i : nodes) {
      if (cut[i] > 0)
        continue;
      const std::string& o = g.op[i];
      const auto& a = g.args[i];
      detail::check_operation(o, a.size());
      if (o == "table") {
        InputUse& u = used_of(g.name[i]);
        u.table = true;
      } else if (o == "ext_table") {
        ConstUse& c = const_of(g.name[i]);
        c.table = true;
      } else if (o == "leaf" || o == "ext") {
        const std::string& nm = g.name[i];
        const std::string base = leaf_base(nm);
        const int k = has_index(nm) ? leaf_index(nm) : -1;
        if (o == "leaf" && (base == "t" || base == "d"))
          continue;
        if (o == "leaf") {
          InputUse& u = used_of(base);
          if (k < 0)
            u.plain = true;
          else
            u.index = std::max(u.index, k);
        } else {
          ConstUse& c = const_of(base);
          if (c.length == 1)
            c.plain = true;
          else
            c.index = std::max(c.index, k);
        }
      }
    }
    rc.args = args;
    rc.uses_t = contains(args, "t");
    rc.uses_d = contains(args, "d");
    return rc;
  }
  // Precompute (vary_d, vary_t) for every node so forward dot-tiling checks exact types.
  {
    std::vector<char> pd(n, 0), pt(n, 0);
    for (int i : nodes) {
      if (cut[i] > 0) {
        pd[i] = std::find(duration_cuts.begin(), duration_cuts.end(), i) != duration_cuts.end();
        continue;
      }
      const std::string& o = g.op[i];
      if (o == "leaf") {
        const std::string base = leaf_base(g.name[i]);
        if (base == "d")
          pd[i] = 1;
        else if (base == "t")
          pt[i] = 1;
      } else {
        for (int j : g.args[i]) {
          pd[i] = pd[i] || pd[j];
          pt[i] = pt[i] || pt[j];
        }
      }
    }
    vary_d = pd;
    vary_t = pt;
  }
  bool has_uniform_ifelse = false;
  for (int i : nodes) {
    if (cut[i] == 0 && g.op[i] == "ifelse" && g.args[i].size() == 3 && !vary_d[g.args[i][0]] &&
        !vary_t[g.args[i][0]]) {
      has_uniform_ifelse = true;
      break;
    }
  }
  auto emit_single = [&](int i, std::size_t ni, bool allow_dot_tile) {
    if (ready[i] || emitted_dot[i])
      return;
    const std::string& o = g.op[i];
    const auto& a = g.args[i];
    const bool vd = vary_d[i] != 0;
    const bool vt = vary_t[i] != 0;
    const bool v = vd || vt;
    if (cut[i] > 0) {
      code[i] = "v" + format_int(id[i]);
      lines.push_back(vd ? "const real " + code[i] + " = stage_load(sm_rows[" + format_int(cut[i]) +
                               "], sm_k, sm_nk);"
                         : "const double " + code[i] + " = sm_staged[" + format_int(cut[i]) + "];");
      ready[i] = 1;
      return;
    }
    detail::check_operation(o, a.size());
    std::string expr;
    const auto binary = [&](const std::string& sym) {
      return "(" + lift(a[0], vd, vt) + " " + sym + " " + lift(a[1], vd, vt) + ")";
    };
    const auto fold = [&](const std::string& fn) {
      std::string acc = lift(a[0], vd, vt);
      for (std::size_t j = 1; j < a.size(); ++j)
        acc = "sm_r_ops::" + fn + "<" + val_type(vd, vt) + ">(" + acc + ", " + lift(a[j], vd, vt) +
              ")";
      return acc;
    };
    if (o == "const") {
      expr = detail::literal(g.val[i]);
    } else if (o == "table") {
      InputUse& u = used_of(g.name[i]);
      u.table = true;
      expr = "r_a" + arg_position(g.name[i]);
    } else if (o == "ext_table") {
      ConstUse& c = const_of(g.name[i]);
      c.table = true;
      expr = c.cpp;
    } else if (o == "sm_table_len") {
      const int tid = a[0];
      if (g.op[tid] != "table" && g.op[tid] != "ext_table")
        fail("internal: sm_table_len requires a table reference");
      expr = "static_cast<double>(" + code[tid] + "_len_)";
    } else if (o == "leaf" || o == "ext") {
      const std::string& nm = g.name[i];
      const std::string base = leaf_base(nm);
      const int k = has_index(nm) ? leaf_index(nm) : -1;
      if (o == "leaf" && (base == "t" || base == "d")) {
        expr = base;
      } else if (o == "leaf") {
        InputUse& u = used_of(base);
        if (k < 0)
          u.plain = true;
        else
          u.index = std::max(u.index, k);
        expr = k < 0 ? "r_a" + arg_position(base)
                     : "r_a" + arg_position(base) + "_[" + format_int(k - 1) + "]";
      } else {
        ConstUse& c = const_of(base);
        if (c.length == 1)
          c.plain = true;
        else
          c.index = std::max(c.index, k);
        expr = c.plain ? c.cpp : c.cpp + "_[" + format_int(k - 1) + "]";
      }
    } else if (o == "neg") {
      expr = "(-" + code[a[0]] + ")";
    } else if (o == "not") {
      expr = "sm_r_ops::logical_not<" + val_type(vd, vt) + ">(" + code[a[0]] + ")";
    } else if (o == "+" || o == "-" || o == "*" || o == "/") {
      expr = binary(o);
    } else if (o == "<" || o == "<=" || o == ">" || o == ">=" || o == "==" || o == "!=") {
      const std::string lhs = lift(a[0], vd, vt);
      const std::string rhs = lift(a[1], vd, vt);
      expr = "sm_r_ops::compared<" + val_type(vd, vt) + ">(" + lhs + ", " + rhs + ", " + lhs + " " +
             o + " " + rhs + ")";
    } else if (o == "&") {
      expr = "sm_r_ops::logical_and<" + val_type(vd, vt) + ">(" + lift(a[0], vd, vt) + ", " +
             lift(a[1], vd, vt) + ")";
    } else if (o == "|") {
      expr = "sm_r_ops::logical_or<" + val_type(vd, vt) + ">(" + lift(a[0], vd, vt) + ", " +
             lift(a[1], vd, vt) + ")";
    } else if (o == "^") {
      int kv = 0;
      if (g.op[a[1]] == "const" && whole_power(g.val[a[1]], kv)) {
        const int ak = std::abs(kv);
        std::string p = kv == 0   ? "1.0"
                        : ak == 1 ? code[a[0]]
                        : ak == 2 ? "sm_r_ops::sq(" + code[a[0]] + ")"
                                  : "sm_r_ops::ipow<" + format_int(ak) + ">(" + code[a[0]] + ")";
        expr = kv < 0 ? "(1.0 / " + p + ")" : p;
      } else {
        expr = "pow(" + lift(a[0], vd, vt) + ", " + lift(a[1], vd, vt) + ")";
      }
    } else if (o == "%%" || o == "%/%") {
      expr = std::string("sm_r_ops::") + (o == "%%" ? "mod" : "intdiv") + "<" + val_type(vd, vt) +
             ">(" + lift(a[0], vd, vt) + ", " + lift(a[1], vd, vt) + ")";
    } else if (o == "ifelse") {
      const bool cond_varies = vary_d[a[0]] || vary_t[a[0]];
      const std::string t = val_type(vd, vt);
      expr = (v && cond_varies) ? "sm_r_ops::ifelse<" + t + ">(" + lift(a[0], vd, vt) + ", " +
                                      lift(a[1], vd, vt) + ", " + lift(a[2], vd, vt) + ")"
                                : "(std::isnan(" + code[a[0]] + ") ? sm_r_ops::missing<" + t +
                                      ">() : ((" + code[a[0]] + " != 0.0) ? " + lift(a[1], vd, vt) +
                                      " : " + lift(a[2], vd, vt) + "))";
    } else if (o == "pmin" || o == "min") {
      expr = fold("pmin");
    } else if (o == "pmax" || o == "max") {
      expr = fold("pmax");
    } else if (o == "sum" || o == "prod") {
      expr = "(";
      for (std::size_t j = 0; j < a.size(); ++j)
        expr += (j ? (o == "sum" ? " + " : " * ") : "") + lift(a[j], vd, vt);
      expr += ")";
    } else if (o == "sm_lookup" || o == "sm_interp" || o == "sm_find_interval") {
      const bool is_ref = a.size() == 2 && (g.op[a[1]] == "table" || g.op[a[1]] == "ext_table");
      std::string table;
      std::string len_expr;
      if (is_ref) {
        table = code[a[1]] + "_";
        len_expr = code[a[1]] + "_len_";
      } else {
        const std::vector<int> entries(a.begin() + 1, a.end());
        for (int e : entries)
          if (vary_d[e] || vary_t[e])
            fail("a lookup table cannot vary by point");
        table = emit_array(entries, "table" + format_int(id[i]));
        len_expr = format_int(static_cast<long long>(entries.size()));
      }
      if (o == "sm_find_interval") {
        const int flags = std::isnan(g.val[i]) ? 0 : static_cast<int>(g.val[i]);
        expr = "sm_find_interval(" + table + ", " + code[a[0]] + ", " + len_expr + ", " +
               format_int(flags) + ")";
      } else {
        expr = o + "(" + table + ", " + code[a[0]] + ", " + len_expr + ")";
      }
    } else if (o == "dot") {
      const auto sides = detail::dot_args(a);
      const std::size_t m = sides.first.size();
      // Distributively split duration-free terms out of mixed dot products so
      // covariate- and time-only terms hoist out of the duration SIMD loop.
      std::vector<std::size_t> dfree;
      std::vector<std::size_t> dvar;
      if (vd && !vector_span(g, sides.first).found) {
        for (std::size_t j = 0; j < m; ++j) {
          if (!vary_d[sides.first[j]] && !vary_d[sides.second[j]])
            dfree.push_back(j);
          else
            dvar.push_back(j);
        }
      }
      if (!dfree.empty() && !dvar.empty()) {
        bool dfree_t = false;
        for (std::size_t j : dfree)
          dfree_t = dfree_t || vary_t[sides.first[j]] || vary_t[sides.second[j]];
        std::string s_free;
        for (std::size_t idx = 0; idx < dfree.size(); ++idx) {
          const std::size_t j = dfree[idx];
          const std::string term = "(" + lift(sides.first[j], false, dfree_t) + " * " +
                                   lift(sides.second[j], false, dfree_t) + ")";
          s_free += (idx ? " + " : "") + term;
        }
        const std::string free_var = "dot" + format_int(id[i]) + "_s";
        lines.push_back("const " + val_type(false, dfree_t) + " " + free_var + " = " + s_free +
                        ";");
        std::string s_var = "real(" + free_var + ")";
        for (std::size_t j : dvar) {
          s_var += " + (" + lift(sides.first[j], true, vt) + " * " +
                   lift(sides.second[j], true, vt) + ")";
        }
        expr = "(" + s_var + ")";
      } else if (m <= 4) {
        std::string s_expr;
        for (std::size_t j = 0; j < m; ++j) {
          const std::string term =
              "(" + lift(sides.first[j], vd, vt) + " * " + lift(sides.second[j], vd, vt) + ")";
          s_expr += (j ? " + " : "") + term;
        }
        expr = "(" + s_expr + ")";
      } else {
        // Tile pairs of ready dot nodes that share the exact same left operand
        // vector into 2-output register-blocked loops (bit-identical summation
        // order per output, 6 YMM registers with dual_pack<4>, zero spilling,
        // and keeps intermediate activations from accumulating on the stack).
        const VectorSpan span0 = vector_span(g, sides.second);
        std::vector<int> group{i};
        if (allow_dot_tile) {
          for (std::size_t nk = ni + 1; nk < nodes.size() && group.size() < 2; ++nk) {
            const int k_id = nodes[nk];
            if (emitted_dot[k_id] || cut[k_id] > 0 || g.op[k_id] != "dot")
              continue;
            if ((vary_d[k_id] != 0) != vd || (vary_t[k_id] != 0) != vt)
              continue;
            const auto sk = detail::dot_args(g.args[k_id]);
            if (sk.first != sides.first)
              continue;
            const VectorSpan spk = vector_span(g, sk.second);
            bool ok = false;
            if (spk.found) {
              ok = (spk.op != "ext") || has_const(spk.name) ||
                   (span0.found && span0.op == "ext" && spk.name == span0.name);
            } else {
              ok = true;
              for (int rnode : sk.second) {
                if (!ready[rnode]) {
                  ok = false;
                  break;
                }
              }
            }
            if (ok)
              group.push_back(k_id);
          }
        }
        const std::string x = emit_array(sides.first, "left" + format_int(id[i]));
        const std::string tstr = val_type(vd, vt);
        const std::string m_str = format_int(static_cast<long long>(m));
        std::vector<std::string> ys;
        std::vector<std::string> dvars;
        for (std::size_t gr = 0; gr < group.size(); ++gr) {
          const int gid = group[gr];
          const auto sg = detail::dot_args(g.args[gid]);
          ys.push_back(emit_array(sg.second, "right" + format_int(id[gid])));
          dvars.push_back("dot" + format_int(id[gid]));
          lines.push_back(tstr + " " + dvars.back() + " = " + x + "[0] * " + ys.back() + "[0];");
        }
        lines.push_back("#if defined(__clang__)");
        lines.push_back("#pragma clang loop unroll_count(4)");
        lines.push_back("#elif defined(__GNUC__)");
        lines.push_back("#pragma GCC unroll 4");
        lines.push_back("#endif");
        if (group.size() == 1) {
          lines.push_back("for (int j = 1; j < " + m_str + "; ++j) " + dvars[0] + " += " + x +
                          "[j] * " + ys[0] + "[j];");
        } else {
          lines.push_back("for (int j = 1; j < " + m_str + "; ++j) {");
          lines.push_back("  const auto sm_lv = " + x + "[j];");
          for (std::size_t r = 0; r < dvars.size(); ++r) {
            lines.push_back("  " + dvars[r] + " += sm_lv * " + ys[r] + "[j];");
          }
          lines.push_back("}");
        }
        for (std::size_t gr = 0; gr < group.size(); ++gr) {
          const int gid = group[gr];
          code[gid] = "v" + format_int(id[gid]);
          lines.push_back("const " + tstr + " " + code[gid] + " = " + dvars[gr] + ";");
          node_line[gid] = static_cast<int>(lines.size());
          emitted_dot[gid] = 1;
          ready[gid] = 1;
        }
        return;
      }
    } else if (o == "abs") {
      expr = "fabs(" + code[a[0]] + ")";
    } else if (o == "ceiling") {
      expr = "ceil(" + code[a[0]] + ")";
    } else if (o == "exp" || o == "expm1" || o == "log" || o == "log1p" || o == "sqrt" ||
               o == "sin" || o == "cos" || o == "tanh" || o == "floor" || o == "trunc") {
      expr = o + "(" + code[a[0]] + ")";
    }
    ready[i] = 1;
    if (o == "const" || o == "leaf" || o == "ext" || o == "table" || o == "ext_table") {
      code[i] = expr;
    } else {
      code[i] = "v" + format_int(id[i]);
      lines.push_back("const " + val_type(vd, vt) + " v" + format_int(id[i]) + " = " + expr + ";");
      node_line[i] = static_cast<int>(lines.size());
    }
  };
  if (!has_uniform_ifelse) {
    for (std::size_t ni = 0; ni < nodes.size(); ++ni)
      emit_single(nodes[ni], ni, true);
  } else {
    auto mark_reach = [&](int start, int skip_node) {
      std::vector<char> vis(n, 0);
      std::vector<int> stack{start};
      while (!stack.empty()) {
        const int u = stack.back();
        stack.pop_back();
        if (u < 0 || vis[u] || ready[u])
          continue;
        vis[u] = 1;
        if (cut[u] > 0 || u == skip_node)
          continue;
        for (int child : g.args[u])
          stack.push_back(child);
      }
      return vis;
    };
    auto is_op_node = [&](int u) {
      return cut[u] == 0 && g.op[u] != "const" && g.op[u] != "leaf" && g.op[u] != "ext" &&
             g.op[u] != "table" && g.op[u] != "ext_table";
    };
    std::function<void(int, int)> emit_rec = [&](int i, int scope_root) {
      if (ready[i] || emitted_dot[i])
        return;
      if (cut[i] > 0) {
        emit_single(i, 0, false);
        return;
      }
      const std::string& o = g.op[i];
      const auto& a = g.args[i];
      if (o == "ifelse" && a.size() == 3 && !vary_d[a[0]] && !vary_t[a[0]]) {
        emit_rec(a[0], scope_root);
        const std::vector<char> outside = mark_reach(scope_root, i);
        const std::vector<char> ry = mark_reach(a[1], -1);
        const std::vector<char> rn = mark_reach(a[2], -1);
        bool has_exclusive = false;
        for (int u : nodes) {
          if (ready[u] || outside[u])
            continue;
          if ((ry[u] != 0) != (rn[u] != 0) && is_op_node(u)) {
            has_exclusive = true;
            break;
          }
        }
        if (has_exclusive) {
          for (int u : nodes) {
            if (!ready[u] && ((ry[u] && rn[u]) || (outside[u] && (ry[u] || rn[u]))))
              emit_rec(u, scope_root);
          }
          const bool vd = vary_d[i] != 0;
          const bool vt = vary_t[i] != 0;
          const std::string t = val_type(vd, vt);
          code[i] = "v" + format_int(id[i]);
          lines.push_back(t + " " + code[i] + "{};");
          lines.push_back("if (std::isnan(" + code[a[0]] + ")) {");
          lines.push_back(code[i] + " = sm_r_ops::missing<" + t + ">();");
          lines.push_back("} else if (" + code[a[0]] + " != 0.0) {");
          emit_rec(a[1], a[1]);
          lines.push_back(code[i] + " = " + lift(a[1], vd, vt) + ";");
          lines.push_back("} else {");
          emit_rec(a[2], a[2]);
          lines.push_back(code[i] + " = " + lift(a[2], vd, vt) + ";");
          lines.push_back("}");
          node_line[i] = static_cast<int>(lines.size());
          ready[i] = 1;
          rc.conditional = true;
          return;
        }
      }
      for (int child : a)
        emit_rec(child, scope_root);
      emit_single(i, 0, false);
    };
    emit_rec(out, out);
  }
  lines.push_back("return " + lift(out, true, false) + ";");
  for (std::size_t j = 0; j < lines.size(); ++j)
    rc.code += (j ? "\n" : "") + lines[j];
  rc.args = args;
  rc.uses_t = contains(args, "t");
  rc.uses_d = contains(args, "d");
  std::vector<std::string> inputs;
  for (int i = 0; i < n; ++i) {
    if (g.op[i] != "leaf")
      continue;
    const std::string b = leaf_base(g.name[i]);
    if (!contains(inputs, b))
      inputs.push_back(b);
  }
  std::sort(inputs.begin(), inputs.end());
  std::map<std::string, Axes> self;
  for (const auto& b : inputs)
    self[b] = Axes{b};
  const std::vector<Axes> input_sets = axes(g, self, inputs);
  for (int i : nodes) {
    if (node_line[i] == 0)
      continue;
    rc.node.push_back(id[i]);
    rc.node_op.push_back(g.op[i]);
    rc.line.push_back(node_line[i]);
    rc.node_inputs.push_back(input_sets[i]);
  }
  return rc;
}

}  // namespace ir
}  // namespace smkov

#endif  // SMKOV_DETAIL_IR_CPP_EMIT_H
