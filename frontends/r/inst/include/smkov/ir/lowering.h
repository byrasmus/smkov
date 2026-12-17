// IR lowering to in-process JIT row functions and staged subexpressions.

#ifndef SMKOV_IR_LOWERING_H
#define SMKOV_IR_LOWERING_H

#include <smkov/ir/axes.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace smkov {
namespace ir {

// The largest graph (size()) the compiled path takes.
constexpr int kMaxCompiled = 400;

struct InputUse {
  bool plain = false;
  int index = 0;
  bool cond = false;
  bool table = false;
};

struct ConstUse {
  std::string cpp;
  bool plain = false;
  int index = 0;
  int length = 0;
  bool table = false;
};

// Metadata of a lowered IR node for in-process JIT binding.
struct Cpp {
  int out = -1;
  std::vector<std::string> args;
  std::vector<std::pair<std::string, InputUse>> used;
  std::vector<std::pair<std::string, ConstUse>> consts;
  bool uses_t = false;
  bool uses_d = false;
};

namespace detail {

inline bool contains(const std::vector<std::string>& v, const std::string& x) {
  return std::find(v.begin(), v.end(), x) != v.end();
}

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
    fail("the IR operation %s is not supported by the compiler", op.c_str());
  }
}

inline Cpp analyze_part(const Trace& tr, int out, const std::vector<std::string>& formals,
                        bool part = false, const std::vector<int>& cuts = {}) {
  const Graph& g = tr.g;
  const int n = g.size();
  Cpp rc;
  rc.out = out;
  std::vector<std::string> args = formals;
  const std::vector<int> nodes = part ? part_order(g, {out}, cuts) : reachable(g, {out});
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
  }
  std::vector<int> cut(n, 0);
  for (std::size_t j = 0; j < cuts.size(); ++j)
    if (cut[cuts[j]] == 0)
      cut[cuts[j]] = static_cast<int>(j) + 1;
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
  for (int i : nodes) {
    if (cut[i] > 0)
      continue;
    const std::string& o = g.op[i];
    check_operation(o, g.args[i].size());
    if (o == "table") {
      used_of(g.name[i]).table = true;
    } else if (o == "ext_table") {
      const_of(g.name[i]).table = true;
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
  rc.args = std::move(args);
  rc.uses_t = contains(rc.args, "t");
  rc.uses_d = contains(rc.args, "d");
  return rc;
}

}  // namespace detail

struct TablePart {
  bool number = false;
  double value = 0;
  std::shared_ptr<Cpp> cpp;
};

struct Stage {
  std::vector<TablePart> tables;
  std::vector<int> cuts;
  std::vector<int> duration_cuts;
  Cpp row;
};

struct Lowered {
  bool ok = false;
  Cpp main;
  bool has_tables = false;
  std::vector<std::vector<TablePart>> tables;
  bool has_table_graph = false;
  Graph table_graph;
  std::shared_ptr<Stage> stage;
  std::shared_ptr<Stage> extended;
  int recompute = 0;
  int stage_recompute = 0;
  int extended_recompute = 0;
  std::string failure;
};

inline Lowered lower(const Trace& tr, const std::vector<std::string>& formals,
                     const std::vector<std::string>& columns) {
  Lowered lw;
  if (tr.out.size() != 1 || size(tr.g, tr.out) > kMaxCompiled)
    return lw;
  const int out = tr.out[0];
  lw.main = detail::analyze_part(tr, out, formals, false, {});
  lw.ok = true;
  const int n_axes =
      (lw.main.uses_t ? 1 : 0) + (lw.main.uses_d ? 1 : 0) + (columns.empty() ? 0 : 1);
  if (n_axes < 2)
    return lw;
  std::map<std::string, Axes> leaf_axes{{"t", {"n"}}, {"d", {"k"}}};
  for (const auto& c : columns)
    leaf_axes.emplace(c, Axes{"b"});
  const auto table = [&](const Trace& src, int i) {
    TablePart p;
    if (src.g.op[i] == "const" && std::isfinite(src.g.val[i])) {
      p.number = true;
      p.value = src.g.val[i];
    } else {
      p.cpp = std::make_shared<Cpp>(detail::analyze_part(src, i, formals, true, {}));
    }
    return p;
  };
  if (n_axes == 3)
    lw.recompute = recompute_reasons(tr.g, out, leaf_axes, {});
  Trace split_tr = tr;
  const int before_nodes = split_tr.g.size();
  const std::vector<std::vector<int>> roots = split_table_roots(split_tr.g, out, leaf_axes);
  if (!roots.empty()) {
    try {
      std::vector<std::vector<TablePart>> tables;
      for (const auto& term : roots) {
        std::vector<TablePart> parts;
        for (int i : term)
          parts.push_back(table(split_tr, i));
        tables.push_back(std::move(parts));
      }
      lw.tables = std::move(tables);
      lw.has_tables = true;
      if (split_tr.g.size() > before_nodes) {
        lw.table_graph = std::move(split_tr.g);
        lw.has_table_graph = true;
      }
    } catch (const error& problem) {
      lw.failure = problem.what();
    }
    return lw;
  }
  if (n_axes < 3)
    return lw;
  const StageRoots cuts = stage_roots(tr.g, out, leaf_axes);
  if (cuts.roots.empty())
    return lw;
  const auto stage = [&](const std::vector<int>& at) -> std::shared_ptr<Stage> {
    try {
      auto s = std::make_shared<Stage>();
      std::vector<int> duration;
      for (int i : at) {
        s->tables.push_back(table(tr, i));
        const TablePart& p = s->tables.back();
        if (p.number)
          return nullptr;
        if (p.cpp->uses_d)
          duration.push_back(i);
      }
      s->cuts = at;
      s->duration_cuts = duration;
      s->row = detail::analyze_part(tr, out, formals, true, at);
      return s;
    } catch (const error& problem) {
      lw.failure = problem.what();
      return nullptr;
    }
  };
  std::vector<int> required;
  for (int i : cuts.roots) {
    if (std::find(cuts.optional.begin(), cuts.optional.end(), i) == cuts.optional.end())
      required.push_back(i);
  }
  lw.stage = stage(required);
  if (lw.stage && !cuts.optional.empty())
    lw.extended = stage(cuts.roots);
  if (lw.stage)
    lw.stage_recompute = recompute_reasons(tr.g, out, leaf_axes, required);
  if (lw.extended)
    lw.extended_recompute = recompute_reasons(tr.g, out, leaf_axes, cuts.roots);
  return lw;
}

}  // namespace ir
}  // namespace smkov

#endif  // SMKOV_IR_LOWERING_H
