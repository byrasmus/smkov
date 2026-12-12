// IR lowering to row functions and axis table programs.

#ifndef SMKOV_IR_LOWERING_H
#define SMKOV_IR_LOWERING_H

#include <smkov/ir/emit_cpp.h>
#include <smkov/ir/table.h>

namespace smkov {
namespace ir {

// ---- lowering ------------------------------------------------------------------------------

// The largest graph (size()) the compiled path takes. Matrix products use
// loops, but general loops and vector expressions can still produce large
// straight-line code; larger traces stay in the binding's interpreter.
constexpr int kMaxCompiled = 400;

// A table of a lowered function: a finite number, or the source of a part.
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

// A one-output trace lowered for compilation: the source of the whole
// function, and, for a function of `t`, `d` and data columns, either cuts
// into smaller tables (`tables`, per term its factors) or staged
// subexpressions (`stage`, and `extended` with the optional roots too).
// `columns` are the arguments that are data columns.
struct Lowered {
  bool ok = false;
  Cpp main;
  bool has_tables = false;
  std::vector<std::vector<TablePart>> tables;
  bool has_table_graph = false;
  Graph table_graph;
  std::shared_ptr<Stage> stage;
  std::shared_ptr<Stage> extended;
  // recompute_reasons() of the whole function as one row, of its stage and
  // of the extension
  int recompute = 0;
  int stage_recompute = 0;
  int extended_recompute = 0;
  // Why shared tables that the function could have had were left out. The function
  // is then evaluated whole, with the same values.
  std::string failure;
};

inline Lowered lower(const Trace& tr, const std::vector<std::string>& formals,
                     const std::vector<std::string>& columns, bool emit_code = true) {
  Lowered lw;
  if (tr.out.size() != 1 || size(tr.g, tr.out) > kMaxCompiled)
    return lw;
  const int out = tr.out[0];
  lw.main = to_cpp(tr, out, formals, false, {}, {}, emit_code);
  lw.ok = true;
  const int n_axes =
      (lw.main.uses_t ? 1 : 0) + (lw.main.uses_d ? 1 : 0) + (columns.empty() ? 0 : 1);
  if (n_axes < 2)
    return lw;
  // time and duration keep their own axes even when listed as columns too
  std::map<std::string, Axes> leaf_axes{{"t", {"n"}}, {"d", {"k"}}};
  for (const auto& c : columns)
    leaf_axes.emplace(c, Axes{"b"});
  const auto table = [&](int i) {
    TablePart p;
    if (tr.g.op[i] == "const" && std::isfinite(tr.g.val[i])) {
      p.number = true;
      p.value = tr.g.val[i];
    } else {
      p.cpp = std::make_shared<Cpp>(to_cpp(tr, i, formals, true, {}, {}, emit_code));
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
      const auto table_from_split = [&](int i) {
        TablePart p;
        if (split_tr.g.op[i] == "const" && std::isfinite(split_tr.g.val[i])) {
          p.number = true;
          p.value = split_tr.g.val[i];
        } else {
          p.cpp = std::make_shared<Cpp>(to_cpp(split_tr, i, formals, true, {}, {}, emit_code));
        }
        return p;
      };
      std::vector<std::vector<TablePart>> tables;
      for (const auto& term : roots) {
        std::vector<TablePart> parts;
        for (int i : term)
          parts.push_back(table_from_split(i));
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
        s->tables.push_back(table(i));
        const TablePart& p = s->tables.back();
        // a staged value is computed, never a plain number
        if (p.number)
          return nullptr;
        if (p.cpp->uses_d)
          duration.push_back(i);
      }
      s->cuts = at;
      s->duration_cuts = duration;
      s->row = to_cpp(tr, out, formals, true, at, duration, emit_code);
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

// ---- the axis table program ------------------------------------------------------------------

// A pointwise program for smkov::table::IrTable (smkov/tabulate.h): per
// needed node its operation code (index in kTableOps), first and second
// operand (zero-based rows; for an input, its position in `inputs`) and
// literal. `operations` are the rows that compute; `math` whether one is an
// elementary function. Empty (ok false) when the graph uses unsupported
// operations or exceeds the table interpreter's capacity.
inline const std::vector<std::string>& table_ops() {
  static const std::vector<std::string> ops{
      "leaf", "const", "+",   "-",     "*",     "/",   "neg",   "abs",     "pmin",
      "pmax", "exp",   "log", "log1p", "expm1", "sin", "cos",   "tanh",    "sqrt",
      "<",    "<=",    ">",   ">=",    "==",    "!=",  "floor", "ceiling", "trunc",
      "not",  "&",     "|",   "^",     "%%",    "%/%", "ifelse"};
  return ops;
}

struct TableProgram {
  bool ok = false;
  std::vector<int> op;
  std::vector<int> x;
  std::vector<int> y;
  std::vector<double> literals;
  std::vector<int> operations;      // rows (zero-based) that compute
  std::vector<int> operation_node;  // their graph ids
  std::vector<Axes> operation_inputs;
  bool math = false;
};

inline TableProgram table_program(const Graph& g, int out, const std::vector<std::string>& inputs) {
  TableProgram p;
  const std::vector<int> nodes = reachable(g, {out});
  if (nodes.size() > table::kIrMaxNodes)
    return p;
  const auto& ops = table_ops();
  std::vector<int> slot(g.size(), -1);
  std::map<std::string, Axes> self;
  for (const auto& b : inputs)
    self[b] = Axes{b};
  const std::vector<Axes> input_axes = axes(g, self, inputs);
  for (std::size_t j = 0; j < nodes.size(); ++j) {
    const int i = nodes[j];
    std::string nm = g.op[i];
    if (nm == "ext")
      nm = "leaf";
    else if (nm == "min")
      nm = "pmin";
    else if (nm == "max")
      nm = "pmax";
    else if (nm == "sum")
      nm = "+";
    else if (nm == "prod")
      nm = "*";
    const auto it = std::find(ops.begin(), ops.end(), nm);
    if (it == ops.end())
      return TableProgram();
    const int code = static_cast<int>(it - ops.begin());
    const std::size_t operands = g.args[i].size();
    const bool foldable = code == table::IR_ADD || code == table::IR_MUL || code == table::IR_MIN ||
                          code == table::IR_MAX;
    const bool binary = (code >= table::IR_ADD && code <= table::IR_DIV) || code == table::IR_MIN ||
                        code == table::IR_MAX || (code >= table::IR_LT && code <= table::IR_NE) ||
                        (code >= table::IR_AND && code <= table::IR_IDIV);
    if (code == table::IR_IFELSE) {
      if (operands != 3 || p.op.size() + 1 > table::kIrMaxNodes)
        return TableProgram();
      const int row = static_cast<int>(p.op.size());
      p.op.push_back(code);
      p.x.push_back(slot[g.args[i][0]]);
      p.y.push_back(slot[g.args[i][1]]);
      p.literals.push_back(static_cast<double>(slot[g.args[i][2]]));
      slot[i] = row;
      p.operations.push_back(row);
      p.operation_node.push_back(i);
      p.operation_inputs.push_back(input_axes[i]);
      continue;
    }
    if (foldable && operands > 2) {
      if (p.op.size() + (operands - 1) > table::kIrMaxNodes)
        return TableProgram();
      int acc = slot[g.args[i][0]];
      for (std::size_t k = 1; k < operands; ++k) {
        const int row = static_cast<int>(p.op.size());
        p.op.push_back(code);
        p.x.push_back(acc);
        p.y.push_back(slot[g.args[i][k]]);
        p.literals.push_back(missing_value());
        acc = row;
      }
      slot[i] = acc;
      p.operations.push_back(acc);
      p.operation_node.push_back(i);
      p.operation_inputs.push_back(input_axes[i]);
      continue;
    }
    const bool computes = code != table::IR_INPUT && code != table::IR_LITERAL;
    if ((binary && operands != 2) || (computes && !binary && operands != 1))
      return TableProgram();
    if (p.op.size() + 1 > table::kIrMaxNodes)
      return TableProgram();
    int x = 0;
    int y = 0;
    if (computes) {
      x = slot[g.args[i][0]];
      y = slot[g.args[i][operands > 1 ? 1 : 0]];
    } else if (code == table::IR_INPUT) {
      const std::string key = g.op[i] == "ext" ? "ext:" + g.name[i] : g.name[i];
      const auto at = std::find(inputs.begin(), inputs.end(), key);
      if (at == inputs.end() && g.op[i] == "ext")
        return TableProgram();
      x = at == inputs.end() ? -1 : static_cast<int>(at - inputs.begin());
    }
    const int row = static_cast<int>(p.op.size());
    p.op.push_back(code);
    p.x.push_back(x);
    p.y.push_back(y);
    p.literals.push_back(g.val[i]);
    slot[i] = row;
    if (computes) {
      p.operations.push_back(row);
      p.operation_node.push_back(i);
      p.operation_inputs.push_back(input_axes[i]);
    }
    p.math = p.math || (code >= table::IR_MATH && code < table::IR_SQRT);
  }
  p.ok = true;
  return p;
}

// ---- duration arrivals --------------------------------------------------------------------

// The first step at which each distinct duration value arrives (values[i]
// arrives at steps[i]); +0 and -0 count as distinct values. In order of the
// steps, ties in their original order.
inline std::vector<int> duration_arrivals(const std::vector<double>& values,
                                          const std::vector<int>& steps) {
  std::vector<std::size_t> ord(values.size());
  for (std::size_t i = 0; i < ord.size(); ++i)
    ord[i] = i;
  std::stable_sort(ord.begin(), ord.end(),
                   [&](std::size_t a, std::size_t b) { return steps[a] < steps[b]; });
  std::vector<int> out;
  std::vector<double> seen;
  for (std::size_t j : ord) {
    const double v = values[j];
    bool dup = false;
    for (double s : seen) {
      if (s == v && std::signbit(s) == std::signbit(v))
        dup = true;
      if (std::isnan(s) && std::isnan(v))
        dup = true;
    }
    if (!dup) {
      seen.push_back(v);
      out.push_back(steps[j]);
    }
  }
  return out;
}

}  // namespace ir
}  // namespace smkov

#endif  // SMKOV_IR_LOWERING_H
