// smkov IR graph optimizer (shared by CPU JIT and OpenCL GPU lowering).
//
// Applies IEEE-754-safe compile-time passes over smkov::ir::Graph (IR v2):
//   * Constant folding for unary/binary arithmetic, math, comparisons, and logic.
//   * Dead-branch elimination for ifelse(const, a, b) and short-circuit & / |.
//   * Simplification of multiplication and division by +/-1 and double negation.
//   * Common subexpression elimination and automatic
//     dead-code elimination of unreachable subgraphs.
//
// Preserves staged cut nodes verbatim (never folded away) and returns remapped
// output and cut node ids. No language runtime is included.

#ifndef SMKOV_IR_OPT_H
#define SMKOV_IR_OPT_H

#include <smkov/cpu/plugin.h>
#include <smkov/ir/lowering.h>
#include <smkov/ir/r_ops.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace smkov {
namespace ir {

struct OptimizedGraph {
  Graph g;
  std::vector<int> outs;
  std::vector<int> cuts;
};

namespace detail {

inline bool is_exact_const(const Graph& g, int id, double v) {
  return id >= 0 && g.op[id] == "const" && !std::isnan(g.val[id]) && g.val[id] == v;
}

inline bool eval_const_unary(const std::string& op, double x, double& out) {
  if (op == "neg") {
    out = -x;
    return true;
  }
  if (op == "abs") {
    out = std::fabs(x);
    return true;
  }
  if (op == "sqrt") {
    out = std::sqrt(x);
    return true;
  }
  if (op == "exp") {
    out = std::exp(x);
    return true;
  }
  if (op == "expm1") {
    out = std::expm1(x);
    return true;
  }
  if (op == "log") {
    out = std::log(x);
    return true;
  }
  if (op == "log1p") {
    out = std::log1p(x);
    return true;
  }
  if (op == "sin") {
    out = std::sin(x);
    return true;
  }
  if (op == "cos") {
    out = std::cos(x);
    return true;
  }
  if (op == "tanh") {
    out = std::tanh(x);
    return true;
  }
  if (op == "floor") {
    out = std::floor(x);
    return true;
  }
  if (op == "ceiling") {
    out = std::ceil(x);
    return true;
  }
  if (op == "trunc") {
    out = std::trunc(x);
    return true;
  }
  if (op == "not") {
    out = sm_r_ops::logical_not(x);
    return true;
  }
  return false;
}

inline bool eval_const_binary(const std::string& op, double a, double b, double& out) {
  if (op == "+") {
    out = a + b;
    return true;
  }
  if (op == "-") {
    out = a - b;
    return true;
  }
  if (op == "*") {
    out = a * b;
    return true;
  }
  if (op == "/") {
    out = a / b;
    return true;
  }
  if (op == "^") {
    out = std::pow(a, b);
    return true;
  }
  if (op == "%%") {
    out = sm_r_ops::mod(a, b);
    return true;
  }
  if (op == "%/%") {
    out = sm_r_ops::intdiv(a, b);
    return true;
  }
  if (op == "pmin" || op == "min") {
    out = sm_r_ops::pmin(a, b);
    return true;
  }
  if (op == "pmax" || op == "max") {
    out = sm_r_ops::pmax(a, b);
    return true;
  }
  if (op == "<") {
    out = sm_r_ops::compared(a, b, a < b);
    return true;
  }
  if (op == "<=") {
    out = sm_r_ops::compared(a, b, a <= b);
    return true;
  }
  if (op == ">") {
    out = sm_r_ops::compared(a, b, a > b);
    return true;
  }
  if (op == ">=") {
    out = sm_r_ops::compared(a, b, a >= b);
    return true;
  }
  if (op == "==") {
    out = sm_r_ops::compared(a, b, a == b);
    return true;
  }
  if (op == "!=") {
    out = sm_r_ops::compared(a, b, a != b);
    return true;
  }
  if (op == "&") {
    out = sm_r_ops::logical_and(a, b);
    return true;
  }
  if (op == "|") {
    out = sm_r_ops::logical_or(a, b);
    return true;
  }
  return false;
}

}  // namespace detail

// Optimize `g` for outputs `outs` while preserving any staged `cuts` as opaque
// barrier nodes. Returns a compact graph containing only live nodes needed by
// the optimized outputs (with `outs` and `cuts` remapped to the new graph).
inline OptimizedGraph optimize(const Graph& g, const std::vector<int>& outs,
                               const std::vector<int>& cuts = {}) {
  OptimizedGraph res;
  const int gn = g.size();
  if (outs.empty())
    return res;
  for (int o : outs) {
    if (o < 0 || o >= gn)
      return res;
  }
  std::vector<char> is_cut(static_cast<std::size_t>(gn), 0);
  for (int c : cuts) {
    if (c >= 0 && c < gn)
      is_cut[c] = 1;
  }

  const std::vector<int> order = cuts.empty() ? reachable(g, outs) : part_order(g, outs, cuts);

  Graph work;
  auto add_const = [&](double v) -> int { return work.add("const", {}, v); };

  std::vector<int> remap(static_cast<std::size_t>(gn), -1);

  for (int id : order) {
    if (is_cut[id]) {
      // Preserve staged cut nodes verbatim so downstream staging maps match 1:1.
      remap[id] = work.add("leaf", {}, missing_value(), ("__sm_cut_" + std::to_string(id)).c_str());
      continue;
    }
    const std::string& op = g.op[id];
    std::vector<int> a;
    a.reserve(g.args[id].size());
    for (int arg : g.args[id])
      a.push_back(remap[arg]);

    if (op == "const") {
      remap[id] = add_const(g.val[id]);
      continue;
    }
    if (op == "leaf" || op == "ext" || op == "table" || op == "ext_table") {
      remap[id] = work.add(op, {}, g.val[id], g.name[id].c_str());
      continue;
    }

    // 1. Constant folding for unary ops.
    if (a.size() == 1 && work.op[a[0]] == "const") {
      double cv = 0.0;
      if (detail::eval_const_unary(op, work.val[a[0]], cv)) {
        remap[id] = add_const(cv);
        continue;
      }
    }

    // 2. Constant folding for binary ops.
    if (a.size() == 2 && work.op[a[0]] == "const" && work.op[a[1]] == "const") {
      double cv = 0.0;
      if (detail::eval_const_binary(op, work.val[a[0]], work.val[a[1]], cv)) {
        remap[id] = add_const(cv);
        continue;
      }
    }

    // 3. Dead-branch elimination for ifelse(const, t, f).
    if (op == "ifelse" && a.size() == 3 && work.op[a[0]] == "const") {
      const double cv = work.val[a[0]];
      if (std::isnan(cv)) {
        remap[id] = add_const(std::numeric_limits<double>::quiet_NaN());
      } else {
        remap[id] = (cv != 0.0) ? a[1] : a[2];
      }
      continue;
    }

    // 4. Short-circuit three-valued logic with known constants.
    if (op == "&" && a.size() == 2) {
      if (detail::is_exact_const(work, a[0], 0.0) || detail::is_exact_const(work, a[1], 0.0)) {
        remap[id] = add_const(0.0);
        continue;
      }
    }
    if (op == "|" && a.size() == 2) {
      const bool t0 =
          work.op[a[0]] == "const" && !std::isnan(work.val[a[0]]) && work.val[a[0]] != 0.0;
      const bool t1 =
          work.op[a[1]] == "const" && !std::isnan(work.val[a[1]]) && work.val[a[1]] != 0.0;
      if (t0 || t1) {
        remap[id] = add_const(1.0);
        continue;
      }
    }

    // 5. Exact identities. Keep the source operations and operand order where
    // a rewrite would change intermediate rounding or the sign of zero.
    if (op == "neg" && a.size() == 1 && work.op[a[0]] == "neg") {
      remap[id] = work.args[a[0]][0];
      continue;
    }
    if (op == "*" && a.size() == 2) {
      if (detail::is_exact_const(work, a[0], 1.0)) {
        remap[id] = a[1];
        continue;
      }
      if (detail::is_exact_const(work, a[1], 1.0)) {
        remap[id] = a[0];
        continue;
      }
      if (detail::is_exact_const(work, a[0], -1.0)) {
        remap[id] = work.add("neg", {a[1]});
        continue;
      }
      if (detail::is_exact_const(work, a[1], -1.0)) {
        remap[id] = work.add("neg", {a[0]});
        continue;
      }
    }
    if (op == "/" && a.size() == 2) {
      if (detail::is_exact_const(work, a[1], 1.0)) {
        remap[id] = a[0];
        continue;
      }
      if (detail::is_exact_const(work, a[1], -1.0)) {
        remap[id] = work.add("neg", {a[0]});
        continue;
      }
    }
    if ((op == "sum" || op == "prod") && a.size() >= 2) {
      bool all_const = true;
      for (int ai : a) {
        if (work.op[ai] != "const") {
          all_const = false;
          break;
        }
      }
      if (all_const) {
        double acc = work.val[a[0]];
        for (std::size_t j = 1; j < a.size(); ++j) {
          acc = (op == "sum") ? (acc + work.val[a[j]]) : (acc * work.val[a[j]]);
        }
        remap[id] = add_const(acc);
        continue;
      }
    }

    remap[id] = work.add(op, a, g.val[id]);
  }

  // Compact `work` to only nodes reachable from remapped outputs (true DCE).
  std::vector<int> work_outs;
  work_outs.reserve(outs.size());
  for (int o : outs)
    work_outs.push_back(remap[o]);

  const std::vector<int> live = reachable(work, work_outs);
  std::vector<int> compact(static_cast<std::size_t>(work.size()), -1);
  for (int wid : live) {
    std::vector<int> ca;
    ca.reserve(work.args[wid].size());
    for (int arg : work.args[wid])
      ca.push_back(compact[arg]);
    const char* nm = (work.op[wid] == "leaf" || work.op[wid] == "ext" || work.op[wid] == "table" ||
                      work.op[wid] == "ext_table")
                         ? work.name[wid].c_str()
                         : nullptr;
    compact[wid] = res.g.add(work.op[wid], ca, work.val[wid], nm);
  }
  res.outs.reserve(outs.size());
  for (int wo : work_outs)
    res.outs.push_back(compact[wo]);
  res.cuts.reserve(cuts.size());
  for (int c : cuts) {
    const int wc = (c >= 0 && c < gn) ? remap[c] : -1;
    res.cuts.push_back((wc >= 0 && wc < work.size()) ? compact[wc] : -1);
  }
  return res;
}

// How a row function reads tables that were computed before it runs, in the
// layout of to_cpp() and ir_stage_inputs(): par entry `stage_par_start` is the
// time table, table_par(j) the table of cut j and duration_par() the distinct
// durations (when a cut varies over duration). x[b_data_col] holds the index of
// the individual.
struct StageConfig {
  bool active = false;
  int stage_par_start = 0;
  int b_data_col = 0;
  std::vector<int> cuts;           // 0-based graph node ids
  std::vector<char> cut_varies_d;  // 1 if the cut varies over duration, else 0

  int table_par(int cut) const {
    return stage_par_start + 1 + cut;
  }
  int duration_par() const {
    return table_par(static_cast<int>(cuts.size()));
  }
};

// An optimized graph and the nodes a staged function computes from it.
struct StagedGraph {
  Graph g;
  std::vector<int> outs;
  std::vector<int> nodes;         // in operand order; a cut without its operands
  std::vector<int> cut_of;        // per node: its cut, or -1
  bool any_duration_cut = false;  // also counts cuts that were optimized away
};

inline StagedGraph staged_graph(const Graph& graph, const std::vector<int>& outs,
                                const StageConfig& stage) {
  OptimizedGraph opt = optimize(graph, outs, stage.active ? stage.cuts : std::vector<int>{});
  StagedGraph out;
  out.g = std::move(opt.g);
  out.outs = std::move(opt.outs);
  out.cut_of.assign(static_cast<std::size_t>(out.g.size()), -1);
  std::vector<int> live_cuts;
  if (stage.active) {
    for (std::size_t j = 0; j < stage.cuts.size(); ++j) {
      out.any_duration_cut = out.any_duration_cut || stage.cut_varies_d[j];
      if (opt.cuts[j] >= 0) {
        out.cut_of[opt.cuts[j]] = static_cast<int>(j);
        live_cuts.push_back(opt.cuts[j]);
      }
    }
  }
  out.nodes = stage.active ? part_order(out.g, out.outs, live_cuts) : reachable(out.g, out.outs);
  return out;
}

// Backend-neutral binding of a compiled sm_row_fn to its IR graph, data columns
// x[b * nx + col], parameter offsets par[off], and optional staging config.
// Shared across CPU row grouping, duration-prefix analysis, and OpenCL emission.
struct IrBinding {
  Graph graph;
  int out = 0;
  std::map<std::string, int> data_col;     // leaf name -> column in x
  std::map<std::string, int> par_off;      // leaf/ext base name -> offset in par
  std::map<std::string, int> par_len_map;  // leaf/ext base name -> runtime length in par
  std::size_t par_len = 0;                 // optional override when par_len > 0
  StageConfig stage;
  int par_head_base = 0;  // of a staged function: 0 in compiled modules, 1 in bytecode
};

// Registry key: (fn, par) distinguishes shared stateless entry points such as
// smkov::jit::ir_row_eval, while (fn, nullptr) keys unique compiled pointers.
using IrKey = std::pair<sm_row_fn, const double*>;

// Thread-safe registry associating host sm_row_fn pointers (and optionally their
// parameter buffer pointers for shared bytecode evaluators) with their IR binding.
class IrRegistry {
 public:
  void register_fn(sm_row_fn fn, IrBinding binding, const double* par = nullptr) {
    if (fn == nullptr)
      return;
    std::lock_guard<std::mutex> lock(mu_);
    if (par != nullptr) {
      const IrKey key{fn, par};
      if (par_map_.find(key) == par_map_.end()) {
        par_fifo_.push_back(key);
        if (par_fifo_.size() > kMaxParEntries) {
          par_map_.erase(par_fifo_.front());
          par_fifo_.pop_front();
        }
      }
      par_map_[key] = std::move(binding);
    } else {
      map_[fn] = std::move(binding);
    }
  }

  bool find(sm_row_fn fn, IrBinding& out, const double* par = nullptr) const {
    if (fn == nullptr)
      return false;
    std::lock_guard<std::mutex> lock(mu_);
    if (par != nullptr) {
      auto pit = par_map_.find(IrKey{fn, par});
      if (pit != par_map_.end()) {
        out = pit->second;
        return true;
      }
    }
    auto it = map_.find(fn);
    if (it == map_.end())
      return false;
    out = it->second;
    return true;
  }

  IrKey resolve_key(sm_row_fn fn, const double* par = nullptr) const {
    if (fn == nullptr)
      return IrKey{nullptr, nullptr};
    std::lock_guard<std::mutex> lock(mu_);
    if (par != nullptr && par_map_.find(IrKey{fn, par}) != par_map_.end()) {
      return IrKey{fn, par};
    }
    return IrKey{fn, nullptr};
  }

  bool contains(sm_row_fn fn, const double* par = nullptr) const {
    if (fn == nullptr)
      return false;
    std::lock_guard<std::mutex> lock(mu_);
    if (par != nullptr && par_map_.find(IrKey{fn, par}) != par_map_.end())
      return true;
    return map_.find(fn) != map_.end();
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mu_);
    map_.clear();
    par_map_.clear();
    par_fifo_.clear();
  }

 private:
  static constexpr std::size_t kMaxParEntries = 1024;
  mutable std::mutex mu_;
  std::unordered_map<sm_row_fn, IrBinding> map_;
  std::map<IrKey, IrBinding> par_map_;
  std::deque<IrKey> par_fifo_;
};

inline IrRegistry& global_ir_registry() {
  static IrRegistry reg;
  return reg;
}

}  // namespace ir
}  // namespace smkov

#endif  // SMKOV_IR_OPT_H
