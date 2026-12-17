// Axis analysis and partitioning of IR expressions.

#ifndef SMKOV_IR_AXES_H
#define SMKOV_IR_AXES_H

#include <smkov/base/error.h>
#include <smkov/ir/graph.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace smkov {
namespace ir {

// ---- axis sets ------------------------------------------------------------------------

using Axes = std::vector<std::string>;

// The elements of `order` that are in `x`, in the order of `order`.
inline Axes ordered(const Axes& order, const Axes& x) {
  Axes out;
  for (const std::string& a : order) {
    if (std::find(x.begin(), x.end(), a) != x.end() &&
        std::find(out.begin(), out.end(), a) == out.end()) {
      out.push_back(a);
    }
  }
  return out;
}

// The axis set of every node: a leaf has the axes leaf_axes gives its base
// name (none when absent), a const or ext none, any other node the union of
// its arguments', each in the order of `order`.
inline std::vector<Axes> axes(const Graph& g, const std::map<std::string, Axes>& leaf_axes,
                              const Axes& order = {"b", "n", "k"}) {
  std::vector<Axes> out(g.size());
  for (int i = 0; i < g.size(); ++i) {
    const std::string& o = g.op[i];
    if (o == "leaf") {
      const auto hit = leaf_axes.find(leaf_base(g.name[i]));
      out[i] = hit == leaf_axes.end() ? Axes() : ordered(order, hit->second);
    } else if (o == "const" || o == "ext" || o == "table" || o == "ext_table") {
      out[i] = Axes();
    } else {
      Axes all;
      for (int a : g.args[i])
        all.insert(all.end(), out[a].begin(), out[a].end());
      out[i] = ordered(order, all);
    }
  }
  return out;
}

inline std::string axes_key(const Axes& a) {
  if (a.empty())
    return "{}";
  std::string key;
  for (std::size_t j = 0; j < a.size(); ++j)
    key += (j ? "," : "") + a[j];
  return key;
}

// ---- the split by axes ------------------------------------------------------------------

struct SplitPart {
  Axes axes;
  std::vector<int> ids;       // nodes whose product is the part
  std::vector<char> inverse;  // whether node ids[j] divides
};

namespace detail {
inline void sum_terms(const Graph& g, int id, bool negative,
                      std::vector<std::pair<int, bool>>& out) {
  const std::string& o = g.op[id];
  const auto& a = g.args[id];
  if (o == "+" && a.size() == 2) {
    sum_terms(g, a[0], negative, out);
    sum_terms(g, a[1], negative, out);
  } else if (o == "-" && a.size() == 2) {
    sum_terms(g, a[0], negative, out);
    sum_terms(g, a[1], !negative, out);
  } else if (o == "neg") {
    sum_terms(g, a[0], !negative, out);
  } else {
    out.emplace_back(id, negative);
  }
}

inline void prod_factors(const Graph& g, int id, bool inverse,
                         std::vector<std::pair<int, bool>>& out) {
  const std::string& o = g.op[id];
  const auto& a = g.args[id];
  if (o == "*" && a.size() == 2) {
    prod_factors(g, a[0], inverse, out);
    prod_factors(g, a[1], inverse, out);
  } else if (o == "/" && a.size() == 2) {
    prod_factors(g, a[0], inverse, out);
    prod_factors(g, a[1], !inverse, out);
  } else {
    out.emplace_back(id, inverse);
  }
}

inline bool costly_scalar(const std::string& op) {
  return op == "exp" || op == "expm1" || op == "log" || op == "log1p" || op == "sin" ||
         op == "cos" || op == "tanh" || op == "sm_lookup" || op == "sm_interp";
}

inline bool is_costly_op(const std::string& op) {
  return costly_scalar(op) || op == "dot" || op == "sm_find_interval";
}

inline int costly_op_weight(const std::string& op, std::size_t arity = 0) {
  if (op == "sm_find_interval" || (op == "dot" && arity >= 32))
    return 2;
  return costly_scalar(op) ? 1 : 0;
}
}  // namespace detail

// The output of a one-output graph as a sum of products, each factor on the
// smallest axis set it can have: the top-level sum is split at +, - and
// negation, each term at * and / (a divisor becomes a factor 1 / divisor),
// and the factors of a term are grouped by axis set in order of first
// appearance; a factor with no axes joins the first group that has axes.
// exp() of a sum is not split. A negative term gets a factor const(-1),
// which may be a new node of g.
inline std::vector<std::vector<SplitPart>> split(Graph& g, int out,
                                                 const std::map<std::string, Axes>& leaf_axes) {
  check_id(g, out);
  const std::vector<Axes> ax = axes(g, leaf_axes);
  const int known = static_cast<int>(ax.size());
  std::vector<std::pair<int, bool>> terms;
  detail::sum_terms(g, out, false, terms);
  std::vector<std::vector<SplitPart>> result;
  for (const auto& term : terms) {
    std::vector<std::pair<int, bool>> factors;
    if (term.second)
      factors.emplace_back(g.add("const", {}, -1.0), false);
    detail::prod_factors(g, term.first, false, factors);
    std::vector<std::string> keys;
    for (const auto& f : factors)
      keys.push_back(axes_key(f.first < known ? ax[f.first] : Axes()));
    auto first =
        std::find_if(keys.begin(), keys.end(), [](const std::string& k) { return k != "{}"; });
    if (first != keys.end()) {
      const std::string fill = *first;
      for (auto& k : keys)
        if (k == "{}")
          k = fill;
    }
    std::vector<std::string> groups;
    for (const auto& k : keys)
      if (std::find(groups.begin(), groups.end(), k) == groups.end())
        groups.push_back(k);
    std::vector<SplitPart> parts;
    for (const std::string& k : groups) {
      SplitPart p;
      if (k != "{}") {
        std::size_t start = 0;
        while (true) {
          const auto comma = k.find(',', start);
          p.axes.push_back(k.substr(start, comma - start));
          if (comma == std::string::npos)
            break;
          start = comma + 1;
        }
      }
      for (std::size_t j = 0; j < factors.size(); ++j) {
        if (keys[j] != k)
          continue;
        p.ids.push_back(factors[j].first);
        p.inverse.push_back(factors[j].second);
      }
      parts.push_back(std::move(p));
    }
    result.push_back(std::move(parts));
  }
  return result;
}

// ---- cuts into smaller tables ------------------------------------------------------------

// An output on all three grid axes ("b", "n", "k") cut into smaller tables:
// a root sum gives its two terms, and a term that is a product on all three
// axes gives its two factors. Empty when the output is not such a sum or
// product, or when a part would still need all three axes. The cut keeps
// every binary operation and its association.
inline std::vector<std::vector<int>> table_roots(const Graph& g, int root,
                                                 const std::map<std::string, Axes>& leaf_axes) {
  check_id(g, root);
  if (g.op[root] != "+" && g.op[root] != "*")
    return {};
  const std::vector<Axes> ax = axes(g, leaf_axes);
  if (ax[root].size() != 3)
    return {};
  const std::vector<int> terms = g.op[root] == "+" ? g.args[root] : std::vector<int>{root};
  std::vector<std::vector<int>> factors;
  for (int i : terms)
    factors.push_back(g.op[i] == "*" && ax[i].size() == 3 ? g.args[i] : std::vector<int>{i});
  for (const auto& term : factors)
    for (int i : term)
      if (ax[i].size() == 3)
        return {};
  return factors;
}

// Recursive axis-aware table splitting for both 2-axis and 3-axis outputs:
// flattens top-level `+` and nested `*` products, hoists positive constants out
// of `ifelse(cond, c, 0)`, and factors separable `exp(a + b)` (including
// distributed `c * (a + b)`) into products of 1-axis `exp()` tables.
// May append derived factor nodes to `g`.
inline std::vector<std::vector<int>> split_table_roots(
    Graph& g, int root, const std::map<std::string, Axes>& leaf_axes) {
  check_id(g, root);
  std::vector<Axes> ax = axes(g, leaf_axes);
  const std::size_t root_dim = ax[root].size();
  if (root_dim < 2)
    return {};

  auto refresh_axes = [&]() { ax = axes(g, leaf_axes); };

  constexpr std::size_t kMaxSplitItems = 32u;
  auto flatten_sum = [&](int id, std::vector<int>& out, auto&& self) -> void {
    if (out.size() > kMaxSplitItems)
      return;
    if (g.op[id] == "+" && g.args[id].size() == 2 && ax[id].size() == root_dim) {
      self(g.args[id][0], out, self);
      self(g.args[id][1], out, self);
    } else {
      out.push_back(id);
    }
  };
  auto flatten_prod = [&](int id, std::vector<int>& out, auto&& self) -> void {
    if (out.size() > kMaxSplitItems)
      return;
    if (g.op[id] == "*" && g.args[id].size() == 2 && ax[id].size() >= 2) {
      self(g.args[id][0], out, self);
      self(g.args[id][1], out, self);
    } else {
      out.push_back(id);
    }
  };
  // Collect signed additive terms inside exp(), distributing 0D scalar multipliers/divisors.
  auto collect_exp_terms = [&](int id, bool neg, std::vector<std::pair<int, bool>>& out,
                               auto&& self) -> void {
    if (out.size() > kMaxSplitItems)
      return;
    // Copies, as the calls below can add nodes and move the ones in the graph.
    const std::string o = g.op[id];
    const std::vector<int> a = g.args[id];
    if (o == "+" && a.size() == 2) {
      self(a[0], neg, out, self);
      self(a[1], neg, out, self);
    } else if (o == "-" && a.size() == 2) {
      self(a[0], neg, out, self);
      self(a[1], !neg, out, self);
    } else if (o == "neg" && a.size() == 1) {
      self(a[0], !neg, out, self);
    } else if (o == "*" && a.size() == 2 && (ax[a[0]].empty() || ax[a[1]].empty())) {
      const int sc = ax[a[0]].empty() ? a[0] : a[1];
      const int inner = ax[a[0]].empty() ? a[1] : a[0];
      std::vector<std::pair<int, bool>> sub;
      self(inner, false, sub, self);
      if (sub.size() > 1 && sub.size() <= kMaxSplitItems) {
        for (const auto& st : sub) {
          const int prod = g.add("*", {sc, st.first});
          out.emplace_back(prod, neg ^ st.second);
        }
        return;
      }
      out.emplace_back(id, neg);
    } else if (o == "/" && a.size() == 2 && ax[a[1]].empty()) {
      std::vector<std::pair<int, bool>> sub;
      self(a[0], false, sub, self);
      if (sub.size() > 1 && sub.size() <= kMaxSplitItems) {
        for (const auto& st : sub) {
          const int quot = g.add("/", {st.first, a[1]});
          out.emplace_back(quot, neg ^ st.second);
        }
        return;
      }
      out.emplace_back(id, neg);
    } else {
      out.emplace_back(id, neg);
    }
  };

  auto try_expand_factor = [&](int id, std::vector<int>& expanded) -> bool {
    const std::size_t dim = ax[id].size();
    if (dim < 2)
      return false;
    // 1. ifelse(cond, positive_const, 0.0) -> const * ifelse(cond, 1.0, 0.0)
    if (g.op[id] == "ifelse" && g.args[id].size() == 3) {
      const int c_id = g.args[id][1];
      const int z_id = g.args[id][2];
      if (g.op[c_id] == "const" && g.op[z_id] == "const" && std::isfinite(g.val[c_id]) &&
          g.val[c_id] > 0.0 && g.val[c_id] != 1.0 && !std::isnan(g.val[z_id]) &&
          g.val[z_id] == 0.0) {
        const int one = g.add("const", {}, 1.0);
        const int zero = g.add("const", {}, 0.0);
        const int ind = g.add("ifelse", {g.args[id][0], one, zero});
        refresh_axes();
        expanded.push_back(c_id);
        expanded.push_back(ind);
        return true;
      }
    }
    // 2. exp(u(ax1) + v(ax2) + ...) -> exp(u(ax1)) * exp(v(ax2)) * ...
    //    Only factor when every summand is at most 1D, so multi-axis inner
    //    subexpressions like exp(f(b, n) + g(k)) stay intact for stage_roots().
    if (g.op[id] == "exp" && g.args[id].size() == 1) {
      std::vector<std::pair<int, bool>> eterms;
      collect_exp_terms(g.args[id][0], false, eterms, collect_exp_terms);
      refresh_axes();
      if (eterms.size() < 2 || eterms.size() > kMaxSplitItems)
        return false;
      std::vector<std::string> keys;
      keys.reserve(eterms.size());
      for (const auto& et : eterms) {
        if (ax[et.first].size() > 1)
          return false;
        keys.push_back(axes_key(ax[et.first]));
      }
      // Fold 0D constants into the first non-empty axis group (keeps magnitudes centered).
      auto first_nz =
          std::find_if(keys.begin(), keys.end(), [](const std::string& k) { return k != "{}"; });
      if (first_nz == keys.end())
        return false;
      const std::string fill = *first_nz;
      for (auto& k : keys) {
        if (k == "{}")
          k = fill;
      }
      std::vector<std::string> groups;
      for (const std::string& k : keys) {
        if (std::find(groups.begin(), groups.end(), k) == groups.end())
          groups.push_back(k);
      }
      if (groups.size() < 2)
        return false;
      for (const std::string& gk : groups) {
        int acc = -1;
        for (std::size_t j = 0; j < eterms.size(); ++j) {
          if (keys[j] != gk)
            continue;
          const int tid = eterms[j].first;
          const bool neg = eterms[j].second;
          if (acc < 0) {
            acc = neg ? g.add("neg", {tid}) : tid;
          } else {
            acc = g.add(neg ? "-" : "+", {acc, tid});
          }
        }
        expanded.push_back(g.add("exp", {acc}));
      }
      refresh_axes();
      return true;
    }
    return false;
  };

  auto is_costly_subtree = [&](int id) -> bool {
    const std::vector<int> nodes = reachable(g, {id});
    for (int nd : nodes) {
      if (detail::is_costly_op(g.op[nd]) || g.op[nd] == "log2" || g.op[nd] == "log10") {
        return true;
      }
    }
    return false;
  };

  std::vector<int> terms;
  if (root_dim == 3) {
    flatten_sum(root, terms, flatten_sum);
    if (terms.size() > kMaxSplitItems)
      return {};
  } else {
    terms.push_back(root);
  }
  std::vector<std::vector<int>> result;
  bool any_split = (terms.size() > 1);
  bool any_benefit = false;
  for (int term : terms) {
    std::vector<int> raw_parts;
    flatten_prod(term, raw_parts, flatten_prod);
    if (raw_parts.size() > kMaxSplitItems)
      return {};
    std::vector<int> parts;
    for (int p : raw_parts) {
      std::vector<int> exp_p;
      if (try_expand_factor(p, exp_p)) {
        any_split = true;
        parts.insert(parts.end(), exp_p.begin(), exp_p.end());
      } else {
        parts.push_back(p);
      }
    }
    if (parts.size() > 1)
      any_split = true;
    // Fold any 0D factors into a single 1D factor (preferring non-'b' axes like 'n' or 'k'
    // so large per-individual 'b' vectors stay shared across transitions, and so factored
    // products keep minimal factor counts matching built-in fused kernels).
    {
      int target_1d = -1;
      for (std::size_t idx = 0; idx < parts.size(); ++idx) {
        if (ax[parts[idx]].size() == 1) {
          if (target_1d < 0 || *ax[parts[idx]].begin() != "b") {
            target_1d = static_cast<int>(idx);
            if (*ax[parts[idx]].begin() != "b")
              break;
          }
        }
      }
      if (target_1d >= 0) {
        std::vector<int> merged;
        merged.reserve(parts.size());
        int acc = parts[static_cast<std::size_t>(target_1d)];
        bool folded = false;
        for (std::size_t idx = 0; idx < parts.size(); ++idx) {
          if (static_cast<int>(idx) == target_1d)
            continue;
          if (ax[parts[idx]].empty()) {
            acc = g.add("*", {parts[idx], acc});
            folded = true;
          } else {
            merged.push_back(parts[idx]);
          }
        }
        if (folded) {
          merged.push_back(acc);
          parts.swap(merged);
          refresh_axes();
        }
      }
    }
    int full_dim_count = 0;
    bool has_costly_1d = false;
    bool has_1d = false;
    bool has_0d = false;
    for (int p : parts) {
      const std::size_t d = ax[p].size();
      if (d == 3)
        return {};
      if (d == root_dim) {
        ++full_dim_count;
      } else if (d == 1) {
        has_1d = true;
        if (is_costly_subtree(p))
          has_costly_1d = true;
      } else if (d == 0) {
        has_0d = true;
      }
    }
    if (root_dim == 3) {
      if (full_dim_count > 0)
        return {};
      any_benefit = true;
    } else {
      if (full_dim_count == 0) {
        any_benefit = true;
      } else if (full_dim_count == 1 &&
                 (has_costly_1d || (parts.size() > 1 && (has_1d || has_0d)))) {
        any_benefit = true;
      } else {
        return {};
      }
    }
    result.push_back(std::move(parts));
  }
  if (!any_split || !any_benefit)
    return {};
  return result;
}

// The most staged roots of one function; each is a table of its own.
constexpr int kMaxStageRoots = 32;
// The arithmetic (additions, multiplications, divisions, products of a dot
// product) that makes a subexpression worth a table of its own without a
// costly elementary function: about the cost of two of them.
constexpr int kStageArithmetic = 32;

// Subexpressions on fewer axes below an output on all three, worth sharing
// across the missing coordinates as staged tables: at most kMaxStageRoots,
// those with at least two costly operations first, then those with at least
// kStageArithmetic arithmetic operations (a polynomial in duration, say).
// `optional` lists the roots with a single costly operation, worth it only
// for large rows. Empty when a duration-dependent comparison, rounding or
// lookup would make a last-bit change pick another branch.
struct StageRoots {
  std::vector<int> roots;
  std::vector<int> optional;
};

namespace detail {

// What stage_roots() decides from, for the nodes reachable from `out`.
struct StageScores {
  std::vector<Axes> ax;
  std::vector<int> nodes;
  std::vector<char> branch_blocked;  // feeds into a duration-dependent branch, rounding, or index
  std::vector<char> heavy_arith;     // reaches kStageArithmetic operations
  std::vector<int> score;         // the weight of up to two costly operations at and below a node
  std::vector<char> substantial;  // worth a table of its own
  std::vector<char> candidate;    // a substantial node, or one costly duration operation beside one
  int candidates = 0;
};

inline std::vector<char> mark_duration_branches(const Graph& g, StageScores& s) {
  const int n = g.size();
  std::vector<char> duration(n, 0);
  for (int i = 0; i < n; ++i)
    duration[i] = std::find(s.ax[i].begin(), s.ax[i].end(), "k") != s.ax[i].end();
  // Block only subexpressions that feed into a duration-dependent discrete
  // decision (comparison, rounding, modulo, ifelse condition, or lookup index):
  // value branches and siblings cannot flip a branch from a last-bit rounding
  // difference, so they remain eligible for staging.
  s.branch_blocked.assign(n, 0);
  std::vector<int> branch_stack;
  const auto mark_blocked = [&](int id) {
    if (id >= 0 && id < n && !s.branch_blocked[id]) {
      s.branch_blocked[id] = 1;
      branch_stack.push_back(id);
    }
  };
  static const char* discrete_all_args[] = {
      "<", "<=", ">", ">=", "==", "!=", "floor", "ceiling", "trunc", "%%", "%/%"};
  for (int i : s.nodes) {
    if (!duration[i])
      continue;
    const std::string& op = g.op[i];
    if (op == "ifelse" || op == "sm_lookup" || op == "sm_interp" || op == "sm_find_interval") {
      if (!g.args[i].empty())
        mark_blocked(g.args[i][0]);
      continue;
    }
    for (const char* d : discrete_all_args) {
      if (op == d) {
        for (int a : g.args[i])
          mark_blocked(a);
        break;
      }
    }
  }
  while (!branch_stack.empty()) {
    const int cur = branch_stack.back();
    branch_stack.pop_back();
    for (int a : g.args[cur])
      mark_blocked(a);
  }
  return duration;
}

inline StageScores stage_scores(const Graph& g, int out,
                                const std::map<std::string, Axes>& leaf_axes) {
  check_id(g, out);
  StageScores s;
  s.ax = axes(g, leaf_axes);
  if (s.ax[out].size() != 3)
    return s;
  s.nodes = reachable(g, {out});
  const auto duration = mark_duration_branches(g, s);
  const int n = g.size();
  const auto is_any = [&](int i, std::initializer_list<const char*> ops) {
    for (const char* o : ops)
      if (g.op[i] == o)
        return true;
    return false;
  };
  std::vector<int> weight(n, 0);
  std::vector<char> costly(n, 0);
  for (int i = 0; i < n; ++i) {
    weight[i] = costly_op_weight(g.op[i], g.args[i].size());
    costly[i] = is_costly_op(g.op[i]) ? 1 : 0;
  }
  std::vector<std::vector<int>> work(n);
  s.score.assign(n, 0);
  // Whether the distinct arithmetic operations at and below a node (each
  // node once, however often its value is used) reach kStageArithmetic: a
  // search that stops as soon as they do.
  std::vector<int> own(n, 0);
  for (int i : s.nodes) {
    if (is_any(i, {"+", "-", "*", "/", "neg"}))
      own[i] = 1;
    if (is_any(i, {"dot", "sum", "prod"}))
      own[i] = static_cast<int>(g.args[i].size()) - 1;
  }
  std::vector<int> stamp(n, -1);
  std::vector<int> stack;
  const auto heavy_arithmetic = [&](int root) {
    std::int64_t total = 0;
    stack.assign(1, root);
    stamp[root] = root;
    while (!stack.empty()) {
      const int i = stack.back();
      stack.pop_back();
      total += own[i];
      if (total >= kStageArithmetic)
        return true;
      for (int a : g.args[i]) {
        if (stamp[a] == root)
          continue;
        stamp[a] = root;
        stack.push_back(a);
      }
    }
    return false;
  };
  for (int i : s.nodes) {
    std::vector<int> ops;
    if (weight[i] > 0)
      ops.push_back(i);
    for (int a : g.args[i])
      for (int w : work[a])
        ops.push_back(w);
    std::vector<int> unique_ops;
    for (int o : ops)
      if (std::find(unique_ops.begin(), unique_ops.end(), o) == unique_ops.end())
        unique_ops.push_back(o);
    std::stable_sort(unique_ops.begin(), unique_ops.end(),
                     [&](int a, int b) { return costly[a] > costly[b]; });
    if (unique_ops.size() > 2)
      unique_ops.resize(2);
    work[i] = unique_ops;
    bool any_costly = false;
    int sum = 0;
    for (int w : work[i]) {
      any_costly = any_costly || costly[w];
      sum += weight[w];
    }
    if (any_costly)
      s.score[i] = sum;
  }
  s.heavy_arith.assign(n, 0);
  s.substantial.assign(n, 0);
  bool any_substantial_duration = false;
  for (int i : s.nodes) {
    const std::size_t width = s.ax[i].size();
    const bool heavy = (width > 0 && width < 3 && s.score[i] < 2) ? heavy_arithmetic(i) : false;
    s.heavy_arith[i] = heavy ? 1 : 0;
    s.substantial[i] = !s.branch_blocked[i] && width > 0 && width < 3 && (s.score[i] >= 2 || heavy);
    any_substantial_duration = any_substantial_duration || (s.substantial[i] && duration[i]);
  }
  s.candidate.assign(n, 0);
  for (int i : s.nodes) {
    const bool narrow = !s.branch_blocked[i] && any_substantial_duration && s.ax[i].size() == 1 &&
                        duration[i] && s.score[i] == 1;
    s.candidate[i] = s.substantial[i] || narrow;
  }
  // A cheap wrapper with only constants/scalars around one substantial cut on the
  // same axes (e.g. 0.25 * g or -g) belongs with the consumer so different scaled
  // consumers share a single staged table for g.
  for (int i : s.nodes) {
    if (!s.candidate[i] || detail::is_costly_op(g.op[i]))
      continue;
    const std::string& op = g.op[i];
    if (op != "neg" && op != "+" && op != "-" && op != "*" && op != "/")
      continue;
    int sub_child = -1;
    bool peelable = true;
    for (int a : g.args[i]) {
      if (s.ax[a].empty() && g.op[a] == "const")
        continue;
      if (sub_child < 0 && s.substantial[a] && s.ax[a] == s.ax[i]) {
        sub_child = a;
      } else {
        peelable = false;
        break;
      }
    }
    if (peelable && sub_child >= 0) {
      s.candidate[i] = 0;
    }
  }
  for (int i : s.nodes)
    s.candidates += s.candidate[i];
  return s;
}

}  // namespace detail

inline StageRoots stage_roots(const Graph& g, int out,
                              const std::map<std::string, Axes>& leaf_axes) {
  const detail::StageScores s = detail::stage_scores(g, out, leaf_axes);
  if (s.candidates == 0)
    return StageRoots();
  std::vector<int> candidates;
  for (int i : s.nodes)
    if (s.candidate[i])
      candidates.push_back(i);
  std::vector<int> roots;
  for (int i : part_order(g, {out}, candidates)) {
    if (s.candidate[i] && std::find(roots.begin(), roots.end(), i) == roots.end())
      roots.push_back(i);
  }
  const std::vector<int>& score = s.score;
  std::stable_sort(roots.begin(), roots.end(),
                   [&](int a, int b) { return (score[a] >= 2) > (score[b] >= 2); });
  if (roots.size() > static_cast<std::size_t>(kMaxStageRoots))
    roots.resize(kMaxStageRoots);
  StageRoots r;
  r.roots = roots;
  for (int i : roots)
    if (score[i] == 1)
      r.optional.push_back(i);
  return r;
}

// Compact axis bitmask classifying each IR node's grid dependencies, including
// pure entry-time (t - d) dependence along cohort characteristics.
enum AxisMask : unsigned char {
  kAxisNone = 0,
  kAxisB = 1,
  kAxisN = 2,
  kAxisK = 4,
  kAxisEntry = 8  // depends on (n, k) exclusively via exact (t - d)
};

// Classify every node in `g` by its grid axes and prove which nodes depend on
// (t, d) exclusively through entry time e = t - d (for example demand(max(0, t - d))
// or supplier_price(t - d)). Any independent read of `t` or `d` clears kAxisEntry
// and sets the full kAxisN / kAxisK bits instead.
inline std::vector<unsigned char> axis_masks(const Graph& g,
                                             const std::map<std::string, Axes>& leaf_axes) {
  const std::vector<Axes> ax = axes(g, leaf_axes);
  const int n = g.size();
  std::vector<unsigned char> mask(static_cast<std::size_t>(n), kAxisNone);
  const auto is_leaf_named = [&](int id, const char* nm) {
    return id >= 0 && g.op[id] == "leaf" && g.name[id] == nm;
  };
  const auto is_neg_d = [&](int id) {
    return id >= 0 && g.op[id] == "neg" && g.args[id].size() == 1 && is_leaf_named(g.args[id][0], "d");
  };
  for (int i = 0; i < n; ++i) {
    unsigned char m = kAxisNone;
    for (const std::string& a : ax[i]) {
      if (a == "b")
        m |= kAxisB;
      else if (a == "n")
        m |= kAxisN;
      else if (a == "k")
        m |= kAxisK;
    }
    const std::string& op = g.op[i];
    const auto& args = g.args[i];
    if ((op == "-" && args.size() == 2 && is_leaf_named(args[0], "t") &&
         is_leaf_named(args[1], "d")) ||
        (op == "+" && args.size() == 2 &&
         ((is_leaf_named(args[0], "t") && is_neg_d(args[1])) ||
          (is_neg_d(args[0]) && is_leaf_named(args[1], "t"))))) {
      mask[i] = static_cast<unsigned char>((m & kAxisB) | kAxisEntry);
      continue;
    }
    if (!args.empty()) {
      bool any_entry = false;
      bool any_raw_nk = false;
      for (int a : args) {
        const unsigned char am = mask[a];
        if ((am & kAxisEntry) != 0)
          any_entry = true;
        if ((am & (kAxisN | kAxisK)) != 0)
          any_raw_nk = true;
      }
      if (any_entry && !any_raw_nk) {
        mask[i] = static_cast<unsigned char>((m & kAxisB) | kAxisEntry);
        continue;
      }
    }
    mask[i] = m;
  }
  return mask;
}

// Nodes reachable from `outs` whose (n, k) dependence is proven to flow solely
// through entry time (t - d) and that are worth hoisting (costly or feeding a
// non-entry consumer).
inline std::vector<int> entry_time_cuts(const Graph& g, const std::vector<int>& outs,
                                        const std::map<std::string, Axes>& leaf_axes) {
  const std::vector<unsigned char> masks = axis_masks(g, leaf_axes);
  const std::vector<int> nodes = reachable(g, outs);
  std::vector<char> has_costly(static_cast<std::size_t>(g.size()), 0);
  for (int i : nodes) {
    if ((masks[i] & kAxisEntry) == 0)
      continue;
    has_costly[i] = detail::is_costly_op(g.op[i]) ? 1 : 0;
    for (int a : g.args[i]) {
      if ((masks[a] & kAxisEntry) != 0)
        has_costly[i] |= has_costly[a];
    }
  }
  std::vector<char> chosen(static_cast<std::size_t>(g.size()), 0);
  for (int i : nodes) {
    if ((masks[i] & kAxisEntry) != 0)
      continue;
    for (int a : g.args[i]) {
      if ((masks[a] & kAxisEntry) != 0 && has_costly[a])
        chosen[a] = 1;
    }
  }
  for (int o : outs) {
    if ((masks[o] & kAxisEntry) != 0 && has_costly[o])
      chosen[o] = 1;
  }
  std::vector<int> cuts;
  for (int i : nodes) {
    if (chosen[i])
      cuts.push_back(i);
  }
  return cuts;
}

// Why operations on fewer axes than the output are computed at every point
// of a compiled row instead of once on their own axes (a bit set). A staged
// table costs a load per point and its own pass, which pays only for
// expensive work:
enum Recompute {
  // no costly elementary function and fewer than kStageArithmetic arithmetic operations
  RECOMPUTE_CHEAP = 1,
  // a single costly operation: staged only beside a heavier duration table,
  // on rows with enough active points
  RECOMPUTE_COSTLY = 2,
  // a duration-dependent comparison, rounding or lookup: a staged value
  // could differ in its last bit and so choose another branch
  RECOMPUTE_BRANCH = 4,
  // more than kMaxStageRoots tables would be needed
  RECOMPUTE_LIMIT = 8,
  // the caller's choices: a row shorter than the duration cells that pay for
  // reading staged tables, and a compiled function tabulated on two axes,
  // which computes all of it at each point of its table
  RECOMPUTE_SHORT_ROW = 16,
  RECOMPUTE_TABLE = 32,
  // none of the above: a part that should have been staged
  RECOMPUTE_UNEXPLAINED = 64
};

// Comma-separated canonical labels for a Recompute bitmask, in bit order.
inline std::string recompute_reason_text(int bits) {
  if (bits == 0) {
    return "";
  }
  static constexpr const char* kReasonLabels[] = {
      "cheap",         "one costly operation", "duration branch", "table limit",
      "row too small", "compiled table",       "unexplained"};
  std::string out;
  for (int i = 0; i < 7; ++i) {
    if ((bits & (1 << i)) != 0) {
      if (!out.empty()) {
        out += ", ";
      }
      out += kReasonLabels[i];
    }
  }
  return out;
}

// A whole row computed in place of a stage for the caller's reasons (too few
// duration cells, shared covariate rows, tables too large for the points they
// save, or a staged value that differs) records RECOMPUTE_SHORT_ROW in place
// of RECOMPUTE_UNEXPLAINED.
inline int recompute_by_caller(int bits) {
  if ((bits & RECOMPUTE_UNEXPLAINED) != 0) {
    bits = (bits & ~RECOMPUTE_UNEXPLAINED) | RECOMPUTE_SHORT_ROW;
  }
  return bits;
}

// The reasons for the operations on fewer axes that are reachable from
// `out` and not computed by the staged roots `staged` (smkov::ir::lower()'s
// stage or its extension). 0 when every operation is on all three axes or
// staged, or when the output is not on all three.
inline int recompute_reasons(const Graph& g, int out, const std::map<std::string, Axes>& leaf_axes,
                             const std::vector<int>& staged) {
  const detail::StageScores s = detail::stage_scores(g, out, leaf_axes);
  if (s.nodes.empty())
    return 0;
  std::vector<char> covered(g.size(), 0);
  if (!staged.empty())
    for (int i : reachable(g, staged))
      covered[i] = 1;
  int bits = 0;
  for (int i : s.nodes) {
    const std::size_t width = s.ax[i].size();
    if (covered[i] || width == 0 || width == 3 || g.args[i].empty())
      continue;
    if (s.branch_blocked[i] && (s.score[i] >= 1 || s.heavy_arith[i])) {
      bits |= RECOMPUTE_BRANCH;
    } else if (s.candidate[i]) {
      bits |= s.candidates > kMaxStageRoots ? RECOMPUTE_LIMIT
              : s.score[i] == 1             ? RECOMPUTE_COSTLY
                                            : RECOMPUTE_UNEXPLAINED;
    } else {
      bool uncovered_costly = detail::is_costly_op(g.op[i]);
      if (!uncovered_costly) {
        for (int a : g.args[i]) {
          if (!covered[a] && s.score[a] >= 1) {
            uncovered_costly = true;
            break;
          }
        }
      }
      bits |= uncovered_costly ? RECOMPUTE_COSTLY : RECOMPUTE_CHEAP;
    }
  }
  return bits;
}

// ---- size ------------------------------------------------------------------------------

// A run of nodes that are consecutive elements of one run-time vector
// (`leaf` or `ext` named name[i], name[i+1], ...), read through its pointer.
struct VectorSpan {
  bool found = false;
  std::string op;
  std::string name;
  int offset = 0;  // zero-based index of the first element
};

inline VectorSpan vector_span(const Graph& g, const std::vector<int>& ids) {
  VectorSpan s;
  if (ids.empty())
    return s;
  const int first = ids[0];
  const std::string& o = g.op[first];
  if (o != "leaf" && o != "ext")
    return s;
  for (int i : ids)
    if (g.op[i] != o)
      return s;
  const std::string& nm = g.name[first];
  if (!has_index(nm))
    return s;
  const std::string base = leaf_base(nm);
  const int start = leaf_index(nm);
  for (std::size_t j = 0; j < ids.size(); ++j) {
    if (g.name[ids[j]] != base + "[" + format_int(start + static_cast<long long>(j)) + "]")
      return s;
  }
  s.found = true;
  s.op = o;
  s.name = base;
  s.offset = start - 1;
  return s;
}

namespace detail {
inline std::pair<std::vector<int>, std::vector<int>> dot_args(const std::vector<int>& a) {
  const std::size_t n = a.size() / 2;
  return {std::vector<int>(a.begin(), a.begin() + n),
          std::vector<int>(a.begin() + n, a.begin() + 2 * n)};
}
}  // namespace detail

// The number of operations and operands that need code: a run-time vector
// span read by a lookup or a dot product needs no scalar expansion.
inline int size(const Graph& g, const std::vector<int>& out) {
  std::vector<int> all(out.begin(), out.end());
  std::size_t longest = 0;
  for (int i : reachable(g, out)) {
    const std::string& o = g.op[i];
    const auto& a = g.args[i];
    std::vector<int> used;
    if (o == "dot" || o == "sm_lookup" || o == "sm_interp" || o == "sm_find_interval") {
      std::vector<std::vector<int>> parts;
      if (o == "dot") {
        auto sides = detail::dot_args(a);
        parts = {sides.first, sides.second};
      } else if (a.size() == 2 && (g.op[a[1]] == "table" || g.op[a[1]] == "ext_table")) {
        used = a;
      } else {
        used.push_back(a[0]);
        parts = {std::vector<int>(a.begin() + 1, a.end())};
      }
      for (const auto& p : parts)
        if (!vector_span(g, p).found)
          used.insert(used.end(), p.begin(), p.end());
    } else {
      used = a;
    }
    longest = std::max(longest, used.size());
    all.insert(all.end(), used.begin(), used.end());
  }
  std::sort(all.begin(), all.end());
  all.erase(std::unique(all.begin(), all.end()), all.end());
  return static_cast<int>(std::max(all.size(), longest));
}

}  // namespace ir
}  // namespace smkov

namespace smkov {
namespace table {

// Compact map of reachable (n, k) grid cells with repeated durations collapsed
// per step (duration_limits). `src_idx[j]` is the 0-based active evaluation
// index to read for cell `dst_idx[j] = n * duration_cells + k`.
// `act_n`, `act_k`, `act_dst` store the first grid coordinate of each unique
// active evaluation `0 .. n_active - 1` so gather operations need no search.
struct ActiveMap {
  std::vector<double> t;
  std::vector<double> d;
  int n_active = 0;
  std::vector<int> src_idx;
  std::vector<int> dst_idx;
  std::vector<int> act_n;
  std::vector<int> act_k;
  std::vector<int> act_dst;
};

namespace detail {

inline std::uint64_t canonical_double_bits(double v) {
  if (v == 0.0) {
    v = 0.0;  // normalize -0.0 and +0.0 to match R's unique()/match()
  }
  std::uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

}  // namespace detail

// Build an ActiveMap over (time_steps x duration_cells), optionally skipping
// unreachable upper-triangle cells (k > n) and deduplicating repeated durations
// within each step.
inline ActiveMap build_active_map(const double* t_vals, int time_steps, const double* d_vals,
                                  int duration_cells, bool triangular, int regular_cells,
                                  bool has_tail) {
  if (time_steps < 0 || duration_cells < 0) {
    fail("internal: negative active-grid dimensions");
  }
  ActiveMap out;
  if (time_steps == 0 || duration_cells == 0) {
    return out;
  }

  bool has_dup_d = false;
  {
    std::unordered_map<std::uint64_t, int> seen;
    seen.reserve(static_cast<std::size_t>(duration_cells));
    for (int k = 0; k < duration_cells; ++k) {
      if (!seen.emplace(detail::canonical_double_bits(d_vals[k]), k).second) {
        has_dup_d = true;
        break;
      }
    }
  }

  const int reg = triangular ? regular_cells : duration_cells;
  const std::size_t max_cells =
      static_cast<std::size_t>(time_steps) * static_cast<std::size_t>(duration_cells);
  out.t.reserve(max_cells);
  out.d.reserve(max_cells);
  out.src_idx.reserve(max_cells);
  out.dst_idx.reserve(max_cells);
  out.act_n.reserve(max_cells);
  out.act_k.reserve(max_cells);
  out.act_dst.reserve(max_cells);

  std::unordered_map<std::uint64_t, int> step_seen;
  if (has_dup_d) {
    step_seen.reserve(static_cast<std::size_t>(duration_cells));
  }

  int offset = 0;
  for (int n = 0; n < time_steps; ++n) {
    const double tv = t_vals[n];
    const int k_hi = triangular ? std::min(n, reg - 1) : (duration_cells - 1);
    const bool include_tail = triangular && has_tail && n >= std::max(0, reg - 1);

    if (!has_dup_d) {
      for (int k = 0; k <= k_hi; ++k) {
        const int dst = n * duration_cells + k;
        out.t.push_back(tv);
        out.d.push_back(d_vals[k]);
        out.src_idx.push_back(offset);
        out.dst_idx.push_back(dst);
        out.act_n.push_back(n);
        out.act_k.push_back(k);
        out.act_dst.push_back(dst);
        ++offset;
      }
      if (include_tail) {
        const int k = duration_cells - 1;
        const int dst = n * duration_cells + k;
        out.t.push_back(tv);
        out.d.push_back(d_vals[k]);
        out.src_idx.push_back(offset);
        out.dst_idx.push_back(dst);
        out.act_n.push_back(n);
        out.act_k.push_back(k);
        out.act_dst.push_back(dst);
        ++offset;
      }
      continue;
    }

    step_seen.clear();
    auto push_cell = [&](int k) {
      const double dv = d_vals[k];
      const int dst = n * duration_cells + k;
      const std::uint64_t bits = detail::canonical_double_bits(dv);
      const auto it = step_seen.find(bits);
      if (it == step_seen.end()) {
        const int idx = offset++;
        step_seen.emplace(bits, idx);
        out.t.push_back(tv);
        out.d.push_back(dv);
        out.src_idx.push_back(idx);
        out.dst_idx.push_back(dst);
        out.act_n.push_back(n);
        out.act_k.push_back(k);
        out.act_dst.push_back(dst);
      } else {
        out.src_idx.push_back(it->second);
        out.dst_idx.push_back(dst);
      }
    };

    for (int k = 0; k <= k_hi; ++k) {
      push_cell(k);
    }
    if (include_tail) {
      push_cell(duration_cells - 1);
    }
  }
  out.n_active = offset;
  return out;
}

// Scatter block predictions `vals` (shape [n_ind, n_active], active fastest)
// into a 3D kernel buffer `out` (shape [B, N, Wt], duration fastest):
//   out[(b_start + m) * stride_b + dst_idx[j]] = vals[m * n_active + src_idx[j]].
inline void scatter_active_3d(double* out, std::size_t out_len, const double* vals,
                              std::size_t vals_len, int b_start, int n_ind, int stride_b,
                              int n_active, const int* src_idx, const int* dst_idx,
                              std::size_t n_map) {
  if (b_start < 0 || n_ind < 0 || stride_b < 1 || n_active < 0) {
    fail("internal: invalid 3D scatter dimensions");
  }
  if (static_cast<double>(b_start + n_ind) * static_cast<double>(stride_b) >
      static_cast<double>(out_len)) {
    fail("internal: 3D scatter target too short");
  }
  if (static_cast<std::size_t>(n_ind) * static_cast<std::size_t>(n_active) != vals_len) {
    fail("internal: 3D scatter source length mismatch");
  }
  for (std::size_t j = 0; j < n_map; ++j) {
    if (src_idx[j] < 0 || src_idx[j] >= n_active || dst_idx[j] < 0 || dst_idx[j] >= stride_b) {
      fail("internal: 3D scatter index out of bounds");
    }
  }
  for (int m = 0; m < n_ind; ++m) {
    double* dst_b =
        out + static_cast<std::size_t>(b_start + m) * static_cast<std::size_t>(stride_b);
    const double* src_b = vals + static_cast<std::size_t>(m) * static_cast<std::size_t>(n_active);
    for (std::size_t j = 0; j < n_map; ++j) {
      dst_b[dst_idx[j]] = src_b[src_idx[j]];
    }
  }
}

// Axis-mask encoding for gather_active_3d():
//   1 = "n", 2 = "k", 3 = ("n","k"), 5 = ("b","n"), 6 = ("b","k").
// Gathers `m * n_active` values for individuals `b0 .. b0 + m - 1` (0-based)
// into `out` (active cell fastest, individual outer).
inline void gather_active_3d(const double* src, std::size_t src_len, int axis_mask, int b0, int m,
                             int time_steps, int duration_cells, const int* act_n, const int* act_k,
                             const int* act_dst, int n_active, double* out) {
  if (b0 < 0 || m < 0 || n_active < 0) {
    fail("internal: invalid 3D gather dimensions");
  }
  if (m == 0 || n_active == 0) {
    return;
  }
  const std::size_t na = static_cast<std::size_t>(n_active);
  if (axis_mask == 1 || axis_mask == 2 || axis_mask == 3) {
    const int* idx = (axis_mask == 1) ? act_n : ((axis_mask == 2) ? act_k : act_dst);
    for (int a = 0; a < n_active; ++a) {
      if (idx[a] < 0 || static_cast<std::size_t>(idx[a]) >= src_len) {
        fail("internal: 3D gather index out of bounds");
      }
      out[a] = src[idx[a]];
    }
    for (int i = 1; i < m; ++i) {
      std::memcpy(out + static_cast<std::size_t>(i) * na, out, na * sizeof(double));
    }
    return;
  }
  if (axis_mask == 5 || axis_mask == 6) {
    const int stride = (axis_mask == 5) ? time_steps : duration_cells;
    const int* coord = (axis_mask == 5) ? act_n : act_k;
    const std::size_t max_off =
        static_cast<std::size_t>(b0 + m - 1) * static_cast<std::size_t>(stride);
    for (int a = 0; a < n_active; ++a) {
      if (coord[a] < 0 || max_off + static_cast<std::size_t>(coord[a]) >= src_len) {
        fail("internal: 3D gather index out of bounds");
      }
    }
    for (int i = 0; i < m; ++i) {
      const double* row = src + static_cast<std::size_t>(b0 + i) * static_cast<std::size_t>(stride);
      double* dst = out + static_cast<std::size_t>(i) * na;
      for (int a = 0; a < n_active; ++a) {
        dst[a] = row[coord[a]];
      }
    }
    return;
  }
  fail("internal: unsupported 3D gather axis mask %d", axis_mask);
}

}  // namespace table
}  // namespace smkov

#endif  // SMKOV_IR_AXES_H
