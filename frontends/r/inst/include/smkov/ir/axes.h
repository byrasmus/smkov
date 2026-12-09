// Axis analysis and partitioning of IR expressions.

#ifndef SMKOV_DETAIL_IR_AXES_H
#define SMKOV_DETAIL_IR_AXES_H

#include <smkov/ir/graph.h>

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
    } else if (o == "const" || o == "ext") {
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

inline StageScores stage_scores(const Graph& g, int out,
                                const std::map<std::string, Axes>& leaf_axes) {
  check_id(g, out);
  StageScores s;
  s.ax = axes(g, leaf_axes);
  if (s.ax[out].size() != 3)
    return s;
  s.nodes = reachable(g, {out});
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
    if (op == "ifelse" || op == "sm_lookup" || op == "sm_interp") {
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
  const auto is_any = [&](int i, std::initializer_list<const char*> ops) {
    for (const char* o : ops)
      if (g.op[i] == o)
        return true;
    return false;
  };
  std::vector<int> weight(n, 0);
  std::vector<char> costly(n, 0);
  for (int i = 0; i < n; ++i) {
    weight[i] = is_any(i, {"exp", "expm1", "log", "log1p", "sin", "cos", "tanh"}) ? 1 : 0;
    if (g.op[i] == "dot" && g.args[i].size() >= 32)
      weight[i] = 2;
    costly[i] = is_any(i, {"log", "log1p", "sin", "cos", "tanh", "dot"});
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
    s.candidates += s.candidate[i];
  }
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

// Why operations on fewer axes than the output are computed at every point
// of a compiled row instead of once on their own axes (a bit set). A staged
// table costs a load per point and its own pass, which pays only for
// expensive work:
enum Recompute {
  // no costly elementary function (exp counts as cheap) and fewer than
  // kStageArithmetic arithmetic operations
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
      bits |= s.score[i] >= 1 ? RECOMPUTE_COSTLY : RECOMPUTE_CHEAP;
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
    if (o == "dot" || o == "sm_lookup" || o == "sm_interp") {
      std::vector<std::vector<int>> parts;
      if (o == "dot") {
        auto sides = detail::dot_args(a);
        parts = {sides.first, sides.second};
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

#endif  // SMKOV_DETAIL_IR_AXES_H
