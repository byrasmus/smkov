#ifndef SMKOV_IR_DURATION_PREFIX_H
#define SMKOV_IR_DURATION_PREFIX_H

#include <smkov/ir/emit_opencl.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace smkov {
namespace ir {

struct DurationData {
  const double* x = nullptr;
  std::size_t length = 0;
  long stride = 0;
  int individuals = 0;
};

// Bound the magnitude of scalar thresholds. Round outwards at every operation
// so the bound also covers a multiply and add evaluated together. Unknown
// expressions, nonfinite operands and overflow leave the whole grid active.
inline double threshold_bound(const gpu::GpuIrBinding& ir, int id, const double* par,
                              std::size_t length, const std::vector<double>& bounds,
                              const DurationData& data) {
  const double unknown = std::numeric_limits<double>::infinity();
  const auto& g = ir.graph;
  const auto& op = g.op[id];
  const auto& a = g.args[id];
  if (op == "const")
    return std::abs(g.val[id]);
  if (op == "leaf" && (g.name[id] == "t" || g.name[id] == "d"))
    return unknown;
  const auto col = op == "leaf" ? ir.data_col.find(g.name[id]) : ir.data_col.end();
  if (col != ir.data_col.end()) {
    if (!data.x || data.individuals < 1 || col->second < 0 || data.stride <= col->second ||
        data.length / data.stride < static_cast<std::size_t>(data.individuals))
      return unknown;
    double maximum = 0;
    for (int b = 0; b < data.individuals; ++b) {
      const auto i = static_cast<std::size_t>(b) * data.stride + col->second;
      if (!std::isfinite(data.x[i]))
        return unknown;
      maximum = std::max(maximum, std::abs(data.x[i]));
    }
    return maximum;
  }
  if (op == "ext" || op == "leaf") {
    const auto base = leaf_base(g.name[id]);
    const auto off = ir.par_off.find(base);
    const auto len = ir.par_len_map.find(base);
    const int index = has_index(g.name[id]) ? leaf_index(g.name[id]) : 1;
    if (!par || off == ir.par_off.end() || off->second < 0 || len == ir.par_len_map.end() ||
        index < 1 || index > len->second)
      return unknown;
    const auto pos = static_cast<std::size_t>(off->second) + index - 1;
    return pos < length ? std::abs(par[pos]) : unknown;
  }
  if (op == "sm_lookup" && a.size() == 2 && g.op[a[0]] == "const" && g.op[a[1]] == "table" && par) {
    const auto& name = g.name[a[1]];
    const auto off = ir.par_off.find(name);
    const auto len = ir.par_len_map.find(name);
    const double k = g.val[a[0]];
    if (off == ir.par_off.end() || off->second < 0 || len == ir.par_len_map.end() ||
        !(k >= 0 && k < len->second && k == std::floor(k)))
      return unknown;
    const auto pos = static_cast<std::size_t>(off->second) + static_cast<std::size_t>(k);
    return pos < length ? std::abs(par[pos]) : unknown;
  }
  if (a.size() != 2 || !std::isfinite(bounds[a[0]]) || !std::isfinite(bounds[a[1]]))
    return unknown;
  const double x = bounds[a[0]], y = bounds[a[1]];
  if (op == "+" || op == "-")
    return std::nextafter(x + y, unknown);
  if (op == "*")
    return std::nextafter(x * y, unknown);
  if (op == "/" && g.op[a[1]] == "const" && y > 0)
    return std::nextafter(std::nextafter(x / y, unknown), unknown);
  return unknown;
}

// Number of cells needed to represent a row exactly by repeating its last
// value. At d above a guard's bound only the selected branch matters. For
// arbitrary operations require every operand to be constant on the suffix.
inline int duration_prefix(const gpu::GpuIrBinding& ir, const double* par, std::size_t length,
                           const double* d, int n, const DurationData& data = {}) {
  const auto& g = ir.graph;
  if (!d || n < 2 || ir.out < 0 || ir.out >= g.size() ||
      (ir.stage.active && std::any_of(ir.stage.cut_varies_d.begin(), ir.stage.cut_varies_d.end(),
                                      [](char varies) { return varies != 0; })))
    return n;  // A duration table replaces d with indices.
  const auto duration = [&](int i) { return g.op[i] == "leaf" && g.name[i] == "d"; };
  if (std::find(g.op.begin(), g.op.end(), "ifelse") == g.op.end())
    return n;
  std::vector<int> prefix(g.size(), 1);
  std::vector<double> bound(g.size());
  const double unknown = std::numeric_limits<double>::infinity();
  const auto shift = [&](int i) {
    if (duration(i))
      return 0.0;
    const auto& a = g.args[i];
    if (a.size() == 2 && (g.op[i] == "+" || g.op[i] == "-") && duration(a[0]))
      return bound[a[1]];
    if (a.size() == 2 && g.op[i] == "+" && duration(a[1]))
      return bound[a[0]];
    return unknown;
  };
  for (const int id : reachable(g, {ir.out})) {
    const auto& args = g.args[id];
    bound[id] = threshold_bound(ir, id, par, length, bound, data);
    if (duration(id))
      prefix[id] = n;
    for (int arg : args)
      prefix[id] = std::max(prefix[id], prefix[arg]);
    if (g.op[id] != "ifelse" || args.size() != 3)
      continue;
    const auto& cmp = g.op[args[0]];
    const auto& sides = g.args[args[0]];
    if (sides.size() != 2 || (cmp != "<" && cmp != "<=" && cmp != ">" && cmp != ">="))
      continue;
    const bool left = std::isfinite(shift(sides[0]));
    const double offset = shift(sides[left ? 0 : 1]);
    // d +/- offset is strictly above the threshold even after rounding.
    const double limit =
        std::nextafter(std::nextafter(bound[sides[left ? 1 : 0]], unknown) + offset, unknown);
    if (!std::isfinite(limit))
      continue;
    int first = n;
    while (first && std::isfinite(d[first - 1]) && d[first - 1] > limit)
      --first;
    const bool yes = left == (cmp == ">" || cmp == ">=");
    if (first < n)
      prefix[id] = std::max(first + 1, prefix[args[yes ? 1 : 2]]);
  }
  return prefix[ir.out];
}

}  // namespace ir
}  // namespace smkov

#endif  // SMKOV_IR_DURATION_PREFIX_H
