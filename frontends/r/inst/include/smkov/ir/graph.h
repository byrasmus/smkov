// IR graph representation, traversal, and serialization.

#ifndef SMKOV_DETAIL_IR_GRAPH_H
#define SMKOV_DETAIL_IR_GRAPH_H

#include <smkov/base/error.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace smkov {
namespace ir {

// The version of the IR contract; part of every key made from a graph.
constexpr int kIrVersion = 2;

// ---- numbers as text --------------------------------------------------------------

// The NaN that marks a missing value (R's NA): payload 1954 in the low word.
inline double missing_value() {
  std::uint64_t bits = 0x7FF00000000007A2ULL;
  double x;
  std::memcpy(&x, &bits, sizeof x);
  return x;
}

inline bool is_missing(double x) {
  if (!std::isnan(x))
    return false;
  std::uint64_t bits;
  std::memcpy(&bits, &x, sizeof bits);
  return (bits & 0xFFFFFFFFULL) == 1954;
}

// x with 17 significant digits, correctly rounded ("%.17g"); NA, NaN, Inf
// and -Inf as words. std::to_chars is exact on every platform; some C
// libraries' printf (mingw's) round the last digit wrongly for very small
// numbers (2e-300 as 2.0000000000000001e-300), which would make keys and
// sources depend on the platform.
inline std::string format17(double x) {
  if (std::isnan(x))
    return is_missing(x) ? "NA" : "NaN";
  if (std::isinf(x))
    return x > 0 ? "Inf" : "-Inf";
  char buf[64];
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
  const auto r = std::to_chars(buf, buf + sizeof buf - 1, x, std::chars_format::general, 17);
  *r.ptr = '\0';
#else
  std::snprintf(buf, sizeof buf, "%.17g", x);
#endif
  return buf;
}

inline std::string format_int(long long x) {
  return std::to_string(x);
}

// ---- the graph ----------------------------------------------------------------------

// Whether x^e is written as a product: a whole number e from -16 to 16.
inline bool whole_power(double e, int& n) {
  if (!(std::fabs(e) <= 16.0) || e != std::trunc(e))
    return false;
  n = static_cast<int>(e);
  return true;
}

struct Graph {
  std::vector<std::string> op;
  std::vector<std::vector<int>> args;
  std::vector<double> val;        // the number of a const; NA otherwise
  std::vector<std::string> name;  // the name of a leaf or ext; empty otherwise
  std::vector<char> named;        // whether name is set

  int size() const {
    return static_cast<int>(op.size());
  }

  // The node op(args) with number `val` (NA for none) and `name` (nullptr
  // for none): an existing equal node, or a new one.
  int add(const std::string& o, const std::vector<int>& a = {}, double v = missing_value(),
          const char* nm = nullptr) {
    std::string key = o + "|";
    for (std::size_t j = 0; j < a.size(); ++j) {
      if (a[j] < 0 || a[j] >= size())
        fail("internal: IR argument %d out of range", a[j]);
      if (j)
        key += ",";
      key += format_int(a[j] + 1);
    }
    key += "|";
    if (o == "const" || !std::isnan(v))
      key += format17(v);
    key += "|";
    if (nm)
      key += nm;
    auto hit = keys_.find(key);
    if (hit != keys_.end())
      return hit->second;
    const int id = size();
    op.push_back(o);
    args.push_back(a);
    val.push_back(v);
    name.push_back(nm ? nm : "");
    named.push_back(nm != nullptr);
    keys_.emplace(std::move(key), id);
    return id;
  }

 private:
  std::unordered_map<std::string, int> keys_;
};

// A graph and its outputs. ext_lengths gives the length of each vector an
// `ext` leaf reads from the function's environment.
struct Trace {
  Graph g;
  std::vector<int> out;
  std::map<std::string, int> ext_lengths;
};

// "name" of "name[i]".
inline std::string leaf_base(const std::string& name) {
  const auto at = name.find('[');
  return at == std::string::npos ? name : name.substr(0, at);
}

// i of "name[i]" (one-based); -1 without an index.
inline int leaf_index(const std::string& name) {
  const auto open = name.find('[');
  if (open == std::string::npos)
    return -1;
  return std::atoi(name.c_str() + open + 1);
}

inline bool has_index(const std::string& name) {
  return name.find('[') != std::string::npos;
}

// ---- orders -------------------------------------------------------------------------

inline void check_id(const Graph& g, int id) {
  if (id < 0 || id >= g.size())
    fail("internal: IR node %d out of range", id);
}

// The nodes the outputs need, in increasing id order.
inline std::vector<int> reachable(const Graph& g, const std::vector<int>& out) {
  for (int id : out)
    check_id(g, id);
  std::vector<char> need(g.size(), 0);
  std::vector<int> stack(out.rbegin(), out.rend());
  while (!stack.empty()) {
    const int i = stack.back();
    stack.pop_back();
    if (need[i])
      continue;
    need[i] = 1;
    for (auto it = g.args[i].rbegin(); it != g.args[i].rend(); ++it)
      stack.push_back(*it);
  }
  std::vector<int> ids;
  for (int i = 0; i < g.size(); ++i)
    if (need[i])
      ids.push_back(i);
  return ids;
}

// The nodes the outputs need in operand order: a node after its arguments,
// arguments left to right. Equivalent programs get the same order whatever
// order their author computed independent values in. A node in `stops` is
// listed without its arguments.
inline std::vector<int> part_order(const Graph& g, const std::vector<int>& out,
                                   const std::vector<int>& stops = {}) {
  for (int id : out)
    check_id(g, id);
  for (int s : stops)
    check_id(g, s);
  std::vector<char> seen(g.size(), 0), stop_at(g.size(), 0);
  for (int s : stops)
    stop_at[s] = 1;
  std::vector<int> order;
  // a stack of node ids; ~i marks "emit node i"
  std::vector<int> stack(out.rbegin(), out.rend());
  while (!stack.empty()) {
    const int i = stack.back();
    stack.pop_back();
    if (i < 0) {
      order.push_back(~i);
    } else if (!seen[i]) {
      seen[i] = 1;
      stack.push_back(~i);
      if (!stop_at[i])
        for (auto it = g.args[i].rbegin(); it != g.args[i].rend(); ++it)
          stack.push_back(*it);
    }
  }
  return order;
}

// ---- text form and key ----------------------------------------------------------------

// One line per needed node in operand order, numbered from 1, then the
// outputs: "%1 = leaf(t)", "%2 = const(0.5)", "%3 = *(%1, %2)", "out %3".
inline std::vector<std::string> text(const Graph& g, const std::vector<int>& out) {
  const std::vector<int> ids = part_order(g, out);
  std::vector<int> new_id(g.size(), 0);
  for (std::size_t j = 0; j < ids.size(); ++j)
    new_id[ids[j]] = static_cast<int>(j) + 1;
  std::vector<std::string> lines;
  for (int i : ids) {
    const std::string& o = g.op[i];
    std::string rhs;
    if (o == "const") {
      rhs = "const(" + format17(g.val[i]) + ")";
    } else if (o == "leaf" || o == "ext" || o == "table" || o == "ext_table") {
      rhs = o + "(" + (g.named[i] ? g.name[i] : "NA") + ")";
    } else {
      rhs = o + "(";
      for (std::size_t j = 0; j < g.args[i].size(); ++j) {
        if (j)
          rhs += ", ";
        rhs += "%" + format_int(new_id[g.args[i][j]]);
      }
      if (o == "sm_find_interval" && !std::isnan(g.val[i])) {
        rhs += ", flags=" + format_int(static_cast<long long>(g.val[i]));
      }
      rhs += ")";
    }
    lines.push_back("%" + format_int(new_id[i]) + " = " + rhs);
  }
  std::string last = "out ";
  for (std::size_t j = 0; j < out.size(); ++j) {
    if (j)
      last += ", ";
    last += "%" + format_int(new_id[out[j]]);
  }
  lines.push_back(last);
  return lines;
}

// The text a key is made from: the IR version, then the text form. Equal
// texts mean equal programs; a binding hashes it as it likes.
inline std::string key_text(const Graph& g, const std::vector<int>& out) {
  std::string key = "ir " + format_int(kIrVersion);
  for (const std::string& line : text(g, out))
    key += "\n" + line;
  return key;
}

// Slot-canonical key text: maps data column names to @x<col>, parameter/ext base names to
// @p<slot>[elem], and table/ext_table names to @t<slot> while preserving "t", "d", exact
// IEEE-754 constant bits (format17), and slot counts (n_data, n_params). Two graphs that differ
// only in user leaf names at identical runtime slots produce the same key and share machine code.
inline std::string canonical_key_text(const Graph& g, const std::vector<int>& out,
                                      const std::vector<std::string>& data_names,
                                      const std::vector<std::string>& param_names) {
  std::unordered_map<std::string, int> data_slot;
  data_slot.reserve(data_names.size());
  for (std::size_t i = 0; i < data_names.size(); ++i)
    data_slot.emplace(data_names[i], static_cast<int>(i));
  std::unordered_map<std::string, int> param_slot;
  param_slot.reserve(param_names.size());
  for (std::size_t i = 0; i < param_names.size(); ++i)
    param_slot.emplace(param_names[i], static_cast<int>(i));

  const std::vector<int> ids = part_order(g, out);
  std::vector<int> new_id(g.size(), 0);
  for (std::size_t j = 0; j < ids.size(); ++j)
    new_id[ids[j]] = static_cast<int>(j) + 1;

  std::string key = "ir " + format_int(kIrVersion) + " d=" + format_int(data_names.size()) +
                    " p=" + format_int(param_names.size());
  for (int i : ids) {
    const std::string& o = g.op[i];
    std::string rhs;
    if (o == "const") {
      rhs = "const(" + format17(g.val[i]) + ")";
    } else if (o == "leaf" || o == "ext" || o == "table" || o == "ext_table") {
      const std::string nm = g.named[i] ? g.name[i] : "NA";
      const bool is_table = (o == "table" || o == "ext_table");
      if (o == "leaf" && (nm == "t" || nm == "d")) {
        rhs = "leaf(" + nm + ")";
      } else if (o == "leaf" && data_slot.count(nm)) {
        rhs = "leaf(@x" + format_int(data_slot[nm]) + ")";
      } else {
        const std::string base = is_table ? nm : leaf_base(nm);
        const auto pit = param_slot.find(base);
        if (pit != param_slot.end()) {
          if (is_table) {
            rhs = "table(@t" + format_int(pit->second) + ")";
          } else {
            rhs = o + "(@p" + format_int(pit->second) + nm.substr(base.size()) + ")";
          }
        } else {
          rhs = o + "(" + nm + ")";
        }
      }
    } else {
      rhs = o + "(";
      for (std::size_t j = 0; j < g.args[i].size(); ++j) {
        if (j)
          rhs += ", ";
        rhs += "%" + format_int(new_id[g.args[i][j]]);
      }
      if (o == "sm_find_interval" && !std::isnan(g.val[i])) {
        rhs += ", flags=" + format_int(static_cast<long long>(g.val[i]));
      }
      rhs += ")";
    }
    key += "\n%" + format_int(new_id[i]) + " = " + rhs;
  }
  key += "\nout ";
  for (std::size_t j = 0; j < out.size(); ++j) {
    if (j)
      key += ", ";
    key += "%" + format_int(new_id[out[j]]);
  }
  return key;
}

}  // namespace ir
}  // namespace smkov

#endif  // SMKOV_DETAIL_IR_GRAPH_H
