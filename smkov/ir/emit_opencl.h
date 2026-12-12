// smkov GPU IR-to-OpenCL C emitter (strict IEEE-754 FP64).
//
// Translates any smkov::ir::Graph (IR contract v2) into an inlineable
// OpenCL C helper function so 3-axis compute-intensive intensities and
// payments (e.g. neural networks, high-degree polynomials, lookups) execute
// directly inside the GPU solver kernel without host callbacks.
//
// Preserves R / smkov::r_ops semantics for NaN propagation, pmin/pmax, %%,
// %/%, whole powers, sm_lookup, sm_interp, and dot products.

#ifndef SMKOV_IR_EMIT_OPENCL_H
#define SMKOV_IR_EMIT_OPENCL_H

#include <smkov/cpu/plugin.h>
#include <smkov/ir/lowering.h>
#include <smkov/ir/opt.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace smkov {
namespace gpu {

namespace detail {

inline const std::string kIrOpenclHelpers =
    "#define SM_INTERVAL_CLOSED_END " + std::to_string(math::kIntervalClosedEnd) +
    "\n#define SM_INTERVAL_INSIDE " + std::to_string(math::kIntervalInside) +
    "\n#define SM_INTERVAL_LOWER " + std::to_string(math::kIntervalLowerBound) +
    "\n#define SM_INTERVAL_NAN_LAST " + std::to_string(math::kIntervalNanLast) + R"CL(
static sm_eval sm_pmin(sm_eval a, sm_eval b) { return (isnan(a) || isnan(b)) ? (a + b) : (b < a ? b : a); }
static sm_eval sm_pmax(sm_eval a, sm_eval b) { return (isnan(a) || isnan(b)) ? (a + b) : (b > a ? b : a); }
static sm_eval sm_mod(sm_eval a, sm_eval b) {
  if (b == SM_EC(0.0) || isnan(a) || isnan(b) || isinf(a)) return SM_EC(0.0) / SM_EC(0.0);
  if (fabs(b) > SM_EC(4503599627370496.0) && fabs(a) <= fabs(b)) {
    if (fabs(a) == fabs(b)) return SM_EC(0.0);
    return ((a < SM_EC(0.0) && b > SM_EC(0.0)) || (a > SM_EC(0.0) && b < SM_EC(0.0))) ? a + b : a;
  }
  const sm_eval tmp = a - floor(a / b) * b;
  return tmp - floor(tmp / b) * b;
}
static sm_eval sm_idiv(sm_eval a, sm_eval b) {
  if (isnan(a) || isnan(b)) return SM_EC(0.0) / SM_EC(0.0);
  const sm_eval q = a / b;
  if (b == SM_EC(0.0) || isnan(q) || fabs(q) > SM_EC(4503599627370496.0)) return q;
  if (fabs(q) < SM_EC(1.0))
    return ((a < SM_EC(0.0) && b > SM_EC(0.0)) || (a > SM_EC(0.0) && b < SM_EC(0.0))) ? SM_EC(-1.0)
                                                                                     : SM_EC(0.0);
  const sm_eval tmp = a - floor(q) * b;
  return floor(q) + floor(tmp / b);
}
static sm_eval sm_pow_d(sm_eval a, sm_eval b) {
  if (b == SM_EC(0.0)) return SM_EC(1.0);
  if (b == SM_EC(1.0)) return a;
  if (b == SM_EC(2.0)) return a * a;
  if (b == SM_EC(3.0)) return a * a * a;
  if (b == SM_EC(-1.0)) return SM_EC(1.0) / a;
  if (b == SM_EC(-2.0)) return SM_EC(1.0) / (a * a);
  if (isfinite(b) && b == trunc(b) && fabs(b) <= SM_EC(2147483647.0)) {
    return pown(a, (int)b);
  }
  return pow(a, b);
}
// sm_lookup() and sm_interp() of smkov/fastmath.h, for a table in global memory
// and for one built in the kernel.
#define SM_TABLE_FUNCTIONS(suffix, table_type) \
static sm_eval sm_lookup_##suffix(sm_eval idx, table_type tab, int n) { \
  if (n < 1 || isnan(idx)) return SM_EC(0.0) / SM_EC(0.0); \
  return (sm_eval)tab[(int)clamp(idx, SM_EC(0.0), (sm_eval)(n - 1))]; \
} \
static sm_eval sm_interp_##suffix(sm_eval x, table_type tab, int n) { \
  if (n < 1 || isnan(x)) return SM_EC(0.0) / SM_EC(0.0); \
  if (x <= SM_EC(0.0)) return (sm_eval)tab[0]; \
  if (x >= (sm_eval)(n - 1)) return (sm_eval)tab[n - 1]; \
  const int i = (int)x; \
  const sm_eval t0 = (sm_eval)tab[i]; \
  return t0 + (x - (sm_eval)i) * ((sm_eval)tab[i + 1] - t0); \
} \
static sm_eval sm_find_interval_##suffix(sm_eval x, table_type vec, int n, int flags) { \
  if (isnan(x)) return (flags & SM_INTERVAL_NAN_LAST) ? (sm_eval)max(n, 0) : x; \
  if (n <= 0) return SM_EC(0.0); \
  const int rc = (flags & SM_INTERVAL_CLOSED_END) != 0; \
  const int ai = (flags & SM_INTERVAL_INSIDE) != 0; \
  const int lo_flag = (flags & SM_INTERVAL_LOWER) != 0; \
  int lo = 0; \
  int hi = n; \
  if (!lo_flag) { \
    while (lo < hi) { \
      const int mid = lo + ((hi - lo) >> 1); \
      if ((sm_eval)vec[mid] <= x) lo = mid + 1; else hi = mid; \
    } \
    if (rc && x == (sm_eval)vec[n - 1]) lo = n - 1; \
  } else { \
    while (lo < hi) { \
      const int mid = lo + ((hi - lo) >> 1); \
      if ((sm_eval)vec[mid] < x) lo = mid + 1; else hi = mid; \
    } \
    if (rc && x == (sm_eval)vec[0]) lo = 1; \
  } \
  if (ai && n >= 2) { \
    if (lo < 1) lo = 1; else if (lo > n - 1) lo = n - 1; \
  } \
  return (sm_eval)lo; \
}
SM_TABLE_FUNCTIONS(d, __global const sm_real*)
SM_TABLE_FUNCTIONS(p, const sm_eval*)
static sm_eval sm_stage_time_d(sm_eval idx, __global const sm_real* tab) {
  return sm_lookup_d(idx, tab + 1, (int)tab[0]);
}
static sm_eval sm_stage_scalar_d(sm_eval n_idx, sm_eval b_val, __global const sm_real* tab) {
  return sm_lookup_d(n_idx * (sm_eval)tab[1] + b_val * (sm_eval)tab[2], tab + 3, (int)tab[0]);
}
static sm_eval sm_stage_row_d(sm_eval n_idx, sm_eval k_idx, sm_eval b_val,
                              __global const sm_real* tab, __global const sm_real* dur_tab) {
  const int nk = (int)dur_tab[0];
  const sm_eval off = n_idx * (sm_eval)tab[1] + b_val * (sm_eval)tab[2];
  if (off >= SM_EC(0.0) && off <= (sm_eval)tab[0] - (sm_eval)nk) {
    return sm_lookup_d(k_idx, tab + 3 + (int)off, nk);
  }
  return SM_EC(0.0) / SM_EC(0.0);
}
)CL";

inline std::string cl_real_lit(double v) {
  if (std::isnan(v))
    return "(SM_EC(0.0) / SM_EC(0.0))";
  if (std::isinf(v))
    return v > 0 ? "(SM_EC(1.0) / SM_EC(0.0))" : "(SM_EC(-1.0) / SM_EC(0.0))";
  std::string s = smkov::ir::format17(v);
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
      s.find('E') == std::string::npos) {
    s += ".0";
  }
  return "SM_EC(" + s + ")";
}

}  // namespace detail

}  // namespace gpu
}  // namespace smkov

namespace smkov {
namespace gpu {

// Describes how a registered sm_row_fn maps its IR graph leaves to the
// solver's covariate row x[b * nx + col] and parameter array par[off].
struct GpuIrBinding {
  smkov::ir::Graph graph;
  int out = 0;
  std::map<std::string, int> data_col;     // leaf name -> column in x
  std::map<std::string, int> par_off;      // leaf/ext base name -> offset in par
  std::map<std::string, int> par_len_map;  // leaf/ext base name -> runtime length in par
  std::size_t par_len = 0;                 // optional override when par_len > 0
  smkov::ir::StageConfig stage;
  int par_head_base = 0;  // of a staged function: 0 in compiled modules, 1 in bytecode
};

// Registry key: (fn, par) distinguishes shared stateless entry points such as
// smkov::jit::ir_row_eval, while (fn, nullptr) keys unique compiled pointers.
using IrKey = std::pair<sm_row_fn, const double*>;

// Thread-safe registry associating host sm_row_fn pointers (and optionally
// their parameter buffer pointers for shared bytecode evaluators) with their
// IR graph so the GPU code generator can inline 3-axis functions directly in
// OpenCL C.
class IrRegistry {
 public:
  void register_fn(sm_row_fn fn, GpuIrBinding binding, const double* par = nullptr) {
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

  bool find(sm_row_fn fn, GpuIrBinding& out, const double* par = nullptr) const {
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
  std::unordered_map<sm_row_fn, GpuIrBinding> map_;
  std::map<IrKey, GpuIrBinding> par_map_;
  std::deque<IrKey> par_fifo_;
};

inline IrRegistry& global_ir_registry() {
  static IrRegistry reg;
  return reg;
}

namespace detail {

// Shared OpenCL C emitter for single-output (`multi_output == false`) and multi-output
// (`multi_output == true`) IR helper functions.
inline bool emit_opencl_ir_impl(const GpuIrBinding& b, const std::vector<int>& outs,
                                bool multi_output, const std::string& fn_name,
                                std::string& out_code, std::string& err) {
  if (outs.empty()) {
    err = "IR output list is empty";
    return false;
  }
  for (const int out_id : outs) {
    if (out_id < 0 || out_id >= b.graph.size()) {
      err = "IR output node out of range";
      return false;
    }
  }

  const bool staged = b.stage.active;
  if (staged && b.stage.cuts.size() != b.stage.cut_varies_d.size()) {
    err = "staged GPU binding cuts and cut_varies_d lengths differ";
    return false;
  }
  const smkov::ir::StagedGraph part = smkov::ir::staged_graph(b.graph, outs, b.stage);
  const smkov::ir::Graph& g = part.g;
  const std::vector<int>& nodes = part.nodes;
  const int dur_par_idx = b.stage.duration_par();
  auto par_ptr = [&](int idx) {
    return "(par + (int)par[" + std::to_string(b.par_head_base + idx) + "])";
  };

  std::ostringstream os;
  os << "static " << (multi_output ? "void " : "sm_real ") << fn_name
     << "(sm_real t, sm_real d, __global const sm_real* x, const int x_stride, "
        "__global const sm_real* par";
  if (multi_output) {
    for (std::size_t m = 0; m < part.outs.size(); ++m) {
      os << ", sm_real* out_" << m;
    }
  }
  os << ") {\n"
     << "  (void)x_stride;\n";

  auto var = [](int id) { return "v" + std::to_string(id); };

  auto resolve_leaf_or_ext = [&](int id, std::string& expr_out) -> bool {
    const std::string& nm = g.name[id];
    if (g.op[id] == "leaf") {
      if (nm == "t") {
        expr_out = staged
                       ? ("sm_stage_time_d((sm_eval)t, " + par_ptr(b.stage.stage_par_start) + ")")
                       : "t";
        return true;
      }
      if (nm == "d") {
        expr_out = (staged && part.any_duration_cut)
                       ? ("sm_stage_time_d((sm_eval)d, " + par_ptr(dur_par_idx) + ")")
                       : "d";
        return true;
      }
      const auto dc = b.data_col.find(nm);
      if (dc != b.data_col.end()) {
        if (dc->second == 0)
          expr_out = "x[0]";
        else
          expr_out = "x[" + std::to_string(dc->second) + " * x_stride]";
        return true;
      }
    }
    const bool idxed = smkov::ir::has_index(nm);
    const std::string base = idxed ? smkov::ir::leaf_base(nm) : nm;
    const int elem = idxed ? (smkov::ir::leaf_index(nm) - 1) : 0;
    const auto po = b.par_off.find(base);
    if (po != b.par_off.end()) {
      expr_out = "par[" + std::to_string(po->second + elem) + "]";
      return true;
    }
    const auto po_full = b.par_off.find(nm);
    if (po_full != b.par_off.end()) {
      expr_out = "par[" + std::to_string(po_full->second) + "]";
      return true;
    }
    err = "unbound IR leaf '" + nm + "'";
    return false;
  };

  std::vector<char> ready(g.size(), 0), emitted_dot(g.size(), 0);
  auto resolve_span = [&](const smkov::ir::VectorSpan& sp, int& off_out) -> bool {
    const auto po = b.par_off.find(sp.name);
    if (po == b.par_off.end())
      return false;
    off_out = po->second + sp.offset;
    return true;
  };
  for (std::size_t ni = 0; ni < nodes.size(); ++ni) {
    const int id = nodes[ni];
    if (emitted_dot[id])
      continue;
    if (part.cut_of[id] >= 0) {
      const int j = part.cut_of[id];
      const std::string tab = par_ptr(b.stage.table_par(j));
      const std::string bval =
          (b.stage.b_data_col == 0)
              ? "(sm_eval)x[0]"
              : ("(sm_eval)x[" + std::to_string(b.stage.b_data_col) + " * x_stride]");
      os << "  const sm_eval " << var(id) << " = ";
      if (b.stage.cut_varies_d[j]) {
        os << "sm_stage_row_d((sm_eval)t, (sm_eval)d, " << bval << ", " << tab << ", "
           << par_ptr(dur_par_idx) << ");\n";
      } else {
        os << "sm_stage_scalar_d((sm_eval)t, " << bval << ", " << tab << ");\n";
      }
      ready[id] = 1;
      continue;
    }
    const std::string& op = g.op[id];
    const auto& a = g.args[id];
    if (op == "table" || op == "ext_table") {
      ready[id] = 1;
      continue;
    }
    if (op == "sm_table_len" && a.size() == 1 &&
        (g.op[a[0]] == "table" || g.op[a[0]] == "ext_table")) {
      const std::string& tname = g.name[a[0]];
      const auto pl = b.par_len_map.find(tname);
      if (pl == b.par_len_map.end()) {
        err = "unbound table parameter length '" + tname + "'";
        return false;
      }
      os << "  const sm_eval " << var(id) << " = "
         << detail::cl_real_lit(static_cast<double>(pl->second)) << ";\n";
      ready[id] = 1;
      continue;
    }
    if ((op == "sm_lookup" || op == "sm_interp" || op == "sm_find_interval") && a.size() >= 2) {
      const bool is_ref = a.size() == 2 && (g.op[a[1]] == "table" || g.op[a[1]] == "ext_table");
      const int fi_flags =
          (op == "sm_find_interval" && !std::isnan(g.val[id])) ? static_cast<int>(g.val[id]) : 0;
      auto emit_table_op = [&](const char* suffix, const std::string& tab_expr, int len) {
        os << "  const sm_eval " << var(id) << " = ";
        if (op == "sm_lookup") {
          os << "sm_lookup_" << suffix << "(" << var(a[0]) << ", " << tab_expr << ", " << len
             << ");\n";
        } else if (op == "sm_interp") {
          os << "sm_interp_" << suffix << "(" << var(a[0]) << ", " << tab_expr << ", " << len
             << ");\n";
        } else {
          os << "sm_find_interval_" << suffix << "(" << var(a[0]) << ", " << tab_expr << ", " << len
             << ", " << fi_flags << ");\n";
        }
      };
      if (is_ref) {
        const std::string& tname = g.name[a[1]];
        const auto po = b.par_off.find(tname);
        const auto pl = b.par_len_map.find(tname);
        if (po == b.par_off.end() || pl == b.par_len_map.end()) {
          err = "unbound table parameter '" + tname + "'";
          return false;
        }
        emit_table_op("d", "par + " + std::to_string(po->second), pl->second);
      } else {
        std::vector<int> tail(a.begin() + 1, a.end());
        const smkov::ir::VectorSpan sp = smkov::ir::vector_span(g, tail);
        if (sp.found) {
          const auto po = b.par_off.find(sp.name);
          if (po == b.par_off.end()) {
            err = "unbound vector parameter '" + sp.name + "'";
            return false;
          }
          const int off = po->second + sp.offset;
          emit_table_op("d", "par + " + std::to_string(off), static_cast<int>(tail.size()));
        } else {
          const std::string tarr = "tab_" + std::to_string(id);
          os << "  const sm_eval " << tarr << "[" << tail.size() << "] = {";
          for (std::size_t j = 0; j < tail.size(); ++j) {
            if (j > 0)
              os << ", ";
            os << var(tail[j]);
          }
          os << "};\n";
          emit_table_op("p", tarr, static_cast<int>(tail.size()));
        }
      }
      ready[id] = 1;
      continue;
    }
    if (op == "dot" && a.size() >= 2 && (a.size() % 2 == 0)) {
      const std::size_t m = a.size() / 2;
      const std::vector<int> left(a.begin(), a.begin() + m);
      const std::vector<int> right0(a.begin() + m, a.end());
      const smkov::ir::VectorSpan lspan = smkov::ir::vector_span(g, left);
      const smkov::ir::VectorSpan rspan0 = smkov::ir::vector_span(g, right0);
      int loff = 0;
      int r0off = 0;
      const bool l_is_par = lspan.found && resolve_span(lspan, loff);
      const bool r0_is_par = rspan0.found && resolve_span(rspan0, r0off);
      if (m > 4) {
        // Group dot nodes sharing the same left vector into 4-output tiled FMA loops
        // so left elements are loaded once per 4 outputs and stay in registers.
        std::vector<int> group{id};
        std::vector<int> group_roff{r0_is_par ? r0off : -1};
        for (std::size_t nk = ni + 1; nk < nodes.size(); ++nk) {
          const int kid = nodes[nk];
          if (emitted_dot[kid] || g.op[kid] != "dot" || g.args[kid].size() != a.size())
            continue;
          const auto& ak = g.args[kid];
          if (!std::equal(left.begin(), left.end(), ak.begin()))
            continue;
          const std::vector<int> rk(ak.begin() + m, ak.end());
          const smkov::ir::VectorSpan spk = smkov::ir::vector_span(g, rk);
          int rkoff = -1;
          if (spk.found && resolve_span(spk, rkoff)) {
            group.push_back(kid);
            group_roff.push_back(rkoff);
          } else {
            bool all_ready = true;
            for (int rnode : rk) {
              if (!ready[rnode]) {
                all_ready = false;
                break;
              }
            }
            if (all_ready) {
              group.push_back(kid);
              group_roff.push_back(-1);
            }
          }
        }
        std::string larr;
        if (l_is_par) {
          larr = "(par + " + std::to_string(loff) + ")";
        } else {
          larr = "l_" + std::to_string(id);
          os << "  const sm_eval " << larr << "[" << m << "] = {";
          for (std::size_t j = 0; j < m; ++j)
            os << (j ? ", " : "") << var(left[j]);
          os << "};\n";
        }
        for (std::size_t g0 = 0; g0 < group.size(); g0 += 4) {
          const std::size_t g1 = std::min(group.size(), g0 + 4);
          std::vector<std::string> rarrs;
          for (std::size_t gr = g0; gr < g1; ++gr) {
            const int gid = group[gr];
            if (group_roff[gr] >= 0) {
              rarrs.push_back("(par + " + std::to_string(group_roff[gr]) + ")");
            } else {
              const std::string rn = "r_" + std::to_string(gid);
              const auto& ag = g.args[gid];
              os << "  const sm_eval " << rn << "[" << m << "] = {";
              for (std::size_t j = 0; j < m; ++j)
                os << (j ? ", " : "") << var(ag[m + j]);
              os << "};\n";
              rarrs.push_back(rn);
            }
            os << "  sm_eval acc_" << gid << " = (sm_eval)" << larr << "[0] * (sm_eval)"
               << rarrs.back() << "[0];\n";
          }
          os << "  for (int j = 1; j < " << m << "; ++j) {\n";
          os << "    const sm_eval lv = (sm_eval)" << larr << "[j];\n";
          for (std::size_t gr = g0; gr < g1; ++gr) {
            os << "    acc_" << group[gr] << " = fma(lv, (sm_eval)" << rarrs[gr - g0] << "[j], acc_"
               << group[gr] << ");\n";
          }
          os << "  }\n";
          for (std::size_t gr = g0; gr < g1; ++gr) {
            const int gid = group[gr];
            os << "  const sm_eval " << var(gid) << " = acc_" << gid << ";\n";
            emitted_dot[gid] = 1;
            ready[gid] = 1;
          }
        }
        continue;
      }
      // Small dot (m <= 4): straight-line FMA chain.
      os << "  sm_eval acc_" << id << " = " << var(a[0]) << " * " << var(a[m]) << ";\n";
      for (std::size_t j = 1; j < m; ++j) {
        os << "  acc_" << id << " = fma(" << var(a[j]) << ", " << var(a[m + j]) << ", acc_" << id
           << ");\n";
      }
      os << "  const sm_eval " << var(id) << " = acc_" << id << ";\n";
      ready[id] = 1;
      continue;
    }
    os << "  const sm_eval " << var(id) << " = ";
    if (op == "const") {
      os << detail::cl_real_lit(g.val[id]);
    } else if (op == "leaf" || op == "ext") {
      std::string ex;
      if (!resolve_leaf_or_ext(id, ex))
        return false;
      os << ex;
    } else if (op == "+" && a.size() == 2) {
      os << "(" << var(a[0]) << " + " << var(a[1]) << ")";
    } else if (op == "-" && a.size() == 2) {
      os << "(" << var(a[0]) << " - " << var(a[1]) << ")";
    } else if (op == "*" && a.size() == 2) {
      os << "(" << var(a[0]) << " * " << var(a[1]) << ")";
    } else if (op == "/" && a.size() == 2) {
      os << "(" << var(a[0]) << " / " << var(a[1]) << ")";
    } else if (op == "^" && a.size() == 2) {
      os << "sm_pow_d(" << var(a[0]) << ", " << var(a[1]) << ")";
    } else if (op == "%%" && a.size() == 2) {
      os << "sm_mod(" << var(a[0]) << ", " << var(a[1]) << ")";
    } else if (op == "%/%" && a.size() == 2) {
      os << "sm_idiv(" << var(a[0]) << ", " << var(a[1]) << ")";
    } else if (op == "neg" && a.size() == 1) {
      os << "(-" << var(a[0]) << ")";
    } else if (op == "not" && a.size() == 1) {
      os << "(isnan(" << var(a[0]) << ") ? (SM_EC(0.0)/SM_EC(0.0)) : ((" << var(a[0])
         << " == SM_EC(0.0)) ? SM_EC(1.0) : SM_EC(0.0)))";
    } else if (op == "&" && a.size() == 2) {
      os << "((" << var(a[0]) << " == SM_EC(0.0) || " << var(a[1])
         << " == SM_EC(0.0)) ? SM_EC(0.0) : ((isnan(" << var(a[0]) << ") || isnan(" << var(a[1])
         << ")) ? (SM_EC(0.0)/SM_EC(0.0)) : SM_EC(1.0)))";
    } else if (op == "|" && a.size() == 2) {
      os << "(((!isnan(" << var(a[0]) << ") && " << var(a[0]) << " != SM_EC(0.0)) || (!isnan("
         << var(a[1]) << ") && " << var(a[1]) << " != SM_EC(0.0))) ? SM_EC(1.0) : ((isnan("
         << var(a[0]) << ") || isnan(" << var(a[1])
         << ")) ? (SM_EC(0.0)/SM_EC(0.0)) : SM_EC(0.0)))";
    } else if ((op == "<" || op == "<=" || op == ">" || op == ">=" || op == "==" || op == "!=") &&
               a.size() == 2) {
      os << "((isnan(" << var(a[0]) << ") || isnan(" << var(a[1])
         << ")) ? (SM_EC(0.0)/SM_EC(0.0)) : ((" << var(a[0]) << " " << op << " " << var(a[1])
         << ") ? SM_EC(1.0) : SM_EC(0.0)))";
    } else if (op == "ifelse" && a.size() == 3) {
      os << "(isnan(" << var(a[0]) << ") ? (SM_EC(0.0)/SM_EC(0.0)) : ((" << var(a[0])
         << " != SM_EC(0.0)) ? " << var(a[1]) << " : " << var(a[2]) << "))";
    } else if ((op == "pmin" || op == "min") && !a.empty()) {
      std::string acc = var(a[0]);
      for (std::size_t j = 1; j < a.size(); ++j)
        acc = "sm_pmin(" + acc + ", " + var(a[j]) + ")";
      os << acc;
    } else if ((op == "pmax" || op == "max") && !a.empty()) {
      std::string acc = var(a[0]);
      for (std::size_t j = 1; j < a.size(); ++j)
        acc = "sm_pmax(" + acc + ", " + var(a[j]) + ")";
      os << acc;
    } else if (op == "sum" && !a.empty()) {
      os << "(";
      for (std::size_t j = 0; j < a.size(); ++j) {
        if (j > 0)
          os << " + ";
        os << var(a[j]);
      }
      os << ")";
    } else if (op == "prod" && !a.empty()) {
      os << "(";
      for (std::size_t j = 0; j < a.size(); ++j) {
        if (j > 0)
          os << " * ";
        os << var(a[j]);
      }
      os << ")";
    } else if (op == "exp" || op == "expm1" || op == "log" || op == "log1p" || op == "sqrt" ||
               op == "sin" || op == "cos" || op == "tanh" || op == "floor" || op == "trunc") {
      if (a.size() != 1) {
        err = "unexpected arity for IR op '" + op + "'";
        return false;
      }
      os << op << "(" << var(a[0]) << ")";
    } else if (op == "abs" && a.size() == 1) {
      os << "fabs(" << var(a[0]) << ")";
    } else if (op == "ceiling" && a.size() == 1) {
      os << "ceil(" << var(a[0]) << ")";
    } else {
      err = "unsupported IR op '" + op + "'";
      return false;
    }
    os << ";\n";
    ready[id] = 1;
  }
  if (multi_output) {
    for (std::size_t m = 0; m < part.outs.size(); ++m) {
      os << "  *out_" << m << " = (sm_real)" << var(part.outs[m]) << ";\n";
    }
    os << "}\n";
  } else {
    os << "  return (sm_real)" << var(part.outs[0]) << ";\n}\n";
  }
  out_code = os.str();
  return true;
}

}  // namespace detail

// Emit an OpenCL C `static sm_real <fn_name>(...)` for `binding`.
// Returns false with `err` populated if any leaf or IR op cannot be lowered.
inline bool emit_opencl_ir_function(const GpuIrBinding& b, const std::string& fn_name,
                                    std::string& out_code, std::string& err) {
  return detail::emit_opencl_ir_impl(b, {b.out}, false, fn_name, out_code, err);
}

// Emit an OpenCL C `static void <fn_name>(..., sm_real* out_0, ...)` evaluating a shared
// multi-output IR graph once per cell.
inline bool emit_opencl_ir_multi_function(const GpuIrBinding& b, const std::vector<int>& outs,
                                          const std::string& fn_name, std::string& out_code,
                                          std::string& err) {
  return detail::emit_opencl_ir_impl(b, outs, true, fn_name, out_code, err);
}

}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_IR_EMIT_OPENCL_H
