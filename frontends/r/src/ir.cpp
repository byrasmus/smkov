// R binding of the IR passes (smkov/ir.h). R/trace.R records a traced R
// function as a graph in an environment (op, args, val, name; ids from one);
// R/ir.R hands its fields here as list(op, args, val, name) and turns the
// results back into R lists. Hashing keys stays in R (source_hash()).

#include <Rcpp.h>
#include <smkov/ir/cpp_split.h>
#include <smkov/ir/lowering.h>
#include <smkov/jit/jit.h>
#include <smkov/model/model.h>
#include <smkov/model/plan.h>
#include <smkov/module/ir_cache.h>
#include <smkov/solve/answer.h>
#include <smkov/solve/native_block.h>
#include <smkov/table/tabulate.h>

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../inst/include/smkov_plugin.h"
#include "owned_external_pointer.h"
#include "r_errors.h"
#include "r_ir_input.h"

using namespace Rcpp;
namespace ir = smkov::ir;
using smkov_r::ir_graph_from_r;
using smkov_r::ir_id_from_r;
using smkov_r::ir_ids_from_r;

namespace {

IntegerVector ids1(const std::vector<int>& x) {
  IntegerVector out(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    out[i] = x[i] + 1;
  return out;
}

std::map<std::string, ir::Axes> axes_map(const List& leaf_axes) {
  std::map<std::string, ir::Axes> out;
  if (leaf_axes.size() == 0)
    return out;
  const CharacterVector names = leaf_axes.names();
  for (R_xlen_t i = 0; i < leaf_axes.size(); ++i) {
    const std::string key(names[i]);
    if (out.count(key))
      continue;  // R's [[ ]] takes the first of a name
    out[key] = as<std::vector<std::string>>(leaf_axes[i]);
  }
  return out;
}

CharacterVector chr(const std::vector<std::string>& x) {
  return CharacterVector(x.begin(), x.end());
}

ir::Trace trace_of(const List& graph, const IntegerVector& out, SEXP ext_lengths) {
  ir::Trace tr;
  tr.g = ir_graph_from_r(graph);
  tr.out = ir_ids_from_r(out);
  if (!Rf_isNull(ext_lengths) && Rf_length(ext_lengths) > 0) {
    const IntegerVector len(ext_lengths);
    const CharacterVector nm = len.names();
    for (R_xlen_t i = 0; i < len.size(); ++i)
      tr.ext_lengths.emplace(std::string(nm[i]), len[i]);
  }
  return tr;
}

// The R form of ir_cpp()'s result, without its key.
List cpp_list(const ir::Cpp& rc) {
  List used;
  List consts;
  if (!rc.used.empty()) {
    std::vector<std::string> names;
    for (const auto& u : rc.used) {
      used.push_back(List::create(_["plain"] = u.second.plain, _["index"] = u.second.index,
                                  _["cond"] = u.second.cond, _["table"] = u.second.table));
      names.push_back(u.first);
    }
    used.names() = chr(names);
  }
  if (!rc.consts.empty()) {
    std::vector<std::string> names;
    for (const auto& c : rc.consts) {
      consts.push_back(List::create(_["cpp"] = c.second.cpp, _["plain"] = c.second.plain,
                                    _["index"] = c.second.index, _["length"] = c.second.length,
                                    _["table"] = c.second.table));
      names.push_back(c.first);
    }
    consts.names() = chr(names);
  }
  List inputs(rc.node_inputs.size());
  for (std::size_t i = 0; i < rc.node_inputs.size(); ++i)
    inputs[i] = chr(rc.node_inputs[i]);
  return List::create(
      _["code"] = rc.code, _["args"] = chr(rc.args), _["used"] = used, _["consts"] = consts,
      _["uses_t"] = rc.uses_t, _["uses_d"] = rc.uses_d,
      _["ir_nodes"] = List::create(_["node"] = wrap(rc.node), _["op"] = chr(rc.node_op),
                                   _["line"] = wrap(rc.line), _["inputs"] = inputs,
                                   _["conditional"] = rc.conditional));
}

// list(out, rc): the node the source computes (from one) and its R form.
List cpp_part(const ir::Cpp& rc) {
  return List::create(_["out"] = rc.out + 1, _["rc"] = cpp_list(rc));
}

SEXP table_part(const ir::TablePart& p) {
  return p.number ? wrap(p.value) : wrap(cpp_part(*p.cpp));
}

List stage_list(const ir::Stage& s) {
  List tables(s.tables.size());
  for (std::size_t i = 0; i < s.tables.size(); ++i)
    tables[i] = table_part(s.tables[i]);
  return List::create(_["tables"] = tables, _["row"] = cpp_part(s.row), _["cuts"] = ids1(s.cuts),
                      _["duration_cuts"] = ids1(s.duration_cuts));
}

}  // namespace

// [[Rcpp::export(.sm_ir_reachable, rng = false)]]
IntegerVector sm_ir_reachable(List graph, IntegerVector out) {
  return ids1(ir::reachable(ir_graph_from_r(graph), ir_ids_from_r(out)));
}

// [[Rcpp::export(.sm_ir_text, rng = false)]]
CharacterVector sm_ir_text(List graph, IntegerVector out) {
  return chr(ir::text(ir_graph_from_r(graph), ir_ids_from_r(out)));
}

// [[Rcpp::export(.sm_ir_key_text, rng = false)]]
std::string sm_ir_key_text(List graph, IntegerVector out) {
  return ir::key_text(ir_graph_from_r(graph), ir_ids_from_r(out));
}

// [[Rcpp::export(.sm_ir_axes, rng = false)]]
List sm_ir_axes(List graph, List leaf_axes, CharacterVector order) {
  const auto ax =
      ir::axes(ir_graph_from_r(graph), axes_map(leaf_axes), as<std::vector<std::string>>(order));
  List out(ax.size());
  for (std::size_t i = 0; i < ax.size(); ++i)
    out[i] = chr(ax[i]);
  return out;
}

// list(terms, added): the split, and the nodes it added to the graph as
// list(op, val), in id order after the graph's own.
// [[Rcpp::export(.sm_ir_split, rng = false)]]
List sm_ir_split(List graph, int out, List leaf_axes) {
  ir::Graph g = ir_graph_from_r(graph);
  const int before = g.size();
  std::vector<std::vector<ir::SplitPart>> sp;
  SM_R_ERRORS(sp = ir::split(g, ir_id_from_r(out), axes_map(leaf_axes));)
  List terms(sp.size());
  for (std::size_t t = 0; t < sp.size(); ++t) {
    List parts(sp[t].size());
    for (std::size_t p = 0; p < sp[t].size(); ++p) {
      const ir::SplitPart& part = sp[t][p];
      parts[p] =
          List::create(_["axes"] = chr(part.axes), _["ids"] = ids1(part.ids),
                       _["inverse"] = LogicalVector(part.inverse.begin(), part.inverse.end()));
    }
    terms[t] = parts;
  }
  std::vector<std::string> ops;
  std::vector<double> vals;
  for (int i = before; i < g.size(); ++i) {
    ops.push_back(g.op[i]);
    vals.push_back(g.val[i]);
  }
  return List::create(_["terms"] = terms,
                      _["added"] = List::create(_["op"] = chr(ops), _["val"] = wrap(vals)));
}

// [[Rcpp::export(.sm_ir_table_roots, rng = false)]]
SEXP sm_ir_table_roots(List graph, int out, List leaf_axes) {
  const auto roots =
      ir::table_roots(ir_graph_from_r(graph), ir_id_from_r(out), axes_map(leaf_axes));
  if (roots.empty())
    return R_NilValue;
  List terms(roots.size());
  for (std::size_t i = 0; i < roots.size(); ++i)
    terms[i] = ids1(roots[i]);
  return terms;
}

// [[Rcpp::export(.sm_ir_stage_roots, rng = false)]]
IntegerVector sm_ir_stage_roots(List graph, int out, List leaf_axes) {
  const ir::StageRoots r =
      ir::stage_roots(ir_graph_from_r(graph), ir_id_from_r(out), axes_map(leaf_axes));
  IntegerVector roots = ids1(r.roots);
  if (!r.optional.empty())
    roots.attr("optional") = ids1(r.optional);
  return roots;
}

// The reasons operations on fewer axes are computed at each point of the
// function as one row (smkov::ir::recompute_reasons(), nothing staged).
// [[Rcpp::export(.sm_ir_recompute, rng = false)]]
int sm_ir_recompute(List graph, int out, List leaf_axes) {
  return ir::recompute_reasons(ir_graph_from_r(graph), ir_id_from_r(out), axes_map(leaf_axes), {});
}

// [[Rcpp::export(.sm_ir_size, rng = false)]]
int sm_ir_size(List graph, IntegerVector out) {
  return ir::size(ir_graph_from_r(graph), ir_ids_from_r(out));
}

// [[Rcpp::export(.sm_ir_cpp, rng = false)]]
List sm_ir_cpp(List graph, int out, SEXP ext_lengths, CharacterVector formals, bool part,
               IntegerVector cuts, IntegerVector duration_cuts) {
  const ir::Trace tr = trace_of(graph, IntegerVector::create(out), ext_lengths);
  ir::Cpp rc;
  SM_R_ERRORS(rc = ir::to_cpp(tr, ir_id_from_r(out), as<std::vector<std::string>>(formals), part,
                              ir_ids_from_r(cuts), ir_ids_from_r(duration_cuts));)
  return cpp_list(rc);
}

// NULL when the trace is not compiled, else list(main, tables, stage) with
// each source as list(out, rc); stage holds `extended` when there is one.
// [[Rcpp::export(.sm_ir_lower, rng = false)]]
SEXP sm_ir_lower(List graph, IntegerVector out, SEXP ext_lengths, CharacterVector formals,
                 CharacterVector columns, bool emit_code = true) {
  const ir::Trace tr = trace_of(graph, out, ext_lengths);
  ir::Lowered lw;
  SM_R_ERRORS(lw = ir::lower(tr, as<std::vector<std::string>>(formals),
                             as<std::vector<std::string>>(columns), emit_code);)
  if (!lw.ok)
    return R_NilValue;
  List result = List::create(_["main"] = cpp_part(lw.main), _["recompute"] = lw.recompute);
  if (lw.has_tables) {
    List tables(lw.tables.size());
    for (std::size_t t = 0; t < lw.tables.size(); ++t) {
      List parts(lw.tables[t].size());
      for (std::size_t p = 0; p < lw.tables[t].size(); ++p)
        parts[p] = table_part(lw.tables[t][p]);
      tables[t] = parts;
    }
    result["tables"] = tables;
    if (lw.has_table_graph) {
      const auto& tg = lw.table_graph;
      const int n = tg.size();
      List args_list(n);
      for (int i = 0; i < n; ++i)
        args_list[i] = ids1(tg.args[i]);
      result["table_graph"] = List::create(_["op"] = chr(tg.op), _["args"] = args_list,
                                           _["val"] = wrap(tg.val), _["name"] = chr(tg.name));
    }
  }
  if (lw.stage) {
    List stage = stage_list(*lw.stage);
    stage["recompute"] = lw.stage_recompute;
    if (lw.extended) {
      List extended = stage_list(*lw.extended);
      extended["recompute"] = lw.extended_recompute;
      stage["extended"] = extended;
    }
    result["stage"] = stage;
  }
  return result;
}

// NULL when the graph is not a pointwise table program, else list(code,
// literals, operations, node, op, inputs, math) with rows and nodes from one.
// [[Rcpp::export(.sm_ir_table_program, rng = false)]]
SEXP sm_ir_table_program(List graph, int out, CharacterVector inputs) {
  const ir::Graph g = ir_graph_from_r(graph);
  const ir::TableProgram p =
      ir::table_program(g, ir_id_from_r(out), as<std::vector<std::string>>(inputs));
  if (!p.ok)
    return R_NilValue;
  const int n = static_cast<int>(p.op.size());
  IntegerMatrix code(n, 3);
  for (int i = 0; i < n; ++i) {
    code(i, 0) = p.op[i];
    code(i, 1) = p.op[i] == smkov::table::IR_INPUT && p.x[i] < 0 ? NA_INTEGER : p.x[i];
    code(i, 2) = p.y[i];
  }
  List node_inputs(p.operation_inputs.size());
  for (std::size_t i = 0; i < p.operation_inputs.size(); ++i)
    node_inputs[i] = chr(p.operation_inputs[i]);
  std::vector<std::string> ops;
  for (int i : p.operation_node)
    ops.push_back(g.op[i]);
  return List::create(_["code"] = code, _["literals"] = wrap(p.literals),
                      _["operations"] = ids1(p.operations), _["node"] = ids1(p.operation_node),
                      _["op"] = chr(ops), _["inputs"] = node_inputs, _["math"] = p.math);
}

// [[Rcpp::export(.sm_ir_duration_arrivals, rng = false)]]
IntegerVector sm_ir_duration_arrivals(NumericVector values, IntegerVector steps) {
  if (values.size() != steps.size())
    stop("internal: durations and steps differ in length");
  return wrap(ir::duration_arrivals(std::vector<double>(values.begin(), values.end()),
                                    std::vector<int>(steps.begin(), steps.end())));
}

// ---- in-process IR evaluator and SIMD JIT ----------------------------------

// Compile an IR graph root in memory (x86-64 AVX2+FMA machine code when
// `allow_jit` is TRUE and supported, else portable SIMD bytecode evaluator),
// using the bounded core LRU cache when `cache_key` is non-empty.
// Returns NULL if the graph cannot be lowered, or list(ptr, points, simd, jit,
// interp, code_bytes, bytecode).
// [[Rcpp::export(.sm_ir_compile, rng = false)]]
SEXP sm_ir_compile(List graph, int out, CharacterVector data_names, CharacterVector param_names,
                   bool allow_jit, SEXP stage = R_NilValue, std::string cache_key = "") {
  const int root = ir_id_from_r(out);
  std::shared_ptr<smkov::jit::CompiledIr> mod;
  if (!cache_key.empty()) {
    mod = smkov::runtime::global_ir_jit_cache().get(cache_key);
  }
  if (!mod) {
    const ir::Graph g = ir_graph_from_r(graph);
    const std::vector<std::string> dnames = as<std::vector<std::string>>(data_names);
    const std::vector<std::string> pnames = as<std::vector<std::string>>(param_names);
    smkov::jit::StageConfig st;
    if (!Rf_isNull(stage)) {
      st = smkov_r::ir_stage_from_r(List(stage));
    }
    SM_R_ERRORS(
        mod = smkov::runtime::compile_ir_cached(g, root, dnames, pnames, allow_jit, st, cache_key);)
  }
  if (!mod || !mod->ok())
    return R_NilValue;
  if (mod->is_jit()) {
    using Holder = std::shared_ptr<smkov::jit::CompiledIr>;
    const auto owner = smkov_r::owned_external_pointer(std::make_unique<Holder>(mod));
    RObject xb_tag =
        mod->x_batch_fn() != nullptr
            ? RObject(R_MakeExternalPtrFn(smkov::sm_dl_func(mod->x_batch_fn()), R_NilValue, owner))
            : RObject(R_NilValue);
    RObject row_ptr(R_MakeExternalPtrFn(smkov::sm_dl_func(mod->row_fn()), xb_tag, owner));
    RObject pts_ptr(R_MakeExternalPtrFn(smkov::sm_dl_func(mod->points_fn()), R_NilValue, owner));
    return List::create(_["ptr"] = row_ptr, _["points"] = pts_ptr, _["simd"] = true,
                        _["jit"] = true, _["interp"] = false,
                        _["code_bytes"] = static_cast<int>(mod->code_bytes()),
                        _["bytecode"] = R_NilValue);
  }
  RObject row_ptr(R_MakeExternalPtrFn(smkov::sm_dl_func(mod->row_fn()), R_NilValue, R_NilValue));
  RObject pts_ptr(R_MakeExternalPtrFn(smkov::sm_dl_func(mod->points_fn()), R_NilValue, R_NilValue));
  return List::create(_["ptr"] = row_ptr, _["points"] = pts_ptr, _["simd"] = true, _["jit"] = false,
                      _["interp"] = true, _["code_bytes"] = 0,
                      _["bytecode"] = wrap(mod->bytecode()));
}

// Clear the core in-process IR JIT LRU cache (used by tests simulating a fresh session).
// [[Rcpp::export(.sm_ir_jit_cache_clear, rng = false)]]
void sm_ir_jit_cache_clear() {
  smkov::runtime::global_ir_jit_cache().clear();
}

// [[Rcpp::export(.sm_ir_recompute_text, rng = false)]]
std::string sm_ir_recompute_text(int bits) {
  return smkov::ir::recompute_reason_text(bits);
}

// Engine constants the R binding reads once per session instead of repeating
// them: IR size and staging limits, recompute bits, parity tolerances and the
// enum values shared with the engine.
// [[Rcpp::export(.sm_engine_constants, rng = false)]]
List sm_engine_constants() {
  using smkov::answer::Arg;
  using smkov::answer::Leaf;
  using smkov::runtime::CovariateError;
  using smkov::runtime::ParLayout;
  namespace model = smkov::model;
  namespace plan = smkov::plan;
  namespace table = smkov::table;
  auto kinds = IntegerVector::create(
      static_cast<int>(model::STATE_RATE), static_cast<int>(model::TRANSITION_LUMP),
      static_cast<int>(model::SCHEDULED_EVENT), static_cast<int>(model::DURATION_EVENT));
  kinds.attr("names") = wrap(model::kind_names());
  const auto par_layout =
      IntegerVector::create(_["raw"] = static_cast<int>(ParLayout::Raw),
                            _["module"] = static_cast<int>(ParLayout::Module),
                            _["ir_interp"] = static_cast<int>(ParLayout::IrInterp));
  const auto covariate_error =
      IntegerVector::create(_["na"] = static_cast<int>(CovariateError::Na),
                            _["non_finite"] = static_cast<int>(CovariateError::NonFinite),
                            _["xgb_range"] = static_cast<int>(CovariateError::XgbRange));
  const auto ir_axes = IntegerVector::create(_["uniform"] = static_cast<int>(table::IR_UNIFORM),
                                             _["rows"] = static_cast<int>(table::IR_ROWS),
                                             _["cols"] = static_cast<int>(table::IR_COLS),
                                             _["grid"] = static_cast<int>(table::IR_GRID));
  const auto view_type =
      IntegerVector::create(_["raw_all"] = static_cast<int>(model::VIEW_RAW_ALL),
                            _["raw_one"] = static_cast<int>(model::VIEW_RAW_ONE),
                            _["group"] = static_cast<int>(model::VIEW_GROUP),
                            _["total"] = static_cast<int>(model::VIEW_TOTAL),
                            _["by_state"] = static_cast<int>(model::VIEW_BY_STATE),
                            _["by_kind"] = static_cast<int>(model::VIEW_BY_KIND),
                            _["table"] = static_cast<int>(model::VIEW_TABLE));
  const auto probability_output =
      IntegerVector::create(_["state"] = static_cast<int>(plan::OUTPUT_STATE),
                            _["density_marginal"] = static_cast<int>(plan::OUTPUT_DENSITY_MARGINAL),
                            _["density"] = static_cast<int>(plan::OUTPUT_DENSITY),
                            _["point_mass"] = static_cast<int>(plan::OUTPUT_POINT_MASS),
                            _["components"] = static_cast<int>(plan::OUTPUT_COMPONENTS),
                            _["tail"] = static_cast<int>(plan::OUTPUT_TAIL),
                            _["full"] = static_cast<int>(plan::OUTPUT_FULL));
  const auto record_type =
      IntegerVector::create(_["state"] = static_cast<int>(plan::RECORD_STATE),
                            _["density_marginal"] = static_cast<int>(plan::RECORD_DENSITY_MARGINAL),
                            _["point"] = static_cast<int>(plan::RECORD_POINT),
                            _["tail"] = static_cast<int>(plan::RECORD_TAIL),
                            _["density"] = static_cast<int>(plan::RECORD_DENSITY));
  const auto answer_leaf = IntegerVector::create(_["number"] = static_cast<int>(Leaf::NUMBER),
                                                 _["table"] = static_cast<int>(Leaf::TABLE),
                                                 _["other"] = static_cast<int>(Leaf::OTHER));
  const auto answer_arg = IntegerVector::create(
      _["time"] = static_cast<int>(Arg::TIME), _["duration"] = static_cast<int>(Arg::DURATION),
      _["data"] = static_cast<int>(Arg::DATA), _["param"] = static_cast<int>(Arg::PARAM));
  return List::create(
      _["max_compiled"] = ir::kMaxCompiled, _["stage_min_cells"] = smkov::runtime::kStagedMinCells,
      _["stage_extra_min_points"] = smkov::runtime::kStagedExtraMinPoints,
      _["recompute_unexplained"] = static_cast<int>(ir::RECOMPUTE_UNEXPLAINED),
      _["recompute_table"] = static_cast<int>(ir::RECOMPUTE_TABLE),
      _["probe_rel_tol"] = smkov::table::kTableProbeRelTol,
      _["split_rel_tol"] = smkov::runtime::kCppSplitRelTol, _["cashflow_kind"] = kinds,
      _["par_layout"] = par_layout, _["covariate_error"] = covariate_error,
      _["ir_table_ops"] = ir::table_ops(), _["ir_axes"] = ir_axes, _["view_type"] = view_type,
      _["probability_output"] = probability_output, _["record_type"] = record_type,
      _["answer_leaf"] = answer_leaf, _["answer_arg"] = answer_arg);
}

// [[Rcpp::export(.sm_ir_recompute_by_caller, rng = false)]]
int sm_ir_recompute_by_caller(int bits) {
  return ir::recompute_by_caller(bits);
}
