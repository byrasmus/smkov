// Translates R solve inputs directly to smkov::model::solve() and prepare_projection().

#include <Rcpp.h>
#include <smkov/base/error.h>
#include <smkov/gpu/gpu.h>
#include <smkov/solve/gpu.h>
#include <smkov/solve/solve.h>

#include <cmath>
#include <cstddef>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../inst/include/smkov_plugin.h"
#include "owned_external_pointer.h"
#include "r_errors.h"
#include "r_ir_input.h"

using namespace Rcpp;
namespace model = smkov::model;

// Shared last-GPU-report storage (also read by .sm_gpu_last_report()).
smkov::gpu::SolveReport& smkov_r_last_gpu_report() {
  static smkov::gpu::SolveReport report;
  return report;
}

namespace {

using IrFunctionHandle = std::shared_ptr<const model::IrFunction>;
using ParamCache = std::unordered_map<SEXP, model::Function::SharedParam>;

struct BindingCache {
  ParamCache params;
  model::CovariatePackCache covariates;
};

model::Function::SharedParam cached_r_param(SEXP item, ParamCache& cache) {
  auto it = cache.find(item);
  if (it != cache.end()) {
    return it->second;
  }
  const NumericVector pv = as<NumericVector>(item);
  auto sp = std::make_shared<const std::vector<double>>(pv.begin(), pv.end());
  cache.emplace(item, sp);
  return sp;
}

void check_r_interrupt() {
  R_CheckUserInterrupt();
}

bool has_named(const List& x, const char* name) {
  return x.containsElementNamed(name) && !Rf_isNull(x[name]);
}

std::vector<std::string> to_strings(SEXP obj) {
  if (Rf_isNull(obj))
    return {};
  const CharacterVector cv(obj);
  std::vector<std::string> out;
  out.reserve(static_cast<std::size_t>(cv.size()));
  for (R_xlen_t i = 0; i < cv.size(); ++i)
    out.emplace_back(CHAR(STRING_ELT(cv, i)));
  return out;
}

std::vector<double> to_doubles(SEXP obj) {
  if (Rf_isNull(obj))
    return {};
  const NumericVector nv(obj);
  return std::vector<double>(nv.begin(), nv.end());
}

std::vector<int> to_ints(SEXP obj) {
  if (Rf_isNull(obj))
    return {};
  const IntegerVector iv(obj);
  return std::vector<int>(iv.begin(), iv.end());
}

model::Function read_r_function(SEXP obj, int individuals, BindingCache& cache) {
  if (Rf_isNull(obj))
    return model::Function(1.0);
  if (TYPEOF(obj) == REALSXP && Rf_xlength(obj) == 1)
    return model::Function(REAL(obj)[0]);
  if (TYPEOF(obj) == INTSXP && Rf_xlength(obj) == 1)
    return model::Function(static_cast<double>(INTEGER(obj)[0]));

  const List x(obj);
  const std::string kind = as<std::string>(x["kind"]);
  if (kind == "const")
    return model::Function(as<double>(x["value"]));

  if (kind == "ir") {
    XPtr<IrFunctionHandle> ptr(x["handle"]);
    if (ptr.get() == nullptr || *ptr == nullptr)
      smkov::fail("internal: IR function handle is not valid.");
    const List data_list(x["data"]);
    std::vector<NumericVector> keep_cols;
    keep_cols.reserve(static_cast<std::size_t>(data_list.size()));
    std::vector<const double*> cols;
    cols.reserve(static_cast<std::size_t>(data_list.size()));
    for (R_xlen_t i = 0; i < data_list.size(); ++i) {
      keep_cols.emplace_back(as<NumericVector>(data_list[i]));
      const NumericVector& col = keep_cols.back();
      if (col.size() != individuals)
        smkov::fail("internal: IR data column length (%lld) does not match individuals (%d).",
                    static_cast<long long>(col.size()), individuals);
      cols.push_back(REAL(col));
    }
    const List par_list(x["params"]);
    std::vector<model::Function::SharedParam> par_vals;
    par_vals.reserve(static_cast<std::size_t>(par_list.size()));
    for (R_xlen_t i = 0; i < par_list.size(); ++i) {
      par_vals.push_back(cached_r_param(par_list[i], cache.params));
    }
    auto x_packed = cache.covariates.get_or_pack(cols, individuals);
    model::Function fn = model::Function::bind_shared(*ptr, std::move(x_packed), individuals,
                                                      std::move(par_vals), true);
    if (has_named(x, "scale")) {
      const double sc = as<double>(x["scale"]);
      if (sc != 1.0)
        return model::Function::sum_of_products({{model::Function(sc), std::move(fn)}}, true);
    }
    return fn;
  }

  if (kind == "native") {
    SEXP ptr_sexp = x["ptr"];
    if (TYPEOF(ptr_sexp) != EXTPTRSXP || R_ExternalPtrAddrFn(ptr_sexp) == nullptr)
      smkov::fail("Invalid native row function pointer.");
    const auto row_fn = smkov::sm_from_dl_func<smkov::sm_row_fn>(R_ExternalPtrAddrFn(ptr_sexp));
    smkov::sm_points_fn points_fn = nullptr;
    if (has_named(x, "points")) {
      SEXP pts_sexp = x["points"];
      if (TYPEOF(pts_sexp) == EXTPTRSXP && R_ExternalPtrAddrFn(pts_sexp) != nullptr)
        points_fn = smkov::sm_from_dl_func<smkov::sm_points_fn>(R_ExternalPtrAddrFn(pts_sexp));
    }
    const double* xp = nullptr;
    std::size_t xlen = 0;
    if (has_named(x, "x")) {
      const NumericVector xv(x["x"]);
      xp = REAL(xv);
      xlen = static_cast<std::size_t>(xv.size());
    }
    const int nx = as<int>(x["nx"]);
    const double* pp = nullptr;
    std::size_t plen = 0;
    if (has_named(x, "par")) {
      const NumericVector pv(x["par"]);
      pp = REAL(pv);
      plen = static_cast<std::size_t>(pv.size());
    }
    const unsigned axes = static_cast<unsigned>(as<int>(x["axes"]));
    model::Function fn = model::Function::native(row_fn, points_fn, xp, xlen, nx, pp, plen, axes);
    if (has_named(x, "scale"))
      fn.native_binding->scale = as<double>(x["scale"]);
    return fn;
  }

  if (kind == "callback") {
    const Function fn(x["fn"]);
    const unsigned axes = static_cast<unsigned>(as<int>(x["axes"]));
    return model::Function::from_block(
        [fn](const double* t, const double* d, const int* ind, std::size_t count, double* out) {
          NumericVector tv(t, t + count);
          NumericVector dv(d, d + count);
          IntegerVector iv(static_cast<R_xlen_t>(count));
          int* ip = INTEGER(iv);
          for (std::size_t j = 0; j < count; ++j)
            ip[j] = ind[j] + 1;
          const NumericVector res = as<NumericVector>(fn(tv, dv, iv));
          if (static_cast<std::size_t>(res.size()) != count)
            smkov::fail("Model callback returned %lld values; expected %llu.",
                        static_cast<long long>(res.size()),
                        static_cast<unsigned long long>(count));
          std::memcpy(out, REAL(res), count * sizeof(double));
        },
        axes);
  }

  if (kind == "sum_of_products") {
    const List terms_list(x["terms"]);
    model::Function::Terms terms;
    terms.reserve(static_cast<std::size_t>(terms_list.size()));
    for (R_xlen_t t = 0; t < terms_list.size(); ++t) {
      const List factors_list(terms_list[t]);
      std::vector<model::Function> factors;
      factors.reserve(static_cast<std::size_t>(factors_list.size()));
      for (R_xlen_t f = 0; f < factors_list.size(); ++f)
        factors.push_back(read_r_function(factors_list[f], individuals, cache));
      terms.push_back(std::move(factors));
    }
    return model::Function::sum_of_products(std::move(terms), true);
  }

  smkov::fail("internal: unknown R model function kind '%s'.", kind.c_str());
}

model::Model read_r_model(const List& spec, int individuals, BindingCache& cache) {
  auto states = to_strings(spec["states"]);
  const List transitions(spec["transitions"]);
  std::vector<model::Transition> edges;
  std::map<model::Transition, model::Function> intensities;
  edges.reserve(static_cast<std::size_t>(transitions.size()));
  for (R_xlen_t i = 0; i < transitions.size(); ++i) {
    const List tr(transitions[i]);
    const model::Transition edge{as<std::string>(tr["from"]), as<std::string>(tr["to"])};
    edges.push_back(edge);
    intensities.emplace(edge, read_r_function(tr["fn"], individuals, cache));
  }
  return model::Model(std::move(states), std::move(edges), std::move(intensities));
}

smkov::plan::Limit read_r_limit(SEXP obj) {
  smkov::plan::Limit lim;
  if (!Rf_isNull(obj)) {
    lim.set = true;
    lim.value = as<double>(obj);
  }
  return lim;
}

smkov::plan::GridInput read_r_grid(const List& spec) {
  smkov::plan::GridInput g;
  g.steps = as<int>(spec["steps"]);
  g.steps_per_unit = as<int>(spec["steps_per_unit"]);
  g.record_every = as<int>(spec["record_every"]);
  g.probability = read_r_limit(spec["probability"]);
  g.intensity = read_r_limit(spec["intensity"]);
  g.payment = read_r_limit(spec["payment"]);
  return g;
}

std::vector<model::InitialState> read_r_initial(const List& spec) {
  std::vector<model::InitialState> out;
  out.reserve(static_cast<std::size_t>(spec.size()));
  for (R_xlen_t i = 0; i < spec.size(); ++i) {
    const List entry(spec[i]);
    out.push_back({as<std::string>(entry["state"]), to_doubles(entry["mass"]),
                   to_doubles(entry["duration"])});
  }
  return out;
}

model::Cashflows read_r_cashflows(SEXP obj, int individuals, BindingCache& cache) {
  model::Cashflows out;
  if (Rf_isNull(obj))
    return out;
  const List spec(obj);
  if (has_named(spec, "components")) {
    const List comps(spec["components"]);
    out.components.reserve(static_cast<std::size_t>(comps.size()));
    for (R_xlen_t i = 0; i < comps.size(); ++i) {
      const List comp(comps[i]);
      const int kind = as<int>(comp["kind"]);
      if (kind < model::STATE_RATE || kind > model::DURATION_EVENT)
        smkov::fail("internal: unknown cashflow kind %d.", kind);
      model::CashflowComponent entry{as<std::string>(comp["name"]), static_cast<model::Kind>(kind),
                                     {}};
      const List pays(comp["payments"]);
      entry.payments.reserve(static_cast<std::size_t>(pays.size()));
      for (R_xlen_t j = 0; j < pays.size(); ++j) {
        const List pay(pays[j]);
        model::CashflowPayment p;
        if (has_named(pay, "to")) {
          p.where = model::Transition{as<std::string>(pay["from"]), as<std::string>(pay["to"])};
        } else {
          p.where = as<std::string>(pay["state"]);
        }
        p.amount = read_r_function(pay["amount"], individuals, cache);
        if (has_named(pay, "event"))
          p.event = to_doubles(pay["event"]);
        if (has_named(pay, "core"))
          p.shared_core = as<std::string>(pay["core"]);
        if (has_named(pay, "weight"))
          p.weight = read_r_function(pay["weight"], individuals, cache);
        entry.payments.push_back(std::move(p));
      }
      out.components.push_back(std::move(entry));
    }
  }
  if (has_named(spec, "cores")) {
    const List cores(spec["cores"]);
    if (cores.size() > 0) {
      const CharacterVector names = cores.names();
      for (R_xlen_t i = 0; i < cores.size(); ++i) {
        out.cores.emplace(std::string(CHAR(STRING_ELT(names, i))),
                          read_r_function(cores[i], individuals, cache));
      }
    }
  }
  return out;
}

std::vector<model::Output> read_r_outputs(const List& spec, int individuals, BindingCache& cache) {
  std::vector<model::Output> out;
  if (has_named(spec, "prob_type")) {
    const int type = as<int>(spec["prob_type"]);
    if (type < smkov::plan::OUTPUT_STATE || type > smkov::plan::OUTPUT_FULL)
      smkov::fail("internal: unknown probability output type %d.", type);
    out.push_back(
        model::ProbabilityOutput{"probability", static_cast<smkov::plan::Output>(type)});
  }
  if (has_named(spec, "views")) {
    const List views(spec["views"]);
    for (R_xlen_t i = 0; i < views.size(); ++i) {
      const List v(views[i]);
      const int type = as<int>(v["type"]);
      if (type < model::VIEW_RAW_ALL || type > model::VIEW_TABLE)
        smkov::fail("internal: unknown cashflow view type %d.", type);
      model::CashflowOutput co;
      co.name = "view:" + as<std::string>(v["name"]);
      co.type = static_cast<model::ViewType>(type);
      co.members = to_strings(v["members"]);
      co.terminal = as<bool>(v["terminal"]);
      co.weight = read_r_function(v["weight"], individuals, cache);
      if (has_named(v, "frame"))
        co.frame = as<bool>(v["frame"]);
      if (has_named(v, "coeffs"))
        co.coeffs = to_doubles(v["coeffs"]);
      if (has_named(v, "columns")) {
        const List cols(v["columns"]);
        co.columns.reserve(static_cast<std::size_t>(cols.size()));
        for (R_xlen_t c = 0; c < cols.size(); ++c) {
          const List col(cols[c]);
          model::NamedColumn nc;
          nc.name = as<std::string>(col["name"]);
          nc.members = to_strings(col["members"]);
          if (has_named(col, "coeffs"))
            nc.coeffs = to_doubles(col["coeffs"]);
          co.columns.push_back(std::move(nc));
        }
      }
      out.push_back(std::move(co));
    }
  }
  return out;
}

std::optional<model::Aggregation> read_r_aggregation(SEXP obj) {
  if (Rf_isNull(obj))
    return std::nullopt;
  const List spec(obj);
  model::Aggregation agg;
  if (has_named(spec, "weights"))
    agg.weights = to_doubles(spec["weights"]);
  if (has_named(spec, "explicit_keys") && as<bool>(spec["explicit_keys"])) {
    agg.explicit_keys = true;
    if (has_named(spec, "double_keys")) {
      const List dk(spec["double_keys"]);
      agg.double_keys.reserve(static_cast<std::size_t>(dk.size()));
      for (R_xlen_t i = 0; i < dk.size(); ++i)
        agg.double_keys.push_back(to_doubles(dk[i]));
    }
    if (has_named(spec, "int_keys")) {
      const List ik(spec["int_keys"]);
      agg.int_keys.reserve(static_cast<std::size_t>(ik.size()));
      for (R_xlen_t i = 0; i < ik.size(); ++i)
        agg.int_keys.push_back(to_ints(ik[i]));
    }
  }
  return agg;
}

bool r_opt_bool(const char* name, bool def) {
  SEXP v = Rf_GetOption1(Rf_install(name));
  if (Rf_isNull(v) || TYPEOF(v) != LGLSXP || Rf_xlength(v) != 1 || LOGICAL(v)[0] == NA_LOGICAL)
    return def;
  return LOGICAL(v)[0] == TRUE;
}

int r_opt_int(const char* name, int def, int min_val) {
  SEXP s = Rf_GetOption1(Rf_install(name));
  if (Rf_isNull(s))
    return def;
  constexpr int kMax = std::numeric_limits<int>::max();
  double v = NA_REAL;
  if (Rf_xlength(s) == 1 && (TYPEOF(s) == INTSXP || TYPEOF(s) == REALSXP))
    v = Rf_asReal(s);
  if (!std::isfinite(v) || v < min_val || v > kMax || std::trunc(v) != v)
    smkov::fail("Set options(%s = n) with a whole number from %d to %d.", name, min_val, kMax);
  return static_cast<int>(v);
}

smkov::gpu::SimulatedFailure r_gpu_sim_failure() {
  using smkov::gpu::SimulatedFailure;
  SEXP s = Rf_GetOption1(Rf_install("smkov.gpu_simulate_failure"));
  if (Rf_isNull(s) || Rf_xlength(s) != 1)
    return SimulatedFailure::None;
  if (TYPEOF(s) == LGLSXP && LOGICAL(s)[0] == TRUE)
    return SimulatedFailure::ExecutionError;
  if (TYPEOF(s) != STRSXP || STRING_ELT(s, 0) == NA_STRING)
    return SimulatedFailure::None;
  return smkov::gpu::parse_simulated_failure(CHAR(STRING_ELT(s, 0)));
}

smkov::gpu::SolveOptions read_r_device(const std::string& mode, int threads) {
  using namespace smkov::gpu;
  SolveOptions opt;
  opt.cpu_threads = threads > 0 ? threads : 0;
  if (!parse_device_mode(mode, opt))
    smkov::fail(
        "Unknown option `smkov.device` '%s'; use \"auto\", \"cpu\", \"gpu\", \"gpu:1d\", "
        "\"gpu:2d\", or \"gpu:cohort\".",
        mode.c_str());
  SEXP prec_opt = Rf_GetOption1(Rf_install("smkov.gpu_precision"));
  if (!Rf_isNull(prec_opt)) {
    if (TYPEOF(prec_opt) != STRSXP || Rf_xlength(prec_opt) != 1 ||
        STRING_ELT(prec_opt, 0) == NA_STRING)
      smkov::fail("Option `smkov.gpu_precision` must be \"float64\", \"mixed\", or \"float32\".");
    Precision prec = opt.precision;
    const std::string pstr = CHAR(STRING_ELT(prec_opt, 0));
    if (!parse_precision(pstr, prec))
      smkov::fail(
          "Unknown option `smkov.gpu_precision` '%s'; use \"float64\", \"mixed\", or \"float32\".",
          pstr.c_str());
    if (opt.preference != DevicePreference::Cpu)
      opt.precision = prec;
  }
  if (opt.preference != DevicePreference::Cpu) {
    opt.device_index = r_opt_int("smkov.gpu_device", -1, -1);
    opt.max_chunk_B = r_opt_int("smkov.gpu_max_chunk", 0, 0);
    opt.allow_cpu_fallback = r_opt_bool("smkov.gpu_fallback", true);
    opt.simulate_unavailable = r_opt_bool("smkov.gpu_simulate_unavailable", false);
    opt.sim_failure = r_gpu_sim_failure();
  }
  return opt;
}

NumericVector result_array_to_r(const model::ResultArray& arr, bool map_nan_to_na) {
  NumericVector v(no_init(static_cast<R_xlen_t>(arr.values.size())));
  if (!arr.values.empty()) {
    double* dst = REAL(v);
    if (!map_nan_to_na) {
      std::memcpy(dst, arr.values.data(), arr.values.size() * sizeof(double));
    } else {
      for (std::size_t i = 0; i < arr.values.size(); ++i) {
        const double x = arr.values[i];
        dst[i] = std::isnan(x) ? NA_REAL : x;
      }
    }
  }
  if (arr.dimensions.size() > 1) {
    IntegerVector dims(arr.dimensions.begin(), arr.dimensions.end());
    v.attr("dim") = dims;
  }
  return v;
}

SEXP buckets_to_r(const std::vector<model::BucketDescription>& buckets, int steps_per_unit) {
  if (buckets.empty())
    return R_NilValue;
  const R_xlen_t nb = static_cast<R_xlen_t>(buckets.size());
  IntegerVector bucket(nb), individuals(nb), steps(nb);
  CharacterVector initial(nb);
  NumericVector min_horizon(nb), max_horizon(nb);
  LogicalVector uniform(nb);
  const double spu = static_cast<double>(steps_per_unit);
  for (R_xlen_t i = 0; i < nb; ++i) {
    const auto& b = buckets[static_cast<std::size_t>(i)];
    bucket[i] = static_cast<int>(i) + 1;
    individuals[i] = b.individuals;
    std::string init_label;
    for (std::size_t j = 0; j < b.initial_states.size(); ++j) {
      if (j > 0)
        init_label += "+";
      init_label += b.initial_states[j];
    }
    initial[i] = init_label;
    min_horizon[i] = static_cast<double>(b.min_steps) / spu;
    max_horizon[i] = static_cast<double>(b.max_steps) / spu;
    steps[i] = b.max_steps;
    uniform[i] = b.uniform_horizon;
  }
  return DataFrame::create(_["bucket"] = bucket, _["individuals"] = individuals,
                           _["initial"] = initial, _["min_horizon"] = min_horizon,
                           _["max_horizon"] = max_horizon, _["steps"] = steps,
                           _["uniform"] = uniform, _["stringsAsFactors"] = false);
}

}  // namespace

// [[Rcpp::export(.sm_ir_function, rng = false)]]
SEXP sm_ir_function(List graph, int out, CharacterVector data_names, CharacterVector param_names,
                    bool allow_jit, bool split_axes) {
  SM_R_ERRORS({
    auto handle = std::make_unique<IrFunctionHandle>(std::make_shared<const model::IrFunction>(
        smkov_r::ir_graph_from_r(graph), smkov_r::ir_id_from_r(out),
        as<std::vector<std::string>>(data_names), as<std::vector<std::string>>(param_names),
        allow_jit, split_axes));
    return smkov_r::owned_external_pointer(std::move(handle));
  })
}

// [[Rcpp::export(.sm_ir_function_info, rng = false)]]
List sm_ir_function_info(SEXP fn_ptr, int n_ind = 1, int n_time = 1, int n_dur = 1,
                         bool same_covs = false, double dur_step = 1.0,
                         SEXP dur_limit = R_NilValue) {
  SM_R_ERRORS({
    XPtr<IrFunctionHandle> ptr(fn_ptr);
    if (ptr.get() == nullptr || *ptr == nullptr)
      smkov::fail("internal: IR function handle is not valid.");
    const bool has_lim = !Rf_isNull(dur_limit);
    const auto info = (**ptr).inspect(n_ind, n_time, n_dur, same_covs, dur_step, has_lim,
                                      has_lim ? as<double>(dur_limit) : 0.0);
    return List::create(_["axes"] = static_cast<int>(info.axes), _["is_jit"] = info.is_jit,
                        _["n_terms"] = info.n_terms,
                        _["factor_axes"] = wrap(info.factor_axes),
                        _["factor_keys"] = wrap(info.factor_keys),
                        _["stage_decision"] = info.stage_decision,
                        _["stage_axes"] = wrap(info.stage_axes),
                        _["stage_keys"] = wrap(info.stage_keys),
                        _["stage_k"] = info.stage_k,
                        _["stage_recompute"] = info.stage_recompute,
                        _["row_recompute"] = info.row_recompute);
  })
}

// Evaluate an IrFunction at a small sample of (t, d, individual) points for parity checking.
// [[Rcpp::export(.sm_ir_function_eval, rng = false)]]
NumericVector sm_ir_function_eval(SEXP fn_ptr, NumericVector t, NumericVector d,
                                  List data_cols, List param_vals) {
  SM_R_ERRORS({
    XPtr<IrFunctionHandle> ptr(fn_ptr);
    if (ptr.get() == nullptr || *ptr == nullptr)
      smkov::fail("internal: IR function handle is not valid.");
    const R_xlen_t n = t.size();
    if (d.size() != n)
      smkov::fail("internal: t and d lengths differ.");
    const int nx = static_cast<int>(data_cols.size());
    std::vector<NumericVector> d_keep(static_cast<std::size_t>(nx));
    std::vector<const double*> d_ptrs(static_cast<std::size_t>(nx), nullptr);
    for (int c = 0; c < nx; ++c) {
      d_keep[static_cast<std::size_t>(c)] = as<NumericVector>(data_cols[c]);
      d_ptrs[static_cast<std::size_t>(c)] = d_keep[static_cast<std::size_t>(c)].begin();
    }
    std::vector<NumericVector> p_keep(static_cast<std::size_t>(param_vals.size()));
    std::vector<const double*> p_ptrs(p_keep.size(), nullptr);
    std::vector<std::size_t> p_lens(p_keep.size(), 0u);
    for (std::size_t i = 0; i < p_keep.size(); ++i) {
      SEXP item = param_vals[static_cast<R_xlen_t>(i)];
      if (TYPEOF(item) == REALSXP) {
        const auto len = static_cast<std::size_t>(Rf_xlength(item));
        p_ptrs[i] = len ? REAL(item) : nullptr;
        p_lens[i] = len;
      } else {
        p_keep[i] = as<NumericVector>(item);
        const auto len = static_cast<std::size_t>(p_keep[i].size());
        p_ptrs[i] = len ? REAL(p_keep[i]) : nullptr;
        p_lens[i] = len;
      }
    }
    const auto vals = (**ptr).eval_points(t.begin(), d.begin(), static_cast<std::size_t>(n),
                                          d_ptrs.empty() ? nullptr : d_ptrs.data(), nx,
                                          p_ptrs.empty() ? nullptr : p_ptrs.data(),
                                          p_lens.empty() ? nullptr : p_lens.data(), p_keep.size());
    return wrap(vals);
  })
}

// [[Rcpp::export(.sm_plan_active, rng = false)]]
List sm_plan_active(CharacterVector states, CharacterVector from, CharacterVector to,
                    CharacterVector initial_states, SEXP cashflows_meta, SEXP views_meta,
                    bool record) {
  SM_R_ERRORS({
    model::Description desc;
    std::vector<model::Transition> edges;
    edges.reserve(static_cast<std::size_t>(from.size()));
    for (R_xlen_t i = 0; i < from.size(); ++i)
      edges.push_back({std::string(CHAR(STRING_ELT(from, i))),
                       std::string(CHAR(STRING_ELT(to, i)))});
    desc.ss = model::make_state_space(to_strings(states), edges);
    desc.initial = to_strings(initial_states);
    desc.record = record;

    if (!Rf_isNull(cashflows_meta)) {
      const List comps(cashflows_meta);
      desc.components.reserve(static_cast<std::size_t>(comps.size()));
      for (R_xlen_t i = 0; i < comps.size(); ++i) {
        const List comp(comps[i]);
        model::NamedComponent nc;
        nc.name = as<std::string>(comp["name"]);
        nc.kind = static_cast<model::Kind>(as<int>(comp["kind"]));
        const List pays(comp["payments"]);
        nc.payments.reserve(static_cast<std::size_t>(pays.size()));
        for (R_xlen_t j = 0; j < pays.size(); ++j) {
          const List pay(pays[j]);
          model::NamedPayment np;
          if (has_named(pay, "to")) {
            np.where = model::Transition{as<std::string>(pay["from"]),
                                         as<std::string>(pay["to"])};
          } else {
            np.where = as<std::string>(pay["state"]);
          }
          np.core = has_named(pay, "core") ? as<int>(pay["core"]) - 1 : -1;
          np.weighted = has_named(pay, "weighted") && as<bool>(pay["weighted"]);
          if (has_named(pay, "event_key"))
            np.event_key = as<std::string>(pay["event_key"]);
          nc.payments.push_back(std::move(np));
        }
        desc.components.push_back(std::move(nc));
      }
    }

    if (!Rf_isNull(views_meta)) {
      const List views(views_meta);
      desc.views.reserve(static_cast<std::size_t>(views.size()));
      for (R_xlen_t i = 0; i < views.size(); ++i) {
        const List v(views[i]);
        model::NamedView nv;
        nv.name = as<std::string>(v["name"]);
        nv.type = static_cast<model::ViewType>(as<int>(v["type"]));
        nv.members = to_strings(v["members"]);
        nv.weighted = has_named(v, "weighted") && as<bool>(v["weighted"]);
        nv.terminal = as<bool>(v["terminal"]);
        nv.frame = has_named(v, "frame") && as<bool>(v["frame"]);
        if (has_named(v, "coeffs"))
          nv.coeffs = to_doubles(v["coeffs"]);
        if (has_named(v, "columns")) {
          const List cols(v["columns"]);
          nv.columns.reserve(static_cast<std::size_t>(cols.size()));
          for (R_xlen_t c = 0; c < cols.size(); ++c) {
            const List col(cols[c]);
            model::NamedColumn nc;
            nc.name = as<std::string>(col["name"]);
            nc.members = to_strings(col["members"]);
            if (has_named(col, "coeffs"))
              nc.coeffs = to_doubles(col["coeffs"]);
            nv.columns.push_back(std::move(nc));
          }
        }
        desc.views.push_back(std::move(nv));
      }
    }

    const model::Planned p = model::plan_model(desc);
    CharacterVector p_states(static_cast<R_xlen_t>(p.states.size()));
    for (std::size_t i = 0; i < p.states.size(); ++i)
      p_states[static_cast<R_xlen_t>(i)] = desc.ss.states[static_cast<std::size_t>(p.states[i])];
    IntegerVector active_tr(static_cast<R_xlen_t>(p.exits.size()));
    for (std::size_t i = 0; i < p.exits.size(); ++i)
      active_tr[static_cast<R_xlen_t>(i)] = p.exits[i].transition + 1;
    List active_tasks(static_cast<R_xlen_t>(p.cf.tasks.size()));
    for (std::size_t i = 0; i < p.cf.tasks.size(); ++i) {
      const auto& tk = p.cf.tasks[i];
      active_tasks[static_cast<R_xlen_t>(i)] = List::create(
          _["component"] = tk.component + 1, _["payment"] = tk.payment + 1,
          _["core"] = tk.core >= 0 ? tk.core + 1 : 0);
    }
    List active_atts(static_cast<R_xlen_t>(p.cf.atts.size()));
    for (std::size_t i = 0; i < p.cf.atts.size(); ++i) {
      const auto& a = p.cf.atts[i];
      active_atts[static_cast<R_xlen_t>(i)] = List::create(
          _["component"] = a.component + 1, _["payment"] = a.payment + 1,
          _["weighted"] = a.weighted);
    }
    List views_out(static_cast<R_xlen_t>(p.views.size()));
    CharacterVector vnames(static_cast<R_xlen_t>(p.views.size()));
    for (std::size_t i = 0; i < p.views.size(); ++i) {
      const auto& pv = p.views[i];
      vnames[static_cast<R_xlen_t>(i)] = pv.name;
      views_out[static_cast<R_xlen_t>(i)] = List::create(
          _["name"] = pv.name, _["leaves"] = wrap(pv.leaves), _["terminal"] = pv.terminal,
          _["output"] = pv.single ? "single" : "list");
    }
    views_out.names() = vnames;
    LogicalVector hp(static_cast<R_xlen_t>(p.has_point.size()));
    for (std::size_t i = 0; i < p.has_point.size(); ++i)
      hp[static_cast<R_xlen_t>(i)] = p.has_point[i] != 0;
    return List::create(_["states"] = p_states, _["has_point"] = hp,
                        _["active_transitions"] = active_tr, _["active_tasks"] = active_tasks,
                        _["active_atts"] = active_atts, _["views"] = views_out);
  })
}

// [[Rcpp::export(.sm_prepare_projection, rng = false)]]
SEXP sm_prepare_projection(List model_spec, List grid_spec, List initial_spec, int individuals,
                           SEXP cashflows_spec, List outputs_spec, SEXP horizons,
                           SEXP aggregation) {
  SM_R_ERRORS({
    BindingCache cache;
    model::SolveRequest req;
    req.individuals = individuals;
    req.check_unit_mass = false;
    req.grid = read_r_grid(grid_spec);
    req.initial = read_r_initial(initial_spec);
    req.outputs = read_r_outputs(outputs_spec, individuals, cache);
    if (!Rf_isNull(horizons))
      req.horizons = to_doubles(horizons);
    req.aggregation = read_r_aggregation(aggregation);
    const model::Model m = read_r_model(model_spec, individuals, cache);
    const model::Cashflows cf = read_r_cashflows(cashflows_spec, individuals, cache);
    auto plan = std::make_unique<model::ProjectionPlan>(model::prepare_projection(m, req, cf));
    return smkov_r::owned_external_pointer(std::move(plan));
  })
}

// [[Rcpp::export(.sm_describe_model, rng = false)]]
List sm_describe_model(List model_spec, List grid_spec, List initial_spec, int individuals,
                       SEXP cashflows_spec, List outputs_spec, int batch_size,
                       std::string device_mode, SEXP horizons, bool has_custom_prob) {
  SM_R_ERRORS({
    BindingCache cache;
    model::SolveRequest req;
    req.individuals = individuals;
    req.check_unit_mass = false;
    req.grid = read_r_grid(grid_spec);
    req.initial = read_r_initial(initial_spec);
    req.outputs = read_r_outputs(outputs_spec, individuals, cache);
    if (!Rf_isNull(horizons))
      req.horizons = to_doubles(horizons);
    const model::Model m = read_r_model(model_spec, individuals, cache);
    const model::Cashflows cf = read_r_cashflows(cashflows_spec, individuals, cache);

    model::Execution exec(1);
    exec.batch_size = batch_size;
    exec.index_base = 1;
    if (has_custom_prob) {
      exec.on_record = [](int, const smkov::Solver&, const std::vector<int>*) {};
    } else {
      const smkov::gpu::SolveOptions device = read_r_device(device_mode, 1);
      exec.prefer_gpu = (device.preference != smkov::gpu::DevicePreference::Cpu);
    }

    const model::SolveDescription desc = model::describe(m, req, cf, exec);
    List outs(static_cast<R_xlen_t>(desc.outputs.size()));
    for (std::size_t i = 0; i < desc.outputs.size(); ++i) {
      const auto& o = desc.outputs[i];
      outs[static_cast<R_xlen_t>(i)] = List::create(
          _["name"] = o.name, _["is_probability"] = o.is_probability,
          _["probability_type"] = o.probability_type, _["terminal"] = o.terminal,
          _["leaves"] = wrap(o.leaves), _["bytes"] = o.bytes);
    }
    return List::create(_["individuals"] = desc.individuals, _["states"] = wrap(desc.states),
                        _["point_states"] = desc.point_states, _["steps"] = desc.steps,
                        _["steps_per_unit"] = desc.steps_per_unit,
                        _["record_every"] = desc.record_every, _["intervals"] = desc.intervals,
                        _["duration_cells"] = desc.duration_cells, _["has_tail"] = desc.has_tail,
                        _["batches"] = desc.batches, _["times"] = wrap(desc.times),
                        _["outputs"] = outs,
                        _["portfolio_plan"] = buckets_to_r(desc.buckets, desc.steps_per_unit));
  })
}

// [[Rcpp::export(.sm_solve_model)]]
List sm_solve_model(List model_spec, List grid_spec, List initial_spec, int individuals,
                    SEXP cashflows_spec, List outputs_spec, int threads, int batch_size,
                    std::string device_mode, std::string cache_dir, SEXP horizons, SEXP aggregation,
                    SEXP prepared_ptr, SEXP on_record_fn, bool group_rows) {
  SM_R_ERRORS({
    BindingCache cache;
    model::SolveRequest req;
    req.individuals = individuals;
    req.check_unit_mass = false;
    req.grid = read_r_grid(grid_spec);
    req.initial = read_r_initial(initial_spec);
    req.outputs = read_r_outputs(outputs_spec, individuals, cache);
    const bool has_horizons = !Rf_isNull(horizons);
    if (has_horizons)
      req.horizons = to_doubles(horizons);
    req.aggregation = read_r_aggregation(aggregation);
    const model::Model m = read_r_model(model_spec, individuals, cache);
    const model::Cashflows cf = read_r_cashflows(cashflows_spec, individuals, cache);

    const model::ProjectionPlan* plan = nullptr;
    if (!Rf_isNull(prepared_ptr)) {
      XPtr<model::ProjectionPlan> p(prepared_ptr);
      if (p.get() == nullptr)
        smkov::fail("internal: prepared projection plan pointer is not valid.");
      plan = p.get();
    }

    model::Execution exec(threads, check_r_interrupt);
    exec.batch_size = batch_size;
    exec.group = group_rows;
    exec.index_base = 1;

    smkov::gpu::SolveReport gpu_report;
    const smkov::gpu::SolveOptions device = read_r_device(device_mode, threads);
    if (!Rf_isNull(on_record_fn)) {
      const Function r_cb(on_record_fn);
      exec.on_record = [r_cb](int r, const smkov::Solver& s, const std::vector<int>* rows) {
        const std::size_t dens_len =
            static_cast<std::size_t>(s.B) * static_cast<std::size_t>(s.S) *
            static_cast<std::size_t>(s.Kr);
        NumericVector dens(no_init(static_cast<R_xlen_t>(dens_len)));
        smkov::probability(s, smkov::plan::RECORD_DENSITY, REAL(dens));
        dens.attr("dim") = IntegerVector::create(s.B, s.S, s.Kr);
        NumericMatrix pt(s.B, s.S);
        smkov::probability(s, smkov::plan::RECORD_POINT, REAL(pt));
        NumericMatrix tl(s.B, s.S);
        smkov::probability(s, smkov::plan::RECORD_TAIL, REAL(tl));
        RObject rows_r = R_NilValue;
        if (rows != nullptr) {
          IntegerVector iv(static_cast<R_xlen_t>(rows->size()));
          for (std::size_t i = 0; i < rows->size(); ++i)
            iv[static_cast<R_xlen_t>(i)] = (*rows)[i] + 1;
          rows_r = iv;
        }
        r_cb(r, dens, pt, tl, rows_r);
      };
    } else if (device.preference != smkov::gpu::DevicePreference::Cpu) {
      smkov::gpu::use_device(exec, device, gpu_report, cache_dir);
    }

    model::Result res = plan ? model::solve_prepared(*plan, m, req, cf, exec)
                             : model::solve(m, req, cf, exec);

    if (device.preference != smkov::gpu::DevicePreference::Cpu && Rf_isNull(on_record_fn)) {
      smkov_r_last_gpu_report() = gpu_report;
    } else {
      smkov::gpu::SolveReport cpu_rep;
      cpu_rep.executed_mode = smkov::gpu::LaunchMode::Cpu;
      cpu_rep.device_name = res.report.device_name;
      cpu_rep.row_groups = res.report.row_groups;
      smkov_r_last_gpu_report() = cpu_rep;
    }

    List outputs(static_cast<R_xlen_t>(res.outputs.size()));
    CharacterVector out_names(static_cast<R_xlen_t>(res.outputs.size()));
    for (std::size_t i = 0; i < res.outputs.size(); ++i) {
      const auto& o = res.outputs[i];
      out_names[static_cast<R_xlen_t>(i)] = o.name;
      const bool is_prob = (o.name == "probability");
      List arrs(static_cast<R_xlen_t>(o.arrays.size()));
      CharacterVector arr_names(static_cast<R_xlen_t>(o.arrays.size()));
      for (std::size_t j = 0; j < o.arrays.size(); ++j) {
        arr_names[static_cast<R_xlen_t>(j)] = o.arrays[j].name;
        arrs[static_cast<R_xlen_t>(j)] =
            result_array_to_r(o.arrays[j], is_prob && has_horizons);
      }
      arrs.names() = arr_names;
      outputs[static_cast<R_xlen_t>(i)] = arrs;
    }
    outputs.names() = out_names;

    RObject agg_r = R_NilValue;
    if (res.aggregation) {
      agg_r = List::create(_["individuals"] = res.aggregation->individuals,
                           _["groups"] = res.aggregation->groups,
                           _["weight"] = res.aggregation->total_weight);
    }
    const auto& rep = res.report;
    List report_r = List::create(
        _["kernel"] = rep.kernel, _["device"] = rep.device, _["device_name"] = rep.device_name,
        _["precision"] = rep.precision, _["fallback_reason"] = rep.fallback_reason,
        _["plan_reason"] = gpu_report.plan_reason, _["fell_back"] = gpu_report.fell_back_to_cpu,
        _["chunks"] = rep.chunks, _["row_groups"] = rep.row_groups,
        _["prepared_plan"] = rep.prepared_plan);

    return List::create(_["states"] = wrap(res.states), _["times"] = wrap(res.times),
                        _["durations"] = wrap(res.durations), _["outputs"] = outputs,
                        _["aggregation"] = agg_r, _["report"] = report_r,
                        _["portfolio_plan"] = buckets_to_r(res.buckets, req.grid.steps_per_unit));
  })
}

// ---- GPU device discovery, cache, OpenMP, and finiteness helpers ------------

// [[Rcpp::export(.sm_gpu_devices, rng = false)]]
DataFrame sm_gpu_devices() {
  const auto& devs = smkov::gpu::global_runner().devices();
  const R_xlen_t n =
      std::count_if(devs.begin(), devs.end(), [](const auto& device) { return device.is_gpu(); });
  IntegerVector index(n), compute_units(n), subgroup_width(n);
  CharacterVector name(n), vendor(n), platform(n), driver(n), fp64_tier(n), reason(n),
      fingerprint(n);
  NumericVector vram_gb(n), est_fp64_gflops(n);
  LogicalVector fp64_ok(n);
  R_xlen_t i = 0;
  for (const auto& d : devs) {
    if (!d.is_gpu())
      continue;
    index[i] = d.index;
    name[i] = d.name;
    vendor[i] = smkov::gpu::vendor_label(d.vendor);
    platform[i] = d.platform;
    driver[i] = d.driver_version;
    compute_units[i] = static_cast<int>(d.compute_units);
    subgroup_width[i] = static_cast<int>(d.subgroup_width);
    fp64_tier[i] = smkov::gpu::fp64_tier_label(d.fp64_tier);
    vram_gb[i] = static_cast<double>(d.global_mem_bytes) / (1024.0 * 1024.0 * 1024.0);
    est_fp64_gflops[i] = d.est_fp64_gflops;
    fp64_ok[i] = d.supports_fp64();
    reason[i] = d.unavailable_reason;
    fingerprint[i] = d.fingerprint();
    ++i;
  }
  return DataFrame::create(
      _["index"] = index, _["name"] = name, _["vendor"] = vendor, _["platform"] = platform,
      _["driver"] = driver, _["compute_units"] = compute_units,
      _["subgroup_width"] = subgroup_width, _["fp64_tier"] = fp64_tier, _["vram_gb"] = vram_gb,
      _["est_fp64_gflops"] = est_fp64_gflops, _["fp64_ok"] = fp64_ok, _["reason"] = reason,
      _["fingerprint"] = fingerprint, _["stringsAsFactors"] = false);
}

// [[Rcpp::export(.sm_cpu_isa, rng = false)]]
std::string sm_cpu_isa() {
  return std::string(smkov::gpu::cpu_isa_label());
}

// [[Rcpp::export(.sm_gpu_probe_device, rng = false)]]
List sm_gpu_probe_device(int index) {
  std::string reason;
  const bool ok = smkov::gpu::global_runner().probe_device(index, reason);
  return List::create(_["ok"] = ok, _["reason"] = reason);
}

// [[Rcpp::export(.sm_load_gpu_probes, rng = false)]]
List sm_load_gpu_probes(const std::string& path) {
  const auto entries = smkov::runtime::load_gpu_probes(path);
  List out(static_cast<R_xlen_t>(entries.size()));
  CharacterVector names(static_cast<R_xlen_t>(entries.size()));
  for (std::size_t i = 0; i < entries.size(); ++i) {
    const auto& rec = entries[i];
    names[static_cast<R_xlen_t>(i)] = rec.fingerprint;
    out[static_cast<R_xlen_t>(i)] =
        List::create(_["ok"] = rec.ok, _["reason"] = rec.reason, _["at"] = rec.at);
  }
  out.names() = names;
  return out;
}

// [[Rcpp::export(.sm_save_gpu_probe, rng = false)]]
bool sm_save_gpu_probe(const std::string& path, const std::string& fingerprint, bool ok,
                       const std::string& reason, double at) {
  smkov::runtime::GpuProbeRecord rec;
  rec.fingerprint = fingerprint;
  rec.ok = ok;
  rec.reason = reason;
  rec.at = at;
  return smkov::runtime::save_gpu_probe(path, rec);
}

// [[Rcpp::export(.sm_gpu_block_device, rng = false)]]
void sm_gpu_block_device(std::string fingerprint, std::string reason) {
  smkov::gpu::global_runner().mark_device_blocked(fingerprint, reason);
}

// [[Rcpp::export(.sm_gpu_clear_blocked, rng = false)]]
void sm_gpu_clear_blocked() {
  smkov::gpu::global_runner().clear_blocked_devices();
}

// [[Rcpp::export(.sm_gpu_set_cache_dir, rng = false)]]
void sm_gpu_set_cache_dir(std::string dir) {
  smkov::gpu::global_runner().set_binary_cache_dir(dir);
}

// [[Rcpp::export(.sm_gpu_clear_programs, rng = false)]]
void sm_gpu_clear_programs() {
  smkov::gpu::global_runner().clear_program_cache();
}

// [[Rcpp::export(.sm_gpu_cache_revision, rng = false)]]
double sm_gpu_cache_revision() {
  return static_cast<double>(smkov::gpu::global_plan_cache().revision());
}

// [[Rcpp::export(.sm_machine_fingerprint, rng = false)]]
std::string sm_machine_fingerprint(int openmp_procs) {
  return smkov::runtime::machine_fingerprint(openmp_procs);
}

// [[Rcpp::export(.sm_gpu_cache_load, rng = false)]]
double sm_gpu_cache_load(const std::string& path, const std::string& machine) {
  return static_cast<double>(smkov::gpu::load_plan_cache_file(path, machine));
}

// [[Rcpp::export(.sm_gpu_cache_save, rng = false)]]
double sm_gpu_cache_save(const std::string& path, const std::string& machine) {
  std::uint64_t saved_revision = 0;
  if (!smkov::gpu::save_plan_cache_file(path, machine, saved_revision))
    return -1.0;
  return static_cast<double>(saved_revision);
}

// [[Rcpp::export(.sm_gpu_last_report, rng = false)]]
List sm_gpu_last_report() {
  const auto& r = smkov_r_last_gpu_report();
  return List::create(
      _["mode"] = smkov::gpu::launch_mode_label(r.executed_mode),
      _["precision"] = smkov::gpu::precision_label(r.precision), _["device"] = r.device_name,
      _["plan_reason"] = r.plan_reason, _["fell_back"] = r.fell_back_to_cpu,
      _["fallback_reason"] = r.fallback_reason, _["chunks"] = r.chunks,
      _["row_groups"] = r.row_groups, _["local_size"] = static_cast<int>(r.local_size),
      _["compile_ms"] = r.compile_ms, _["h2d_ms"] = r.h2d_ms, _["kernel_ms"] = r.kernel_ms,
      _["d2h_ms"] = r.d2h_ms, _["total_ms"] = r.total_ms);
}

// [[Rcpp::export(.sm_gpu_reset_cache, rng = false)]]
void sm_gpu_reset_cache() {
  smkov::gpu::global_plan_cache().clear();
}

// [[Rcpp::export(.sm_gpu_register_xgboost, rng = false)]]
void sm_gpu_register_xgboost(SEXP fn_ptr) {
  if (TYPEOF(fn_ptr) != EXTPTRSXP)
    return;
  auto fn = smkov::sm_from_dl_func<smkov::sm_row_fn>(R_ExternalPtrAddrFn(fn_ptr));
  smkov::gpu::register_xgboost_fn(fn);
}

// [[Rcpp::export(.sm_all_finite, rng = false)]]
bool sm_all_finite(SEXP x, int threads) {
  if (threads < 1)
    stop("internal: thread count must be positive");
  if (TYPEOF(x) != REALSXP)
    return true;
  return smkov::all_finite(REAL_RO(x), static_cast<std::size_t>(XLENGTH(x)), threads);
}

// [[Rcpp::export(.sm_openmp_procs)]]
int sm_openmp_procs() {
  return smkov::openmp_procs();
}

// [[Rcpp::export(.sm_openmp_threads)]]
int sm_openmp_threads() {
  return smkov::openmp_threads();
}
