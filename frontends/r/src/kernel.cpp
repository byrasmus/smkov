// R binding of the solver (smkov/solver.h).
//
// Reads the answers R gives to a batch's requests (R/solve.R) into a
// smkov::ModelSpec that points into the R vectors themselves, keeps those
// vectors alive next to the solver, and turns smkov::error into R errors and
// R's interrupt check into the solver's interrupt callback. Every numerical
// step lives in the shared engine.

#include <Rcpp.h>
#include <smkov/cpu/solver.h>
#include <smkov/gpu/gpu.h>
#include <smkov/solve/answer.h>
#include <smkov/solve/batch.h>
#include <smkov/solve/prepared_plan.h>
#include <smkov/solve/row_groups.h>
#include <smkov/table/tabulate.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../inst/include/smkov_plugin.h"
#include "owned_external_pointer.h"
#include "r_batch_inputs.h"
#include "r_errors.h"
#include "r_grid_inputs.h"
#include "r_ir_input.h"
#include "r_solver_outputs.h"
#include "r_table_probe.h"

using namespace Rcpp;

namespace {

// The engine and the R vectors it reads; the solver is destroyed first.
struct RSolver {
  List keep;
  List rec_keep;
  smkov::runtime::RowGroupStore row_groups;  // before the solver, which reads it
  std::unique_ptr<smkov::Solver> solver;
};

smkov::Solver& solver_of(SEXP ptr) {
  XPtr<RSolver> p(ptr);
  if (p.get() == nullptr || !p->solver)
    stop("internal: solver handle is not valid");
  return *p->solver;
}

// The answers are read with R's C API rather than Rcpp proxies: a batch has
// dozens of factors, and a named Rcpp lookup or a growing Rcpp List costs
// more than the rest of the solver's set-up. The vectors are kept alive by
// the answer lists themselves (kept next to the solver); only a vector that
// had to be converted to double is kept on its own.
struct Keep {
  List converted;
  // The IR graph of each compiled row of the solve, by function and parameter pointer.
  smkov::gpu::IrRegistry rows;
  std::map<SEXP, smkov::ir::Graph> graphs;  // converted once per solve
};

SEXP element(SEXP list, const char* name) {
  if (TYPEOF(list) != VECSXP)
    stop("internal: an answer is not a list");
  SEXP names = Rf_getAttrib(list, R_NamesSymbol);
  if (Rf_isNull(names))
    return R_NilValue;
  for (R_xlen_t i = 0, n = Rf_xlength(list); i < n; ++i) {
    if (std::strcmp(CHAR(STRING_ELT(names, i)), name) == 0)
      return VECTOR_ELT(list, i);
  }
  return R_NilValue;
}

// A single number as Rcpp's as<long>() and as<int>() read it.
double scalar(SEXP x, const char* name) {
  if (Rf_xlength(x) != 1)
    stop("internal: answer field '%s' is not a single value", name);
  switch (TYPEOF(x)) {
    case REALSXP:
      return REAL(x)[0];
    case INTSXP:
      return INTEGER(x)[0];
    case LGLSXP:
      return LOGICAL(x)[0];
    default:
      stop("internal: answer field '%s' is not a number", name);
  }
}

long long_of(SEXP list, const char* name) {
  return static_cast<long>(scalar(element(list, name), name));
}
int int_of(SEXP list, const char* name) {
  return static_cast<int>(scalar(element(list, name), name));
}

// The values of a numeric vector, converted to double when they are not.
const double* doubles(SEXP v, std::size_t& len, Keep& keep) {
  if (TYPEOF(v) != REALSXP) {
    NumericVector converted(v);
    keep.converted.push_back(converted);
    v = converted;
  }
  len = static_cast<std::size_t>(Rf_xlength(v));
  return REAL(v);
}

smkov::ArraySpec array_spec(SEXP c, Keep& keep) {
  smkov::ArraySpec out;
  out.v = doubles(element(c, "v"), out.len, keep);
  out.sb = long_of(c, "sb");
  out.sn = long_of(c, "sn");
  out.sk = long_of(c, "sk");
  return out;
}

// Records the IR graph that `row` was compiled from (native$ir of a factor, see
// native_factor() in R/native_stage.R), so that rows several functions share are evaluated together.
void register_row_ir(const smkov::FactorSpec& row, SEXP ir, Keep& keep) {
  const SEXP graph = element(ir, "graph");
  auto known = keep.graphs.find(graph);
  if (known == keep.graphs.end()) {
    known = keep.graphs.emplace(graph, smkov_r::ir_graph_from_r(List(graph))).first;
  }
  smkov::gpu::GpuIrBinding binding;
  binding.graph = known->second;
  binding.out = int_of(ir, "out") - 1;
  const SEXP stage = element(ir, "stage");
  if (!Rf_isNull(stage))
    binding.stage = smkov_r::ir_stage_from_r(List(stage));
  const CharacterVector data(element(ir, "data"));
  const CharacterVector names(element(ir, "par_names"));
  const IntegerVector offsets(element(ir, "par_offsets"));
  const SEXP lengths_sexp = element(ir, "par_lengths");
  if (binding.out < 0 || binding.out >= binding.graph.size() || names.size() != offsets.size())
    stop("internal: a compiled factor's IR does not match its graph");
  for (R_xlen_t i = 0; i < data.size(); ++i)
    binding.data_col[std::string(data[i])] = static_cast<int>(i);
  for (R_xlen_t i = 0; i < names.size(); ++i)
    binding.par_off[std::string(names[i])] = offsets[i];
  if (!Rf_isNull(lengths_sexp)) {
    const IntegerVector lengths(lengths_sexp);
    if (lengths.size() == names.size()) {
      for (R_xlen_t i = 0; i < names.size(); ++i)
        binding.par_len_map[std::string(names[i])] = lengths[i];
    }
  }
  keep.rows.register_fn(row.fn, std::move(binding), row.par);
}

smkov::FactorSpec factor_spec(SEXP f, Keep& keep) {
  smkov::FactorSpec out;
  out.sb = long_of(f, "sb");
  out.sn = long_of(f, "sn");
  out.sk = long_of(f, "sk");
  out.dyn = int_of(f, "dyn");
  SEXP nat = element(f, "native");
  if (!Rf_isNull(nat)) {
    SEXP ptr = element(nat, "ptr");
    if (TYPEOF(ptr) != EXTPTRSXP)
      stop("internal: a compiled factor has no function pointer");
    out.fn = smkov::sm_from_dl_func<smkov::sm_row_fn>(R_ExternalPtrAddrFn(ptr));
    if (out.fn == nullptr)
      stop("compiled function pointer is no longer valid; rebuild with sm_cpp()");
    out.t = array_spec(element(nat, "t"), keep);
    out.d = array_spec(element(nat, "d"), keep);
    out.x = doubles(element(nat, "x"), out.x_len, keep);
    out.nx = long_of(nat, "nx");
    out.par = doubles(element(nat, "par"), out.par_len, keep);
    out.cache = Rf_isNull(element(f, "cache")) ? -1 : int_of(f, "cache");
    out.slot = Rf_isNull(element(f, "slot")) ? -1 : int_of(f, "slot");
    const SEXP ir = element(nat, "ir");
    if (!Rf_isNull(ir))
      register_row_ir(out, ir, keep);
    return out;
  }
  if (out.dyn < 0)
    out.v = doubles(element(f, "v"), out.len, keep);
  return out;
}

void check_interrupt() {
  Rcpp::checkUserInterrupt();
}

}  // namespace

// [[Rcpp::export(.sm_run)]]
void sm_run(SEXP ptr, int n_from, int n_to, List dyn, int threads) {
  smkov::Solver& s = solver_of(ptr);
  std::vector<const double*> p(dyn.size());
  std::vector<std::size_t> len(dyn.size());
  // A converted vector lives as long as its NumericVector.
  std::vector<NumericVector> keep;
  keep.reserve(dyn.size());
  for (R_xlen_t i = 0; i < dyn.size(); ++i) {
    keep.emplace_back(dyn[i]);
    const NumericVector& v = keep.back();
    p[i] = REAL(v);
    len[i] = static_cast<std::size_t>(v.size());
  }
  SM_R_ERRORS(smkov::run_steps(s, n_from, n_to, p.data(), len.data(), static_cast<int>(dyn.size()),
                               threads, check_interrupt);)
}

// Solve every individual of the batch over the whole horizon (see
// smkov::solve_whole). `kernel` is NULL for the generic kernel, or a list of
// the external pointers `solve`, `work` and `check` of a kernel that
// implements the kernel interface for this model's structure (optionally
// `counter_offset` and `lanes`), and `group`: TRUE lets the engine hand
// individuals who share everything that drives the states to the kernel as
// groups (R/kernel_cache.R sets it from smkov.reuse). Returns the wall time
// of the solve in seconds, which the R side uses to choose the thread count
// for groups (thread_choice() in R/utils.R).
namespace {

smkov::gpu::SolveReport& last_gpu_report() {
  static smkov::gpu::SolveReport rep;
  return rep;
}

bool r_option_bool(const char* name, bool def) {
  SEXP v = Rf_GetOption1(Rf_install(name));
  if (Rf_isNull(v) || TYPEOF(v) != LGLSXP || Rf_xlength(v) != 1 || LOGICAL(v)[0] == NA_LOGICAL)
    return def;
  return LOGICAL(v)[0] == TRUE;
}

int r_option_int(const char* name, int default_value, int minimum) {
  SEXP setting = Rf_GetOption1(Rf_install(name));
  if (Rf_isNull(setting)) {
    return default_value;
  }
  constexpr int kMaximum = std::numeric_limits<int>::max();
  double value = NA_REAL;
  if (Rf_xlength(setting) == 1 && (TYPEOF(setting) == INTSXP || TYPEOF(setting) == REALSXP)) {
    value = Rf_asReal(setting);
  }
  if (!std::isfinite(value) || value < minimum || value > kMaximum || std::trunc(value) != value) {
    stop("Set options(%s = n) with a whole number from %d to %d.", name, minimum, kMaximum);
  }
  return static_cast<int>(value);
}

smkov::gpu::SimulatedFailure gpu_failure_option() {
  using smkov::gpu::SimulatedFailure;
  SEXP setting = Rf_GetOption1(Rf_install("smkov.gpu_simulate_failure"));
  if (Rf_isNull(setting) || Rf_xlength(setting) != 1) {
    return SimulatedFailure::None;
  }
  if (TYPEOF(setting) == LGLSXP && LOGICAL(setting)[0] == TRUE) {
    return SimulatedFailure::ExecutionError;
  }
  if (TYPEOF(setting) != STRSXP || STRING_ELT(setting, 0) == NA_STRING) {
    return SimulatedFailure::None;
  }
  return smkov::gpu::parse_simulated_failure(CHAR(STRING_ELT(setting, 0)));
}

smkov::gpu::SolveOptions read_gpu_options(int threads, bool has_counters, SEXP dev_arg) {
  using namespace smkov::gpu;
  SolveOptions opt;
  opt.cpu_threads = threads > 0 ? threads : 0;

  SEXP dev = Rf_isNull(dev_arg) ? Rf_GetOption1(Rf_install("smkov.device")) : dev_arg;
  if (!Rf_isNull(dev) &&
      (TYPEOF(dev) != STRSXP || Rf_xlength(dev) != 1 || STRING_ELT(dev, 0) == NA_STRING)) {
    stop(
        "Option `smkov.device` must be one of \"auto\", \"cpu\", \"gpu\", \"gpu:1d\", \"gpu:2d\", "
        "or \"gpu:cohort\".");
  }
  const std::string mode = Rf_isNull(dev) ? "auto" : CHAR(STRING_ELT(dev, 0));
  if (!parse_device_mode(mode, opt, has_counters)) {
    stop(
        "Unknown option `smkov.device` '%s'; use \"auto\", \"cpu\", \"gpu\", \"gpu:1d\", "
        "\"gpu:2d\", or \"gpu:cohort\".",
        mode.c_str());
  }
  SEXP prec_opt = Rf_GetOption1(Rf_install("smkov.gpu_precision"));
  if (!Rf_isNull(prec_opt)) {
    if (TYPEOF(prec_opt) != STRSXP || Rf_xlength(prec_opt) != 1 ||
        STRING_ELT(prec_opt, 0) == NA_STRING) {
      stop("Option `smkov.gpu_precision` must be \"float64\", \"mixed\", or \"float32\".");
    }
    // A misspelled precision is an error on the CPU too, where it has no other effect.
    Precision precision = opt.precision;
    const std::string pstr = CHAR(STRING_ELT(prec_opt, 0));
    if (!parse_precision(pstr, precision)) {
      stop(
          "Unknown option `smkov.gpu_precision` '%s'; use \"float64\", \"mixed\", or "
          "\"float32\".",
          pstr.c_str());
    }
    if (opt.preference != DevicePreference::Cpu)
      opt.precision = precision;
  }
  if (opt.preference != DevicePreference::Cpu) {
    opt.device_index = r_option_int("smkov.gpu_device", -1, -1);
    opt.max_chunk_B = r_option_int("smkov.gpu_max_chunk", 0, 0);
    opt.allow_cpu_fallback = r_option_bool("smkov.gpu_fallback", true);
    opt.simulate_unavailable = r_option_bool("smkov.gpu_simulate_unavailable", false);
    opt.sim_failure = gpu_failure_option();
  }
  return opt;
}

double run_whole_solver(smkov::Solver& s, int threads, SEXP kernel, SEXP device) {
  smkov::KernelEntry entry;
  bool has_counters = false;
  if (!Rf_isNull(kernel)) {
    List k(kernel);
    auto fn = [&k](const char* name) {
      SEXP p = k[name];
      DL_FUNC f = TYPEOF(p) == EXTPTRSXP ? R_ExternalPtrAddrFn(p) : nullptr;
      if (f == nullptr)
        stop("internal: kernel entry point `%s` is not valid", name);
      return f;
    };
    entry.solve = smkov::sm_from_dl_func<sm_kernel_solve_fn>(fn("solve"));
    entry.work = smkov::sm_from_dl_func<sm_kernel_work_fn>(fn("work"));
    entry.check = smkov::sm_from_dl_func<sm_kernel_check_fn>(fn("check"));
    if (k.containsElementNamed("counter_offset")) {
      entry.counter_offset = smkov::sm_from_dl_func<sm_kernel_work_fn>(fn("counter_offset"));
      has_counters = true;
    }
    entry.group = k.containsElementNamed("group") && Rf_asLogical(k["group"]) == TRUE;
    if (k.containsElementNamed("lanes") && TYPEOF(SEXP(k["lanes"])) == EXTPTRSXP) {
      entry.lanes = smkov::sm_from_dl_func<sm_kernel_lanes_fn>(fn("lanes"));
    }
  }
  has_counters = has_counters || r_option_bool("smkov.kernel_counters", false);

  const smkov::gpu::SolveOptions opt = read_gpu_options(threads, has_counters, device);
  const smkov::KernelEntry* kptr = Rf_isNull(kernel) ? nullptr : &entry;
  smkov::gpu::SolveReport& rep = last_gpu_report();
  rep = smkov::gpu::SolveReport();
  const auto run_cpu = [&](int budget) {
    return smkov::solve_whole(s, budget, kptr, check_interrupt) * 1e3;
  };
  SM_R_ERRORS(rep = smkov::gpu::execute_whole(s, opt, run_cpu, check_interrupt);)
  return rep.total_ms * 1e-3;
}

}  // namespace

// [[Rcpp::export(.sm_run_whole)]]
double sm_run_whole(SEXP ptr, int threads, SEXP kernel, SEXP device = R_NilValue) {
  return run_whole_solver(solver_of(ptr), threads, kernel, device);
}

// Detected OpenCL GPU devices and hardware properties (zero GPU SDK; empty when no
// OpenCL runtime is installed).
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
    if (!d.is_gpu()) {
      continue;
    }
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

// Host CPU SIMD instruction set label.
// [[Rcpp::export(.sm_cpu_isa, rng = false)]]
std::string sm_cpu_isa() {
  return std::string(smkov::gpu::cpu_isa_label());
}

// Minimal strict IEEE-754 FP64 OpenCL compile + run probe on one device.
// [[Rcpp::export(.sm_gpu_probe_device, rng = false)]]
List sm_gpu_probe_device(int index) {
  std::string reason;
  const bool ok = smkov::gpu::global_runner().probe_device(index, reason);
  return List::create(_["ok"] = ok, _["reason"] = reason);
}

// Mark a GPU driver fingerprint blocked (e.g. after a failed subprocess probe).
// [[Rcpp::export(.sm_gpu_block_device, rng = false)]]
void sm_gpu_block_device(std::string fingerprint, std::string reason) {
  smkov::gpu::global_runner().mark_device_blocked(fingerprint, reason);
}

// Restore all OpenCL devices to their unblocked state (for tests).
// [[Rcpp::export(.sm_gpu_clear_blocked, rng = false)]]
void sm_gpu_clear_blocked() {
  smkov::gpu::global_runner().clear_blocked_devices();
}

// Configure the on-disk OpenCL binary cache directory (empty string disables).
// [[Rcpp::export(.sm_gpu_set_cache_dir, rng = false)]]
void sm_gpu_set_cache_dir(std::string dir) {
  smkov::gpu::global_runner().set_binary_cache_dir(dir);
}

// Drop in-RAM compiled OpenCL programs (for tests verifying binary disk cache).
// [[Rcpp::export(.sm_gpu_clear_programs, rng = false)]]
void sm_gpu_clear_programs() {
  smkov::gpu::global_runner().clear_program_cache();
}

// Changes that warrant a persistent calibration snapshot.
// [[Rcpp::export(.sm_gpu_cache_revision, rng = false)]]
double sm_gpu_cache_revision() {
  return static_cast<double>(smkov::gpu::global_plan_cache().revision());
}

// Load persisted device calibrations directly into the core plan cache.
// [[Rcpp::export(.sm_gpu_cache_load, rng = false)]]
double sm_gpu_cache_load(const std::string& path, const std::string& machine) {
  return static_cast<double>(smkov::gpu::load_plan_cache_file(path, machine));
}

// Persist the core plan cache directly to disk; returns the saved revision,
// or -1 if nothing was written.
// [[Rcpp::export(.sm_gpu_cache_save, rng = false)]]
double sm_gpu_cache_save(const std::string& path, const std::string& machine) {
  std::uint64_t saved_revision = 0;
  if (!smkov::gpu::save_plan_cache_file(path, machine, saved_revision)) {
    return -1.0;
  }
  return static_cast<double>(saved_revision);
}

// Execution report of the most recent whole-horizon solve (.sm_run_whole()).
// [[Rcpp::export(.sm_gpu_last_report, rng = false)]]
List sm_gpu_last_report() {
  const auto& r = last_gpu_report();
  return List::create(
      _["mode"] = smkov::gpu::launch_mode_label(r.executed_mode),
      _["precision"] = smkov::gpu::precision_label(r.precision), _["device"] = r.device_name,
      _["plan_reason"] = r.plan_reason, _["fell_back"] = r.fell_back_to_cpu,
      _["fallback_reason"] = r.fallback_reason, _["chunks"] = r.chunks,
      _["row_groups"] = r.row_groups, _["local_size"] = static_cast<int>(r.local_size),
      _["compile_ms"] = r.compile_ms, _["h2d_ms"] = r.h2d_ms, _["kernel_ms"] = r.kernel_ms,
      _["d2h_ms"] = r.d2h_ms, _["total_ms"] = r.total_ms);
}

// Clear the GPU/CPU runtime calibration cache.
// [[Rcpp::export(.sm_gpu_reset_cache, rng = false)]]
void sm_gpu_reset_cache() {
  smkov::gpu::global_plan_cache().clear();
}

// Fast O(1) check whether an IEEE-754 float64 GPU is visible to the runtime.
// [[Rcpp::export(.sm_gpu_has_fp64, rng = false)]]
bool sm_gpu_has_fp64() {
  return smkov::gpu::global_runner().has_fp64_gpu();
}

// Register a traced IR graph for a compiled sm_row_fn pointer so the GPU
// backend can inline 3-axis R functions directly as OpenCL C. When `par_key`
// is provided (shared stateless evaluators such as ir_row_eval), registration
// is keyed by (fn, REAL(par_key)) so multiple functions never collide.
// [[Rcpp::export(.sm_gpu_register_ir, rng = false)]]
void sm_gpu_register_ir(SEXP fn_ptr, List graph, int out, CharacterVector data_cols,
                        CharacterVector par_names, IntegerVector par_offsets, int par_len,
                        SEXP par_key = R_NilValue, SEXP stage = R_NilValue,
                        SEXP par_lengths = R_NilValue) {
  if (TYPEOF(fn_ptr) != EXTPTRSXP)
    return;
  auto fn = smkov::sm_from_dl_func<smkov::sm_row_fn>(R_ExternalPtrAddrFn(fn_ptr));
  if (fn == nullptr)
    return;
  if (out < 1 || out > Rf_xlength(graph["op"]) || par_names.size() != par_offsets.size())
    return;

  smkov::gpu::GpuIrBinding bind;
  bind.graph = smkov_r::ir_graph_from_r(graph);
  bind.out = out - 1;
  for (R_xlen_t i = 0; i < data_cols.size(); ++i) {
    bind.data_col[std::string(data_cols[i])] = static_cast<int>(i);
  }
  for (R_xlen_t i = 0; i < par_names.size(); ++i) {
    bind.par_off[std::string(par_names[i])] = par_offsets[i];
  }
  if (!Rf_isNull(par_lengths)) {
    const IntegerVector lens(par_lengths);
    if (lens.size() == par_names.size()) {
      for (R_xlen_t i = 0; i < par_names.size(); ++i) {
        bind.par_len_map[std::string(par_names[i])] = lens[i];
      }
    }
  }
  bind.par_len = par_len > 0 ? static_cast<std::size_t>(par_len) : 0;
  if (!Rf_isNull(stage)) {
    const List config(stage);
    bind.stage = smkov_r::ir_stage_from_r(config);
    bind.par_head_base = as<int>(config["par_head_base"]);
  }
  const double* par_ptr =
      (!Rf_isNull(par_key) && TYPEOF(par_key) == REALSXP) ? REAL(par_key) : nullptr;
  smkov::gpu::global_ir_registry().register_fn(fn, std::move(bind), par_ptr);
}

// Register a host-specialized XGBoost row function pointer so the OpenCL GPU
// backend recognizes its packed forest parameter block.
// [[Rcpp::export(.sm_gpu_register_xgboost, rng = false)]]
void sm_gpu_register_xgboost(SEXP fn_ptr) {
  if (TYPEOF(fn_ptr) != EXTPTRSXP)
    return;
  auto fn = smkov::sm_from_dl_func<smkov::sm_row_fn>(R_ExternalPtrAddrFn(fn_ptr));
  smkov::gpu::register_xgboost_fn(fn);
}

// [[Rcpp::export(.sm_kernel_counts)]]
SEXP sm_kernel_counts(SEXP ptr) {
  using namespace smkov::scheme;
  const smkov::Solver& s = solver_of(ptr);
  if (s.kernel_counts.empty())
    return R_NilValue;
  auto points = s.kernel_counts.cbegin();
  const auto state_count = [&](KernelStateCounter field) {
    const auto start = points + static_cast<std::size_t>(field) * s.S;
    return NumericVector(start, start + s.S);
  };
  const auto calls = points + kStateCounterCount * static_cast<std::size_t>(s.S);
  const auto inputs = calls + s.io.n_factors;
  return List::create(_["point_updates"] = state_count(kPointUpdates),
                      _["density_cells"] = state_count(kDensityCells),
                      _["density_output_cells"] = state_count(kDensityOutputCells),
                      _["density_flux_reads"] = state_count(kDensityFluxReads),
                      _["density_payment_reads"] = state_count(kDensityPaymentReads),
                      _["density_advance_reads"] = state_count(kDensityAdvanceReads),
                      _["density_writes"] = state_count(kDensityWrites),
                      _["density_repeat_reads"] = state_count(kDensityRepeatReads),
                      _["density_repeat_writes"] = state_count(kDensityRepeatWrites),
                      _["density_first_read_step"] = state_count(kDensityFirstReadStep),
                      _["density_first_read_cell"] = state_count(kDensityFirstReadCell),
                      _["density_first_write_step"] = state_count(kDensityFirstWriteStep),
                      _["density_first_write_cell"] = state_count(kDensityFirstWriteCell),
                      _["native_calls"] = NumericVector(calls, inputs),
                      _["native_points"] = NumericVector(inputs, s.kernel_counts.cend()));
}

// How many individuals who share nothing a generated kernel solves per call
// (its sm_kernel_lanes_fn; 1 without one). For tests: the form a kernel uses.
// [[Rcpp::export(.sm_kernel_lanes)]]
int sm_kernel_lanes(SEXP kernel) {
  if (Rf_isNull(kernel))
    return 1;
  List k(kernel);
  if (!k.containsElementNamed("lanes"))
    return 1;
  SEXP p = k["lanes"];
  DL_FUNC f = TYPEOF(p) == EXTPTRSXP ? R_ExternalPtrAddrFn(p) : nullptr;
  if (f == nullptr)
    return 1;
  return smkov::sm_from_dl_func<sm_kernel_lanes_fn>(f)();
}

// Do the individuals of this batch share everything that drives the states, so
// that a compiled kernel may solve them as groups? Run-time data, never part
// of the structure.
// [[Rcpp::export(.sm_shared_states)]]
bool sm_shared_states(SEXP ptr) {
  const smkov::Solver& s = solver_of(ptr);
  if (!s.whole)
    stop("internal: solver is not in whole-horizon mode");
  return s.shared_states;
}

// The model structure of a whole-horizon solver, the key of a generated kernel
// (sm_kernel_io::structure).
// [[Rcpp::export(.sm_structure)]]
std::string sm_structure(SEXP ptr) {
  const smkov::Solver& s = solver_of(ptr);
  if (!s.whole)
    stop("internal: solver is not in whole-horizon mode");
  return s.structure;
}

// Recorded probabilities of a whole-horizon solve as a (time, individual,
// state[, cell]) array. `type` is a smkov::plan::Record. Moves ownership of
// the pre-allocated R vector directly (zero copy) and attaches dimnames when
// given.
// [[Rcpp::export(.sm_records)]]
SEXP sm_records(SEXP ptr, int type, SEXP tnames = R_NilValue, SEXP states = R_NilValue) {
  XPtr<RSolver> p(ptr);
  if (p.get() == nullptr || !p->solver)
    stop("internal: solver handle is not valid");
  smkov::Solver& s = *p->solver;
  if (type < 0 || type >= smkov::plan::kRecordCount || !s.whole || !(s.rec_mask & (1 << type))) {
    stop("internal: probability output was not recorded");
  }
  RObject out = p->rec_keep[type];
  if (out.isNULL()) {
    SM_R_ERRORS(out = smkov_r::copied_record(s, type);)
  } else {
    p->rec_keep[type] = R_NilValue;
    s.rec_ptr[type] = nullptr;
  }
  smkov_r::set_record_dimnames(out, type, tnames, states);
  return out;
}

// Streamed cashflows of a whole-horizon solve: one (interval x individual)
// matrix per leaf, named by `rows` (smkov_r::stream_matrices()).
// [[Rcpp::export(.sm_streams)]]
List sm_streams(SEXP ptr, CharacterVector rows, int threads) {
  const smkov::Solver& s = solver_of(ptr);
  if (!s.whole)
    stop("internal: solver is not in whole-horizon mode");
  if (threads < 1)
    stop("internal: thread count must be positive");
  if (rows.size() != s.R)
    stop("internal: one name per recording interval expected");
  std::vector<double*> values;
  const List out = smkov_r::stream_matrices(s.n_stream, s.R, s.B, rows, values);
  SM_R_ERRORS(smkov::stream_all(s, values.data(), threads);)
  return out;
}

// Whether every element of a double vector is finite (no NA, NaN or +-Inf),
// scanned by up to `threads` workers. Other types count as finite: only
// solver outputs, which are doubles, are checked.
// [[Rcpp::export(.sm_all_finite, rng = false)]]
bool sm_all_finite(SEXP x, int threads) {
  if (threads < 1)
    stop("internal: thread count must be positive");
  if (TYPEOF(x) != REALSXP)
    return true;
  // Read-only access: REAL() on an ALTREP wrapper (what dimnames<- makes of a
  // shared array) would first copy the whole vector to make it writable.
  return smkov::all_finite(REAL_RO(x), static_cast<std::size_t>(XLENGTH(x)), threads);
}

// The current probabilities of a step-major solve, as a B x S matrix or a
// B x S x Kr density array. `type` is a smkov::plan::Record.
// [[Rcpp::export(.sm_probability)]]
NumericVector sm_probability(SEXP ptr, int type) {
  const smkov::Solver& s = solver_of(ptr);
  if (s.whole)
    stop("internal: use the recorded probabilities in whole-horizon mode");
  if (type == smkov::plan::RECORD_DENSITY) {
    std::size_t len = 0;
    const std::size_t max_len = static_cast<std::size_t>(R_XLEN_T_MAX);
    SM_R_ERRORS({
      len = smkov::detail::checked_size_product(static_cast<std::size_t>(s.B),
                                                static_cast<std::size_t>(s.S), max_len,
                                                "internal: density output dimensions overflow");
      len = smkov::detail::checked_size_product(len, static_cast<std::size_t>(s.Kr), max_len,
                                                "internal: density output dimensions overflow");
    })
    NumericVector out(static_cast<R_xlen_t>(len));
    smkov::probability(s, type, out.begin());
    out.attr("dim") = IntegerVector::create(s.B, s.S, s.Kr);
    return out;
  }
  NumericMatrix out(s.B, s.S);
  smkov::probability(s, type, out.begin());
  return out;
}

// [[Rcpp::export(.sm_take_cashflows)]]
List sm_take_cashflows(SEXP ptr, bool reset_stream) {
  smkov::Solver& s = solver_of(ptr);
  const int n_st = s.whole ? 0 : s.n_stream;
  SEXP st = PROTECT(Rf_allocMatrix(REALSXP, s.B, n_st));
  SEXP te = PROTECT(Rf_allocMatrix(REALSXP, s.B, s.n_terminal));
  smkov::cashflows(s, REAL(st), REAL(te), reset_stream);
  List out = List::create(_["stream"] = st, _["terminal"] = te);
  UNPROTECT(2);
  return out;
}

// [[Rcpp::export(.sm_openmp_procs)]]
int sm_openmp_procs() {
  return smkov::openmp_procs();
}

// [[Rcpp::export(.sm_openmp_threads)]]
int sm_openmp_threads() {
  return smkov::openmp_threads();
}

// Whether a kernel generated for a model with `states` states compiles each
// state's part of a pass as a function of its own (smkov::fused_outlined()).
// [[Rcpp::export(.sm_fused_outlined)]]
bool sm_fused_outlined(int states) {
  return smkov::fused_outlined(states);
}

// ---- batches (smkov/batch.h) ------------------------------------------------

namespace {

// The grid of R/solve.R (.sm_grid()) as the engine's type.
smkov::plan::Grid grid_of(const List& g) {
  smkov::plan::Grid out;
  out.N = as<int>(g["N"]);
  out.Kr = as<int>(g["Kr"]);
  out.Wt = as<int>(g["Wt"]);
  out.record_every = as<int>(g["record_every"]);
  out.h = as<double>(g["h"]);
  out.has_tail = as<bool>(g["has_tail"]);
  out.probability = smkov_r::limit_from_r(g["P"]);
  out.intensity = smkov_r::limit_from_r(g["Lint"]);
  out.payment = smkov_r::limit_from_r(g["Lpay"]);
  out.t_left = as<std::vector<double>>(g["t_left"]);
  out.t_mid = as<std::vector<double>>(g["t_mid"]);
  out.d_mid_haz = as<std::vector<double>>(g["d_mid_haz"]);
  out.d_mid_pay = as<std::vector<double>>(g["d_mid_pay"]);
  out.d_left_pay = as<std::vector<double>>(g["d_left_pay"]);
  out.d_inflow = as<double>(g["d_inflow"]);
  return out;
}

// The coordinate as R/evaluate.R's coord(): list(dims, v, key, inv, share).
SEXP coord_list(const smkov::batch::Coordinate& c) {
  if (!c.present)
    return R_NilValue;
  const char* fields[] = {"dims", "v", "key", "inv", "share", ""};
  SEXP out = PROTECT(Rf_mkNamed(VECSXP, fields));
  SEXP dims = PROTECT(Rf_allocVector(STRSXP, static_cast<R_xlen_t>(c.dims.size())));
  for (std::size_t i = 0; i < c.dims.size(); ++i)
    SET_STRING_ELT(dims, static_cast<R_xlen_t>(i), Rf_mkChar(c.dims[i].c_str()));
  SEXP v = PROTECT(Rf_allocVector(REALSXP, static_cast<R_xlen_t>(c.v.size())));
  if (!c.v.empty())
    std::memcpy(REAL(v), c.v.data(), c.v.size() * sizeof(double));
  SET_VECTOR_ELT(out, 0, dims);
  SET_VECTOR_ELT(out, 1, v);
  SET_VECTOR_ELT(out, 2, Rf_mkString(c.key.c_str()));
  SET_VECTOR_ELT(out, 3, Rf_ScalarLogical(c.invariant ? TRUE : FALSE));
  SET_VECTOR_ELT(out, 4, c.share.empty() ? R_NilValue : Rf_mkString(c.share.c_str()));
  UNPROTECT(3);
  return out;
}

// Contexts from `from` on, as R/evaluate.R's new_context(), each with its
// signature `sig` (smkov::batch::signature(); R/evaluate.R, recipe_key()).
SEXP contexts_list(const smkov::batch::Batch& b, std::size_t from) {
  const auto& cs = b.contexts();
  const R_xlen_t n = static_cast<R_xlen_t>(cs.size() - from);
  SEXP out = PROTECT(Rf_allocVector(VECSXP, n));
  const char* cfields[] = {"id", "sizes", "t", "d", "invariant", "sig", ""};
  SEXP size_names = PROTECT(Rf_allocVector(STRSXP, 3));
  SET_STRING_ELT(size_names, 0, Rf_mkChar("b"));
  SET_STRING_ELT(size_names, 1, Rf_mkChar("n"));
  SET_STRING_ELT(size_names, 2, Rf_mkChar("k"));
  for (std::size_t i = from; i < cs.size(); ++i) {
    const auto& c = cs[i];
    SEXP item = PROTECT(Rf_mkNamed(VECSXP, cfields));
    SEXP sizes = PROTECT(Rf_allocVector(INTSXP, 3));
    INTEGER(sizes)[0] = c.nb;
    INTEGER(sizes)[1] = c.nn;
    INTEGER(sizes)[2] = c.nk;
    Rf_setAttrib(sizes, R_NamesSymbol, size_names);
    SET_VECTOR_ELT(item, 0, Rf_mkString(c.id.c_str()));
    SET_VECTOR_ELT(item, 1, sizes);
    SET_VECTOR_ELT(item, 2, coord_list(c.t));
    SET_VECTOR_ELT(item, 3, coord_list(c.d));
    SET_VECTOR_ELT(item, 4, Rf_ScalarLogical(FALSE));
    const std::string sig = smkov::batch::signature(c);
    SET_VECTOR_ELT(item, 5, Rf_mkString(sig.c_str()));
    SET_VECTOR_ELT(out, static_cast<R_xlen_t>(i - from), item);
    UNPROTECT(2);
  }
  UNPROTECT(2);
  return out;
}

// Requests as columns (zero-based owner, index and context).
SEXP requests_list(const std::vector<smkov::batch::Request>& rs) {
  const R_xlen_t n = static_cast<R_xlen_t>(rs.size());
  const char* fields[] = {"slot", "owner", "index", "context", "dynamic", ""};
  SEXP out = PROTECT(Rf_mkNamed(VECSXP, fields));
  SEXP slot = PROTECT(Rf_allocVector(INTSXP, n));
  SEXP owner = PROTECT(Rf_allocVector(INTSXP, n));
  SEXP index = PROTECT(Rf_allocVector(INTSXP, n));
  SEXP context = PROTECT(Rf_allocVector(INTSXP, n));
  SEXP dynamic = PROTECT(Rf_allocVector(INTSXP, n));
  int* p_slot = INTEGER(slot);
  int* p_owner = INTEGER(owner);
  int* p_index = INTEGER(index);
  int* p_context = INTEGER(context);
  int* p_dynamic = INTEGER(dynamic);
  for (std::size_t i = 0; i < rs.size(); ++i) {
    p_slot[i] = rs[i].slot;
    p_owner[i] = rs[i].owner;
    p_index[i] = rs[i].index;
    p_context[i] = rs[i].context;
    p_dynamic[i] = rs[i].dynamic;
  }
  SET_VECTOR_ELT(out, 0, slot);
  SET_VECTOR_ELT(out, 1, owner);
  SET_VECTOR_ELT(out, 2, index);
  SET_VECTOR_ELT(out, 3, context);
  SET_VECTOR_ELT(out, 4, dynamic);
  UNPROTECT(6);
  return out;
}

smkov::batch::Batch& batch_of(SEXP ptr) {
  XPtr<smkov::batch::Batch> p(ptr);
  if (p.get() == nullptr)
    stop("internal: batch handle is not valid");
  return *p;
}

}  // namespace

// A batch of B individuals (smkov::batch::Batch): `model` holds states
// (has_point, incoming, exit_target), tasks (kind, state, exit, input), atts
// (task, event, weighted) and views (weighted, terminal, sources), zero-based;
// `masses` and `durations` the initial values per state. Returns list(ptr,
// contexts, requests, inputs).
// [[Rcpp::export(.sm_batch)]]
List sm_batch(List grid, List model, List masses, List durations, int B, bool reuse) {
  smkov::batch::Model m = smkov_r::batch_model_from_r(model);
  smkov_r::set_initial_values(m, masses, durations);
  std::unique_ptr<smkov::batch::Batch> batch;
  SM_R_ERRORS(batch = std::make_unique<smkov::batch::Batch>(grid_of(grid), std::move(m), B, reuse);)
  const auto ptr = smkov_r::owned_external_pointer(std::move(batch));
  return List::create(_["ptr"] = ptr, _["contexts"] = contexts_list(*ptr, 0),
                      _["requests"] = requests_list(ptr->state_requests()),
                      _["inputs"] = wrap(ptr->event_inputs()));
}

// Place the events (`inputs`: values per input id, in the order of
// $inputs) and plan the rest. Returns list(contexts added, requests).
// [[Rcpp::export(.sm_batch_place)]]
List sm_batch_place(SEXP ptr, IntegerVector ids, List values) {
  smkov::batch::Batch& b = batch_of(ptr);
  std::map<int, std::vector<double>> inputs;
  for (R_xlen_t i = 0; i < ids.size(); ++i)
    inputs[ids[i]] = as<std::vector<double>>(values[i]);
  const std::size_t before = b.contexts().size();
  SM_R_ERRORS(b.place_events(inputs);)
  return List::create(_["contexts"] = contexts_list(b, before),
                      _["requests"] = requests_list(b.task_requests()));
}

// ---- the engine answers a batch's requests (smkov/answer.h) -----------------

namespace {

// What a solve keeps of its answers: the bound model's graph (kept alive as
// `graph_ptr`), tables valid for every batch, the R vectors they are, and the
// answers of the batch being planned.
struct RAnswers {
  RObject graph_ptr;
  std::unique_ptr<smkov::answer::Answers> answers;
  std::vector<RObject> solve_kept;  // solve-wide (global == true) R vectors valid across batches
  std::vector<RObject> batch_kept;  // batch-scoped R vectors cleared on each new batch
  std::vector<smkov::ExprSpec> state;
  std::vector<smkov::ExprSpec> task;
  Keep keep;
  smkov_r::TableInputs inputs;       // the batch's data columns and parameters
  RObject inputs_kept;               // the R vectors they point into
  std::map<int, RObject> reference;  // each ready leaf's R function in the batch, for the checks
};

// A reference call's value. An error in the function is a disagreement.
SEXP eval_or_null(SEXP call) {
  int failed = 0;
  SEXP value = R_tryEvalSilent(call, R_GlobalEnv, &failed);
  return failed ? nullptr : value;
}

RAnswers& answers_of(SEXP ptr) {
  XPtr<RAnswers> p(ptr);
  if (p.get() == nullptr)
    stop("internal: answer handle is not valid");
  return *p;
}

// The binding's side of smkov::answer::Answers: R functions for a leaf's
// table in a context and for any other factor.
struct RHost : smkov::answer::Host {
  RAnswers& a;
  Function table_fn;
  Function factor_fn;
  Function ready_fn;
  Function reject_fn;
  int request = 0;  // the request being answered (1-based in R)
  RHost(RAnswers& a, Function t, Function f, Function r, Function j)
      : a(a), table_fn(t), factor_fn(f), ready_fn(r), reject_fn(j) {}

  bool ready(int leaf) override {
    SEXP fn = ready_fn(leaf);
    if (TYPEOF(fn) != CLOSXP)
      return false;
    a.reference[leaf] = fn;
    return true;
  }

  bool check(int leaf, const std::vector<smkov::table::IrInput>& in, const double* out,
             std::size_t len, int rows, int cols, int block_rows) override {
    auto fn = a.reference.find(leaf);
    if (fn == a.reference.end())
      return false;
    const std::vector<char> logical = logical_arguments(leaf, in.size());
    return smkov::table::check_table_blocks(
        rows, cols, block_rows, [&](std::size_t offset, const int* points, int count) {
          return smkov_r::table_agrees(fn->second, in, logical, in.size(),
                                       static_cast<std::size_t>(cols), out, len, offset, points,
                                       count, eval_or_null);
        });
  }

  // Which arguments of a leaf's table program are logical in R.
  std::vector<char> logical_arguments(int leaf, std::size_t size) const {
    using smkov::answer::Arg;
    std::vector<char> out(size, 0);
    XPtr<smkov::answer::Graph> graph(SEXP(a.graph_ptr));
    const auto index = static_cast<std::size_t>(leaf);
    if (graph.get() == nullptr || leaf < 0 || index >= graph->leaves.size()) {
      return out;
    }
    const int program = graph->leaves[index].program;
    if (program < 0 || static_cast<std::size_t>(program) >= graph->programs.size()) {
      return out;
    }
    const std::vector<Arg>& args = graph->programs[static_cast<std::size_t>(program)].args;
    const auto flag = [](const std::vector<char>& flags, int i) -> char {
      return i >= 0 && static_cast<std::size_t>(i) < flags.size() ? flags[i] : 0;
    };
    for (std::size_t j = 0; j < std::min(size, args.size()); ++j) {
      if (args[j].kind == Arg::DATA) {
        out[j] = flag(a.inputs.data_logical, args[j].index);
      } else if (args[j].kind == Arg::PARAM) {
        out[j] = flag(a.inputs.param_logical, args[j].index);
      }
    }
    return out;
  }

  void reject(int leaf, int context) override {
    reject_fn(leaf, context + 1);
  }

  bool table(int leaf, int context, const std::vector<std::string>& axes, const double*& v,
             std::size_t& len, bool global) override {
    SEXP out = table_fn(leaf, context + 1, wrap(axes), request);
    if (Rf_isNull(out))
      return false;
    if (TYPEOF(out) != REALSXP)
      stop("internal: a leaf's table must be double");
    (global ? a.solve_kept : a.batch_kept).emplace_back(out);
    v = REAL(out);
    len = static_cast<std::size_t>(Rf_xlength(out));
    return true;
  }

  smkov::FactorSpec factor(int leaf, int context, int dynamic) override {
    SEXP out = factor_fn(leaf, context + 1, dynamic, request);
    a.batch_kept.emplace_back(out);
    return factor_spec(out, a.keep);
  }
};

}  // namespace

// The bound model of a plan. Each node (1-based, as R's ir$nodes) has a kind
// (smkov::answer::Leaf::Kind, NA when it is not a factor), a number, an
// identity, whether it reads t, d and data, and whether its table is the log of
// the factor. `roots` gives each expression root's terms as the factor nodes of
// each product. `programs` gives, per node, NULL or a traced leaf's table
// program: list(code (nodes x 3: operation, operands), literals, the kind
// (smkov::answer::Arg::Kind) and zero-based index of each argument, duration:
// >= 0 when the table over durations alone may compute each distinct duration
// once). Structure only: kept with the bound model.
// [[Rcpp::export(.sm_answer_graph)]]
SEXP sm_answer_graph(IntegerVector kind, NumericVector value, NumericVector uid, LogicalVector t,
                     LogicalVector d, LogicalVector b, LogicalVector exp_, List roots,
                     List programs) {
  auto r = std::make_unique<smkov::answer::Graph>();
  smkov::answer::Graph& graph = *r;
  const R_xlen_t n = kind.size();
  graph.leaves.resize(static_cast<std::size_t>(n) + 1);
  for (R_xlen_t i = 0; i < n; ++i) {
    smkov::answer::Leaf& L = graph.leaves[static_cast<std::size_t>(i) + 1];
    L.kind = kind[i] == NA_INTEGER ? smkov::answer::Leaf::OTHER : kind[i];
    L.value = value[i];
    L.uid = static_cast<long>(uid[i]);
    L.t = t[i] == TRUE;
    L.d = d[i] == TRUE;
    L.b = b[i] == TRUE;
    L.exp = exp_[i] == TRUE;
    SEXP p = i < programs.size() ? VECTOR_ELT(programs, i) : R_NilValue;
    if (Rf_isNull(p))
      continue;
    List pl(p);
    IntegerMatrix code = pl["code"];
    if (code.ncol() != 3)
      stop("internal: invalid table program");
    smkov::answer::Program P;
    const int m = code.nrow();
    for (int r = 0; r < m; ++r) {
      P.op.push_back(code(r, 0));
      P.x.push_back(code(r, 1));
      P.y.push_back(code(r, 2));
    }
    NumericVector lit = pl["literals"];
    P.literals.assign(lit.begin(), lit.end());
    IntegerVector ak = pl["arg_kind"];
    IntegerVector ai = pl["arg_index"];
    for (R_xlen_t j = 0; j < ak.size(); ++j)
      P.args.push_back({ak[j], ai[j]});
    P.duration = as<int>(pl["duration"]);
    L.program = static_cast<int>(graph.programs.size());
    graph.programs.push_back(std::move(P));
  }
  graph.roots.resize(static_cast<std::size_t>(roots.size()) + 1);
  for (R_xlen_t i = 0; i < roots.size(); ++i) {
    SEXP terms = roots[i];
    if (Rf_isNull(terms))
      continue;
    auto& out = graph.roots[static_cast<std::size_t>(i) + 1];
    for (R_xlen_t j = 0; j < Rf_xlength(terms); ++j) {
      IntegerVector f(VECTOR_ELT(terms, j));
      out.emplace_back(f.begin(), f.end());
    }
  }
  return smkov_r::owned_external_pointer(std::move(r));
}

// The answers of one solve on graph `graph` (.sm_answer_graph()).
// [[Rcpp::export(.sm_answers)]]
SEXP sm_answers(SEXP graph) {
  XPtr<smkov::answer::Graph> g(graph);
  if (g.get() == nullptr)
    stop("internal: answer graph is not valid");
  auto r = std::make_unique<RAnswers>();
  r->graph_ptr = graph;
  r->answers = std::make_unique<smkov::answer::Answers>(*g);
  return smkov_r::owned_external_pointer(std::move(r));
}

// A batch's inputs to the table programs (smkov::answer::Inputs): `data`
// holds each data column (NULL when it is not a plain double vector),
// `params` each parameter (NULL when it is not one double); `block` points
// between checks of a table against its R function; `engine` FALSE leaves
// every table to R (its report and counters).
// [[Rcpp::export(.sm_answer_inputs)]]
void sm_answer_inputs(SEXP answers, List data, List params, int block, bool engine,
                      int threads = 1) {
  RAnswers& a = answers_of(answers);
  a.inputs.bind(data, params);
  smkov::answer::Inputs& in = a.inputs.engine;
  in.block = block < 1 ? 1 : block;
  in.engine = engine;
  in.threads = threads < 1 ? 1 : threads;
  a.inputs_kept = List::create(data, params);
}

// Answer the batch's state requests ("state") or its task requests ("task",
// after the events are placed): `roots` gives the expression root of every
// place a request can name (smkov_r::roots_from_r()); `table`, `factor`, `ready`
// and `reject` are the R side of smkov::answer::Host. The batch's inputs
// are given first (sm_answer_inputs()).
// [[Rcpp::export(.sm_answer)]]
void sm_answer(SEXP ptr, SEXP answers, std::string which, List roots, Function table,
               Function factor, Function ready, Function reject, bool reuse) {
  smkov::batch::Batch& b = batch_of(ptr);
  RAnswers& a = answers_of(answers);
  const bool state = which == "state";
  if (state) {
    a.answers->begin_batch(b, reuse, &a.inputs.engine);
    a.batch_kept.clear();
    a.reference.clear();
    a.state.clear();
    a.task.clear();
    a.keep.converted = List();
  }
  const std::vector<smkov::batch::Request>& req = state ? b.state_requests() : b.task_requests();
  const smkov::prepared::Roots root_ids = smkov_r::roots_from_r(roots);
  RHost host(a, table, factor, ready, reject);
  std::vector<smkov::ExprSpec>& out = state ? a.state : a.task;
  out.clear();
  out.reserve(req.size());
  SM_R_ERRORS(for (std::size_t i = 0; i < req.size(); ++i) {
    host.request = static_cast<int>(i) + 1;
    const int root = root_ids.of(req[i]);
    out.push_back(a.answers->answer(root > 0 ? root : -1, req[i].context, req[i].dynamic, host));
  })
}

// The solver of a batch from the answers the engine built (sm_answer()).
// [[Rcpp::export(.sm_create_batch_answered)]]
SEXP sm_create_batch_answered(SEXP ptr, SEXP answers, List options) {
  smkov::batch::Batch& b = batch_of(ptr);
  RAnswers& a = answers_of(answers);
  const R_xlen_t n_solve = static_cast<R_xlen_t>(a.solve_kept.size());
  const R_xlen_t n_batch = static_cast<R_xlen_t>(a.batch_kept.size());
  const R_xlen_t n = n_solve + n_batch;
  // every R vector the current batch's answers point into (solve-wide + batch-scoped)
  List keep(n + 3);
  for (R_xlen_t i = 0; i < n_solve; ++i)
    keep[i] = a.solve_kept[static_cast<std::size_t>(i)];
  for (R_xlen_t i = 0; i < n_batch; ++i)
    keep[n_solve + i] = a.batch_kept[static_cast<std::size_t>(i)];
  keep[n] = ptr;
  keep[n + 1] = answers;  // the numbers and exp() tables of the solve
  keep[n + 2] = a.keep.converted;

  smkov::batch::Options o;
  o.n_dyn = as<int>(options["n_dyn"]);
  o.n_cache = as<int>(options["n_cache"]);
  o.n_slots = as<int>(options["n_slots"]);
  if (o.n_slots > 0)
    o.slot_cache = as<std::vector<int>>(options["slot_cache"]);
  o.need_density = as<bool>(options["need_density"]);
  o.whole = as<bool>(options["whole"]);
  o.track_active = as<bool>(options["track_active"]);
  o.slots = as<int>(options["slots"]);
  o.rec_mask = as<int>(options["rec_mask"]);

  auto r = std::make_unique<RSolver>();
  r->keep = keep;
  SM_R_ERRORS(smkov::ModelSpec m = b.assemble(a.state, a.task, o);
              smkov::runtime::group_rows(m, a.keep.rows, r->row_groups);
              if (smkov_r::has_value(options, "stop_step")) {
                m.stop_step = as<std::vector<int>>(options["stop_step"]);
              } r->rec_keep = smkov_r::record_arrays(m);
              r->solver = std::make_unique<smkov::Solver>(m);)
  return smkov_r::owned_external_pointer(std::move(r));
}

// ---- prepared zero-overhead C++ solve handle (sm_prepare()) ------------------

namespace {

struct RPrepared {
  smkov::prepared::Plan structure;
  smkov::answer::detail::LeafTableCache leaf_cache;
  RObject graph_owner;
};

}  // namespace

// Create a prepared structural C++ handle (no numeric values stored).
// [[Rcpp::export(.sm_prepare_cpp, rng = false)]]
SEXP sm_prepare_cpp(List grid, List model, SEXP graph, List roots, bool need_density, int rec_mask,
                    bool reuse) {
  XPtr<smkov::answer::Graph> g(graph);
  if (g.get() == nullptr)
    stop("internal: answer graph is not valid");
  auto p = std::make_unique<RPrepared>();
  auto& structure = p->structure;
  structure.grid = grid_of(grid);
  p->graph_owner = graph;
  structure.need_density = need_density;
  structure.record_mask = rec_mask;
  structure.reuse = reuse;
  structure.model = smkov_r::batch_model_from_r(model);
  structure.roots = smkov_r::roots_from_r(roots);
  return smkov_r::owned_external_pointer(std::move(p));
}

// Single-call C++ execution for a prepared model on fresh data, params and
// initial masses/durations. Returns NULL if any input requires the R fallback.
// [[Rcpp::export(.sm_solve_prepared)]]
SEXP sm_solve_prepared(SEXP prep_ptr, List data, List params, List init_masses, List init_durations,
                       int B, int threads, SEXP kernel, SEXP device, SEXP tnames, SEXP states,
                       SEXP stream_rows) {
  XPtr<RPrepared> p(prep_ptr);
  if (p.get() == nullptr)
    stop("internal: prepared handle is not valid");
  XPtr<smkov::answer::Graph> g(SEXP(p->graph_owner));
  if (g.get() == nullptr)
    stop("internal: answer graph is not valid");

  // Bind fresh input pointers (zero copy for doubles; convert plain logicals).
  smkov_r::TableInputs inputs;
  inputs.bind(data, params);
  if (!inputs.every_column(B))
    return R_NilValue;
  smkov::answer::Inputs& in = inputs.engine;
  in.block = smkov::answer::Inputs::kUnboundedProbeBlock;
  in.engine = true;
  in.threads = threads < 1 ? 1 : threads;
  in.leaf_cache = &p->leaf_cache;

  // Fill fresh initial masses and durations into a copy of the structural model.
  const auto& structure = p->structure;
  smkov::batch::Model m = structure.model;
  const std::size_t S = m.states.size();
  for (std::size_t s = 0; s < S; ++s) {
    if (!m.states[s].has_point)
      continue;
    SEXP mv = init_masses[static_cast<R_xlen_t>(s)];
    SEXP dv = init_durations[static_cast<R_xlen_t>(s)];
    if (TYPEOF(mv) != REALSXP || TYPEOF(dv) != REALSXP)
      return R_NilValue;
    const R_xlen_t ml = XLENGTH(mv);
    const R_xlen_t dl = XLENGTH(dv);
    m.states[s].mass.assign(REAL(mv), REAL(mv) + ml);
    m.states[s].d0.assign(REAL(dv), REAL(dv) + dl);
  }

  std::unique_ptr<smkov::prepared::BoundBatch> prepared;
  SM_R_ERRORS(prepared = smkov::prepared::bind(structure, std::move(m), *g, in, B);)
  if (!prepared)
    return R_NilValue;

  List records;
  std::unique_ptr<smkov::Solver> solver;
  SM_R_ERRORS(smkov::ModelSpec spec = prepared->assemble(structure, threads);
              records = smkov_r::record_arrays(spec);
              solver = std::make_unique<smkov::Solver>(spec);)

  const double secs = run_whole_solver(*solver, threads, kernel, device);
  smkov::Solver& s = *solver;
  for (int record = 0; record < smkov::plan::kRecordCount; ++record) {
    if (!(s.rec_mask & (1 << record)))
      continue;
    RObject values = records[record];
    if (values.isNULL()) {
      SM_R_ERRORS(values = smkov_r::copied_record(s, record);)
      records[record] = values;
    }
    // R cuts the point values into one matrix per state and names those.
    if (record != smkov::plan::RECORD_POINT)
      smkov_r::set_record_dimnames(values, record, tnames, states);
  }

  SEXP stream_out = R_NilValue;
  List streams;
  if (s.n_stream > 0) {
    std::vector<double*> values;
    streams = smkov_r::stream_matrices(s.n_stream, s.R, B, stream_rows, values);
    SM_R_ERRORS(smkov::stream_all(s, values.data(), in.threads);)
    stream_out = streams;
  }

  // Terminal cashflow vectors (one length-B vector per leaf).
  SEXP term_out = R_NilValue;
  if (s.n_terminal > 0) {
    const int J = s.n_terminal;
    List tlist(J);
    std::vector<double*> ptrs(static_cast<std::size_t>(J));
    for (int j = 0; j < J; ++j) {
      SEXP v = PROTECT(Rf_allocVector(REALSXP, B));
      ptrs[static_cast<std::size_t>(j)] = REAL(v);
      SET_VECTOR_ELT(tlist, j, v);
      UNPROTECT(1);
    }
    smkov::terminal_all(s, ptrs.data());
    term_out = tlist;
  }

  const smkov::gpu::SolveReport& rep = last_gpu_report();
  return List::create(_["rec"] = records, _["stream_mats"] = stream_out,
                      _["terminal_list"] = term_out, _["seconds"] = secs,
                      _["device"] = smkov::gpu::launch_mode_label(rep.executed_mode),
                      _["device_name"] = rep.device_name);
}
