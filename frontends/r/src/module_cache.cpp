// Adapt R file metadata and removal to the core module cache policy.

#include <Rcpp.h>
#include <smkov/ir/cpp_split.h>
#include <smkov/module/background_compiler.h>
#include <smkov/module/compile_ledger.h>
#include <smkov/module/compiled_module_cache.h>
#include <smkov/module/compiler_diagnostics.h>
#include <smkov/module/header_dependencies.h>
#include <smkov/module/module_runtime.h>
#include <smkov/module/module_source.h>
#include <smkov/module/shared_library.h>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "owned_external_pointer.h"
#include "r_errors.h"

namespace {

auto loaded_module_check(Rcpp::Function& loaded_paths) {
  using ProtectedPaths = std::optional<std::vector<std::filesystem::path>>;
  return [&loaded_paths,
          protected_paths = ProtectedPaths{}](const std::filesystem::path& path) mutable {
    if (!protected_paths) {
      protected_paths =
          smkov::runtime::canonicalize_paths(Rcpp::as<std::vector<std::string>>(loaded_paths()));
    }
    return smkov::runtime::path_in_set(path, *protected_paths);
  };
}

}  // namespace

// [[Rcpp::export(.sm_build_module_artifact, rng = false)]]
Rcpp::List sm_build_module_artifact(std::string source, std::string flags, std::string cache_dir,
                                    std::string module_ext, std::string version_file,
                                    int plugin_abi, bool rebuild, bool cached_only,
                                    double cache_limit, Rcpp::Function compile_cb,
                                    Rcpp::Function loaded_paths, std::string compiler_file = "") {
  smkov::runtime::ModuleBuildConfig cfg;
  cfg.cache_dir = std::filesystem::u8path(cache_dir);
  cfg.version_file =
      version_file.empty() ? std::filesystem::path{} : std::filesystem::u8path(version_file);
  cfg.compiler_file =
      compiler_file.empty() ? std::filesystem::path{} : std::filesystem::u8path(compiler_file);
  cfg.module_ext = std::move(module_ext);
  cfg.plugin_abi = plugin_abi;
  cfg.cache_limit_bytes = cache_limit;
  cfg.rebuild = rebuild;
  cfg.cached_only = cached_only;

  auto is_protected = loaded_module_check(loaded_paths);

  const auto compiler = [&](const std::filesystem::path& src_path,
                            const std::filesystem::path& built_path,
                            const std::string& norm_flags) {
    const Rcpp::List out =
        compile_cb(src_path.generic_u8string(), built_path.generic_u8string(), norm_flags);
    smkov::runtime::CompileInvocationResult res;
    res.ok = Rcpp::as<bool>(out["ok"]);
    res.log = Rcpp::as<std::vector<std::string>>(out["log"]);
    return res;
  };

  smkov::runtime::ModuleArtifactResult res;
  SM_R_ERRORS(
      res = smkov::runtime::build_module_artifact(source, flags, cfg, compiler, is_protected);)
  return Rcpp::List::create(Rcpp::Named("ok") = res.ok, Rcpp::Named("from_cache") = res.from_cache,
                            Rcpp::Named("status") = smkov::runtime::module_status_name(res.status),
                            Rcpp::Named("dll") = res.module_path.generic_u8string(),
                            Rcpp::Named("log") = res.log);
}

// [[Rcpp::export(.sm_retained_module_count, rng = false)]]
int sm_retained_module_count(Rcpp::NumericVector costs) {
  return static_cast<int>(
      smkov::cache::retained_module_count(REAL(costs), static_cast<std::size_t>(costs.size())));
}

// [[Rcpp::export(.sm_load_runtime_symbols, rng = false)]]
Rcpp::List sm_load_runtime_symbols(Rcpp::String path, Rcpp::CharacterVector names) {
  if (path.get_sexp() == NA_STRING || names.size() == 0)
    Rcpp::stop("internal: compiled module path and symbols are required");
  const std::string utf8_path = Rf_translateCharUTF8(path.get_sexp());
#ifdef _WIN32
  const auto native_path = std::filesystem::u8path(utf8_path);
#else
  const std::filesystem::path native_path(Rf_translateChar(path.get_sexp()));
#endif
  auto library = std::make_unique<smkov::runtime::SharedLibrary>(native_path);
  if (!*library)
    Rcpp::stop("Cannot open compiled module '%s'. Check the cached file and its dependencies.",
               utf8_path.c_str());
  std::vector<DL_FUNC> functions;
  functions.reserve(static_cast<std::size_t>(names.size()));
  for (SEXP name : names) {
    if (name == NA_STRING)
      Rcpp::stop("internal: compiled module symbol name is missing");
    const char* symbol = CHAR(name);
    const auto function = library->symbol<DL_FUNC>(symbol);
    if (function == nullptr)
      Rcpp::stop("The compiled module '%s' lacks '%s'. Rebuild it with the current package.",
                 utf8_path.c_str(), symbol);
    functions.push_back(function);
  }
  const auto owner = smkov_r::owned_external_pointer(std::move(library));
  Rcpp::List symbols(names.size());
  for (R_xlen_t index = 0; index < names.size(); ++index) {
    // A live function pointer pins its library even after cache eviction.
    const Rcpp::Shield<SEXP> pointer(
        R_MakeExternalPtrFn(functions[static_cast<std::size_t>(index)], R_NilValue, owner));
    symbols[index] = static_cast<SEXP>(pointer);
  }
  return symbols;
}

// [[Rcpp::export(.sm_header_dependencies, rng = false)]]
std::vector<std::string> sm_header_dependencies(std::string root, std::vector<std::string> roots) {
  SM_R_ERRORS(
      return smkov::cache::installed_header_dependencies(std::filesystem::u8path(root), roots);)
}

// [[Rcpp::export(.sm_header_fingerprint, rng = false)]]
std::string sm_header_fingerprint(std::string root, std::vector<std::string> paths) {
  SM_R_ERRORS(return smkov::cache::header_fingerprint(std::filesystem::u8path(root), paths);)
}

// [[Rcpp::export(.sm_cpp_identifiers, rng = false)]]
std::vector<std::string> sm_cpp_identifiers(std::string code) {
  return smkov::runtime::cpp_identifiers(code);
}

// [[Rcpp::export(.sm_cpp_split, rng = false)]]
SEXP sm_cpp_split(std::string code, std::vector<std::string> data) {
  const auto split = smkov::runtime::split_cpp_expression(code, data);
  if (!split) {
    return R_NilValue;
  }
  Rcpp::List out(static_cast<R_xlen_t>(split->size()));
  for (std::size_t i = 0; i < split->size(); ++i) {
    const auto& term = (*split)[i];
    Rcpp::List parts(static_cast<R_xlen_t>(term.size()));
    for (std::size_t j = 0; j < term.size(); ++j) {
      const auto& part = term[j];
      if (part.is_value) {
        parts[static_cast<R_xlen_t>(j)] = Rcpp::List::create(Rcpp::Named("value") = part.value);
      } else {
        parts[static_cast<R_xlen_t>(j)] = Rcpp::List::create(Rcpp::Named("text") = part.text);
      }
    }
    out[static_cast<R_xlen_t>(i)] = parts;
  }
  return out;
}

namespace {

smkov::runtime::NativeModuleSpec native_spec_from_list(const Rcpp::List& in) {
  smkov::runtime::NativeModuleSpec spec;
  spec.code = Rcpp::as<std::string>(in["code"]);
  spec.data_names = Rcpp::as<std::vector<std::string>>(in["data_names"]);
  spec.param_names = Rcpp::as<std::vector<std::string>>(in["param_names"]);
  spec.includes = Rcpp::as<std::vector<std::string>>(in["includes"]);
  spec.flags = Rcpp::as<std::string>(in["flags"]);
  spec.headers_hash = Rcpp::as<std::string>(in["headers_hash"]);
  spec.xgb_specialized = Rcpp::as<bool>(in["xgb_specialized"]);
  spec.has_stage = Rcpp::as<bool>(in["has_stage"]);
  spec.stage_count = Rcpp::as<int>(in["stage_count"]);
  const Rcpp::LogicalVector sd = in["stage_duration"];
  spec.stage_duration.reserve(static_cast<std::size_t>(sd.size()));
  for (R_xlen_t i = 0; i < sd.size(); ++i) {
    spec.stage_duration.push_back(sd[i] == TRUE);
  }
  spec.ir_node_ids = Rcpp::as<std::vector<int>>(in["ir_node_ids"]);
  spec.ir_node_lines = Rcpp::as<std::vector<int>>(in["ir_node_lines"]);
  spec.ir_node_ops = Rcpp::as<std::vector<std::string>>(in["ir_node_ops"]);
  return spec;
}

}  // namespace

// [[Rcpp::export(.sm_emit_native_module, rng = false)]]
std::string sm_emit_native_module(Rcpp::List spec, bool simd) {
  return smkov::runtime::emit_native_module(native_spec_from_list(spec), simd);
}

// [[Rcpp::export(.sm_emit_precompiled_native_module, rng = false)]]
std::string sm_emit_precompiled_native_module(std::string symbol_prefix, Rcpp::List spec, bool simd,
                                              std::string header_mark) {
  return smkov::runtime::emit_precompiled_native_module(symbol_prefix, native_spec_from_list(spec),
                                                        simd, header_mark);
}

// [[Rcpp::export(.sm_emit_fused_module, rng = false)]]
std::string sm_emit_fused_module(std::string structure, std::string flags,
                                 std::string headers_hash) {
  return smkov::runtime::emit_fused_module(structure, flags, headers_hash);
}

// [[Rcpp::export(.sm_md5_lines, rng = false)]]
std::string sm_md5_lines(std::vector<std::string> lines) {
  return smkov::runtime::md5_lines_hex(lines);
}

// [[Rcpp::export(.sm_compiler_errors, rng = false)]]
std::string sm_compiler_errors(std::vector<std::string> log) {
  return smkov::runtime::extract_compiler_errors(log);
}

// [[Rcpp::export(.sm_toolchain_missing, rng = false)]]
bool sm_toolchain_missing(std::vector<std::string> log) {
  return smkov::runtime::is_toolchain_missing(log);
}

// [[Rcpp::export(.sm_compiler_oom, rng = false)]]
bool sm_compiler_oom(std::vector<std::string> log) {
  return smkov::runtime::is_compiler_oom(log);
}

// [[Rcpp::export(.sm_is_reserved_cpp_name, rng = false)]]
bool sm_is_reserved_cpp_name(std::string name) {
  return smkov::runtime::is_reserved_cpp_name(name);
}

// [[Rcpp::export(.sm_unknown_flag_warning, rng = false)]]
bool sm_unknown_flag_warning(std::vector<std::string> log) {
  return smkov::runtime::is_unknown_flag_warning(log);
}

// [[Rcpp::export(.sm_resolve_compile_flags, rng = false)]]
std::string sm_resolve_compile_flags(bool native_isa, bool is_windows, Rcpp::Function probe) {
  return smkov::runtime::resolve_compile_flags(
      native_isa, is_windows, [&probe](const std::vector<std::string>& flags) {
        return Rf_asLogical(probe(Rcpp::wrap(flags))) == TRUE;
      });
}

// [[Rcpp::export(.sm_header_scope_roots, rng = false)]]
std::vector<std::string> sm_header_scope_roots(std::string scope) {
  return smkov::runtime::header_scope_roots(scope, "smkov_plugin.h");
}

// [[Rcpp::export(.sm_classify_direct_build, rng = false)]]
std::string sm_classify_direct_build(bool ok, std::vector<std::string> log) {
  switch (smkov::runtime::classify_direct_build(ok, log)) {
    case smkov::runtime::DirectBuildAction::kOk:
      return "ok";
    case smkov::runtime::DirectBuildAction::kError:
      return "error";
    case smkov::runtime::DirectBuildAction::kFallback:
    default:
      return "fallback";
  }
}

namespace {

Rcpp::List bg_result_to_list(const smkov::runtime::BgCompileResult& res) {
  return Rcpp::List::create(Rcpp::Named("state") = smkov::runtime::bg_compile_state_name(res.state),
                            Rcpp::Named("status") = smkov::runtime::module_status_name(res.status),
                            Rcpp::Named("key") = res.key, Rcpp::Named("structure") = res.structure,
                            Rcpp::Named("dll") = res.dll_path, Rcpp::Named("log") = res.log);
}

}  // namespace

// [[Rcpp::export(.sm_bg_kernel_poll, rng = false)]]
Rcpp::List sm_bg_kernel_poll(std::string key) {
  return bg_result_to_list(smkov::runtime::global_background_compiler().poll(key));
}

// [[Rcpp::export(.sm_bg_kernel_submit, rng = false)]]
Rcpp::List sm_bg_kernel_submit(std::string key, std::string structure, std::string source,
                               std::string flags, std::string cache_dir, std::string module_ext,
                               std::string version_file, int plugin_abi, double cache_limit,
                               std::string compiler_file, std::string cxx_bin,
                               std::vector<std::string> cxx_prefix_args,
                               std::string path_prefix = "") {
  smkov::runtime::BgCompileJob job;
  job.key = std::move(key);
  job.structure = std::move(structure);
  job.source = std::move(source);
  job.flags = std::move(flags);
  job.cfg.cache_dir = std::filesystem::u8path(cache_dir);
  job.cfg.version_file =
      version_file.empty() ? std::filesystem::path{} : std::filesystem::u8path(version_file);
  job.cfg.compiler_file =
      compiler_file.empty() ? std::filesystem::path{} : std::filesystem::u8path(compiler_file);
  job.cfg.module_ext = std::move(module_ext);
  job.cfg.plugin_abi = plugin_abi;
  job.cfg.cache_limit_bytes = cache_limit;
  job.cxx_bin = std::move(cxx_bin);
  job.cxx_prefix_args = std::move(cxx_prefix_args);
  job.path_prefix = std::move(path_prefix);
  return bg_result_to_list(smkov::runtime::global_background_compiler().submit(std::move(job)));
}

// [[Rcpp::export(.sm_bg_kernel_wait, rng = false)]]
bool sm_bg_kernel_wait(std::string key = "", int timeout_ms = -1) {
  return smkov::runtime::global_background_compiler().wait(key, timeout_ms);
}

// [[Rcpp::export(.sm_bg_kernel_list, rng = false)]]
Rcpp::List sm_bg_kernel_list() {
  const auto items = smkov::runtime::global_background_compiler().list();
  Rcpp::List out(static_cast<R_xlen_t>(items.size()));
  for (std::size_t i = 0; i < items.size(); ++i) {
    out[static_cast<R_xlen_t>(i)] = bg_result_to_list(items[i]);
  }
  return out;
}

// Adds the seconds of a solve with the generic kernel to a structure and returns whether
// the structure is now worth a compiled kernel (smkov::runtime::kCompileAfterSeconds).
// [[Rcpp::export(.sm_kernel_solve_time, rng = false)]]
bool sm_kernel_solve_time(std::string key, double seconds) {
  smkov::runtime::compile_ledger().add(key, seconds);
  return smkov::runtime::compile_ledger().due(key);
}

// [[Rcpp::export(.sm_kernel_due, rng = false)]]
bool sm_kernel_due(std::string key) {
  return smkov::runtime::compile_ledger().due(key);
}

// The structures that solves asked for, with the seconds of their generic solves.
// [[Rcpp::export(.sm_kernel_seconds, rng = false)]]
Rcpp::NumericVector sm_kernel_seconds() {
  const auto entries = smkov::runtime::compile_ledger().entries();
  Rcpp::NumericVector out(static_cast<R_xlen_t>(entries.size()));
  Rcpp::CharacterVector names(static_cast<R_xlen_t>(entries.size()));
  for (std::size_t i = 0; i < entries.size(); ++i) {
    names[static_cast<R_xlen_t>(i)] = entries[i].first;
    out[static_cast<R_xlen_t>(i)] = entries[i].second;
  }
  out.names() = names;
  return out;
}

// [[Rcpp::export(.sm_cpp_base_flags, rng = false)]]
std::string sm_cpp_base_flags() {
  return smkov::runtime::precompile_base_flags();
}
