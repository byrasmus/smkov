// Language-agnostic runtime compilation, caching, and module loading services.
//
// Coordinates the shared build/cache/load lifecycle across language bindings
// (R, Python, C#, Julia, C++):
//   * Content-hashed disk cache lookup, negative failure caching, atomic
//     publication, and bounded LRU disk eviction (`build_module_artifact()`).
//   * Thread-safe bounded session cache (`SessionModuleCache<T>`).
//   * Uniform RAII handles for compiled user functions (`LoadedNativeFunction`,
//     backed by in-process IR JIT / SIMD bytecode or a compiled shared library)
//     and specialized structure kernels (`LoadedFusedKernel`, backed by
//     built-in or runtime-compiled `smkov/fused.h` modules).

#ifndef SMKOV_RUNTIME_MODULE_RUNTIME_H
#define SMKOV_RUNTIME_MODULE_RUNTIME_H

#include <smkov/base/error.h>
#include <smkov/cpu/kernel.h>
#include <smkov/cpu/plugin.h>
#include <smkov/module/calibration.h>
#include <smkov/module/compiled_module_cache.h>
#include <smkov/module/compiler_diagnostics.h>
#include <smkov/module/ir_cache.h>
#include <smkov/module/module_artifacts.h>
#include <smkov/module/shared_library.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

namespace smkov {
namespace runtime {

inline const char* platform_dynlib_ext() noexcept {
#if defined(_WIN32)
  return ".dll";
#elif defined(__APPLE__)
  return ".dylib";
#else
  return ".so";
#endif
}

enum class ModuleStatus {
  kOk = 0,
  kNoToolchain = 1,
  kOutOfMemory = 2,
  kCompileError = 3,
  kPublishError = 4,
  kLoadError = 5
};

inline const char* module_status_name(ModuleStatus status) noexcept {
  switch (status) {
    case ModuleStatus::kOk:
      return "ok";
    case ModuleStatus::kNoToolchain:
      return "no_toolchain";
    case ModuleStatus::kOutOfMemory:
      return "oom";
    case ModuleStatus::kCompileError:
      return "compile_error";
    case ModuleStatus::kPublishError:
      return "publish_error";
    case ModuleStatus::kLoadError:
    default:
      return "load_error";
  }
}

struct ModuleBuildConfig {
  std::filesystem::path cache_dir;
  std::filesystem::path version_file;
  std::filesystem::path compiler_file;
  std::string module_ext = platform_dynlib_ext();
  int plugin_abi = kPluginAbi;
  double cache_limit_bytes = 1e9;
  bool rebuild = false;
  bool cached_only = false;
};

struct CompileInvocationResult {
  bool ok = false;
  std::vector<std::string> log;
};

struct ModuleArtifactResult {
  bool ok = false;
  bool from_cache = false;
  ModuleStatus status = ModuleStatus::kOk;
  std::filesystem::path module_path;
  std::vector<std::string> log;
};

namespace detail {

inline bool is_cache_artifact_name(std::string_view name) {
  if (name.size() < 6u || name.substr(0, 3u) != "sm_") {
    return false;
  }
  const auto ends_with = [name](std::string_view suffix) {
    return name.size() >= suffix.size() && name.substr(name.size() - suffix.size()) == suffix;
  };
  return ends_with(".dll") || ends_with(".so") || ends_with(".dylib") || ends_with(".failed");
}

inline ModuleStatus classify_compile_failure(const std::vector<std::string>& log) {
  if (is_toolchain_missing(log)) {
    return ModuleStatus::kNoToolchain;
  }
  if (is_compiler_oom(log)) {
    return ModuleStatus::kOutOfMemory;
  }
  return ModuleStatus::kCompileError;
}

inline std::size_t file_size_or_zero(const std::filesystem::path& path) {
  std::error_code ec;
  const auto sz = std::filesystem::file_size(path, ec);
  return ec ? std::size_t{0} : static_cast<std::size_t>(sz);
}

struct TempDirGuard {
  std::filesystem::path path;
  ~TempDirGuard() {
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  }
};

inline std::filesystem::path make_temp_build_dir() {
  static std::atomic<unsigned int> sequence{0};
  std::error_code ec;
  const auto root = std::filesystem::temp_directory_path(ec);
  if (ec) {
    fail("Cannot locate a temporary directory for module compilation.");
  }
  const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
  for (int attempt = 0; attempt < 32; ++attempt) {
    const std::string name = "sm_build_" + std::to_string(cs_pid()) + "_" + std::to_string(tick) +
                             "_" + std::to_string(sequence.fetch_add(1, std::memory_order_relaxed));
    const auto candidate = root / name;
    if (std::filesystem::create_directory(candidate, ec) && !ec) {
      return candidate;
    }
  }
  fail("Cannot create a temporary build directory for module compilation.");
}

}  // namespace detail

// Prune stale `sm_*.{dll,so,dylib,failed}` artifacts in `dir` down to 75% of
// `byte_limit`, oldest modification time first, never removing `keep_path` or
// any path for which `is_protected(path)` returns true.
template <class ProtectedFn>
inline void prune_cache_directory(const std::filesystem::path& dir, double byte_limit,
                                  const std::filesystem::path& keep_path,
                                  ProtectedFn&& is_protected) {
  const auto canonical_keep = keep_path.empty() ? keep_path : canonical_module_path(keep_path);
  smkov::cache::prune_directory_by_bytes(
      dir, byte_limit, [](std::string_view fname) { return detail::is_cache_artifact_name(fname); },
      [&](const std::filesystem::path& path) {
        if (!canonical_keep.empty() && canonical_module_path(path) == canonical_keep) {
          return true;
        }
        return is_protected(path);
      });
}

// Look up, compile, publish, and prune a runtime-compiled shared module.
// `compile(src_path, built_path, normalized_flags)` invokes the frontend or
// system C++17 compiler and returns `CompileInvocationResult`.
template <class CompilerFn, class ProtectedFn>
inline ModuleArtifactResult build_module_artifact(const std::string& source,
                                                  const std::string& flags,
                                                  const ModuleBuildConfig& cfg,
                                                  CompilerFn&& compile,
                                                  ProtectedFn&& is_protected) {
  ModuleArtifactResult result;
  std::error_code ec;
  // An empty path is the working directory, whose files are not ours to prune.
  if (cfg.cache_dir.empty()) {
    fail("internal: a compiled module needs a cache directory");
  }
  if (!std::filesystem::is_directory(cfg.cache_dir, ec)) {
    std::filesystem::create_directories(cfg.cache_dir, ec);
  }
  const std::string hash = md5_lines_hex({source});
  const std::string stem = module_cache_stem(hash, cfg.plugin_abi);
  const std::string ext = cfg.module_ext.empty() ? platform_dynlib_ext() : cfg.module_ext;
  result.module_path = cfg.cache_dir / (stem + ext);
  const auto failed_path = cfg.cache_dir / (stem + ".failed");

  if (!cfg.rebuild && cached_module(result.module_path)) {
    result.ok = true;
    result.from_cache = true;
    result.status = ModuleStatus::kOk;
    return result;
  }
  if (cfg.cached_only) {
    result.ok = false;
    result.status = ModuleStatus::kNoToolchain;
    return result;
  }
  if (auto cached_log =
          cached_compile_failure(failed_path, cfg.version_file, cfg.rebuild, cfg.compiler_file)) {
    result.ok = false;
    result.status = detail::classify_compile_failure(*cached_log);
    result.log = std::move(*cached_log);
    return result;
  }

  const std::string norm_flags = ensure_openmp_simd_define(flags);
  detail::TempDirGuard temp{detail::make_temp_build_dir()};
  const auto src_path = temp.path / (stem + ".cpp");
  const auto built_path = temp.path / (stem + ext);
  {
    std::ofstream out(src_path, std::ios::binary);
    if (!out) {
      result.ok = false;
      result.status = ModuleStatus::kPublishError;
      result.log = {"Cannot write temporary C++ source file for compilation."};
      return result;
    }
    out.write(source.data(), static_cast<std::streamsize>(source.size()));
    out.put('\n');
    out.close();
    if (!out) {
      result.ok = false;
      result.status = ModuleStatus::kPublishError;
      result.log = {"Failed writing temporary C++ source file for compilation."};
      return result;
    }
  }

  CompileInvocationResult inv = compile(src_path, built_path, norm_flags);
  result.log = std::move(inv.log);
  const bool built_exists = std::filesystem::is_regular_file(built_path, ec);
  if (!inv.ok || !built_exists) {
    remember_compile_failure(failed_path, result.log);
    result.ok = false;
    result.status = detail::classify_compile_failure(result.log);
    return result;
  }
  if (!publish_module(built_path, result.module_path)) {
    result.ok = false;
    result.status = ModuleStatus::kPublishError;
    return result;
  }
  if (cfg.cache_limit_bytes > 0.0) {
    prune_cache_directory(cfg.cache_dir, cfg.cache_limit_bytes, result.module_path, is_protected);
  }
  result.ok = true;
  result.status = ModuleStatus::kOk;
  return result;
}

// Build (or look up) a module artifact and invoke `loader(path)`. If loading a
// cached file throws and rebuilding is allowed (`from_cache && !cached_only`),
// remove the corrupt artifact and rebuild+load once before surfacing an error.
template <class CompilerFn, class ProtectedFn, class LoaderFn>
inline auto load_or_rebuild_module(const std::string& source, const std::string& flags,
                                   const ModuleBuildConfig& cfg, CompilerFn&& compile,
                                   ProtectedFn&& is_protected, LoaderFn&& loader,
                                   ModuleArtifactResult& built_out) {
  built_out = build_module_artifact(source, flags, cfg, compile, is_protected);
  if (!built_out.ok) {
    return decltype(loader(built_out.module_path)){};
  }
  try {
    return loader(built_out.module_path);
  } catch (...) {
    if (!built_out.from_cache || cfg.cached_only) {
      throw;
    }
    std::error_code ec;
    std::filesystem::remove(built_out.module_path, ec);
    ModuleBuildConfig retry_cfg = cfg;
    retry_cfg.rebuild = true;
    built_out = build_module_artifact(source, flags, retry_cfg, compile, is_protected);
    if (!built_out.ok) {
      return decltype(loader(built_out.module_path)){};
    }
    return loader(built_out.module_path);
  }
}

// Thread-safe bounded session cache keyed by canonical string (source or
// structure key). Enforces both entry-count and total-byte caps in O(1) while
// allowing callers holding a `std::shared_ptr<T>` to keep evicted libraries
// callable.
template <class T>
class SessionModuleCache {
 public:
  explicit SessionModuleCache(std::size_t max_entries = smkov::cache::kSessionModuleCount,
                              double max_bytes = smkov::cache::kSessionModuleBytes)
      : cache_(max_entries, max_bytes) {}

  std::shared_ptr<T> get(const std::string& key) {
    return cache_.get(key);
  }

  void put(const std::string& key, std::shared_ptr<T> value, double bytes = 0.0) {
    const double entry_cost = static_cast<double>(key.size()) + (bytes > 0.0 ? bytes : 0.0);
    cache_.put(key, std::move(value), entry_cost);
  }

  void clear() {
    cache_.clear();
  }

  std::size_t size() const {
    return cache_.size();
  }

 private:
  BoundedLruCache<T> cache_;
};

// Uniform handle for any compiled user function (in-process IR JIT, portable
// SIMD bytecode evaluator, or dynamically loaded shared library module).
struct LoadedNativeFunction {
  sm_row_fn row_fn = nullptr;
  sm_points_fn points_fn = nullptr;
  bool simd = false;
  bool is_jit = false;
  bool is_interp = false;
  std::vector<double> bytecode;
  std::size_t compiled_bytes = 0;
  std::shared_ptr<const void> owner;

  bool ok() const noexcept {
    return row_fn != nullptr;
  }

  static LoadedNativeFunction from_ir(const smkov::ir::Graph& g, int out,
                                      const std::vector<std::string>& data_names,
                                      const std::vector<std::string>& param_names,
                                      bool allow_jit = true,
                                      const smkov::jit::StageConfig& stage = {},
                                      const std::string& cache_key = {}) {
    LoadedNativeFunction fn;
    auto mod = compile_ir_cached(g, out, data_names, param_names, allow_jit, stage, cache_key);
    if (!mod || !mod->ok()) {
      return fn;
    }
    fn.row_fn = mod->row_fn();
    fn.points_fn = mod->points_fn();
    fn.simd = true;
    fn.is_jit = mod->is_jit();
    fn.is_interp = !mod->is_jit();
    fn.bytecode = mod->bytecode();
    fn.compiled_bytes = mod->code_bytes();
    fn.owner = std::move(mod);
    return fn;
  }

  static LoadedNativeFunction load_shared(const std::filesystem::path& path, bool simd) {
    auto lib = open_shared_library(path);
    if (!lib || !*lib) {
      fail("Cannot open compiled module '%s'. Check the cached file and its dependencies.",
           path.u8string().c_str());
    }
    const auto row = lib->symbol<sm_row_fn>("sm_user_row");
    const auto pts = lib->symbol<sm_points_fn>("sm_user_points");
    if (row == nullptr || pts == nullptr) {
      fail("The compiled module '%s' lacks required entry points.", path.u8string().c_str());
    }
    LoadedNativeFunction fn;
    fn.row_fn = row;
    fn.points_fn = pts;
    fn.simd = simd;
    fn.compiled_bytes = detail::file_size_or_zero(path);
    fn.owner = std::move(lib);
    return fn;
  }
};

// Uniform handle for a built-in or dynamically loaded `smkov/fused.h` kernel.
struct LoadedFusedKernel {
  sm_kernel_solve_fn solve = nullptr;
  sm_kernel_work_fn work = nullptr;
  sm_kernel_check_fn check = nullptr;
  sm_kernel_lanes_fn lanes = nullptr;
  sm_kernel_work_fn counter_offset = nullptr;
  bool builtin = false;
  std::size_t compiled_bytes = 0;
  std::shared_ptr<const void> owner;

  bool ok() const noexcept {
    return solve != nullptr && work != nullptr && check != nullptr;
  }

  template <class BuiltinEntry>
  static LoadedFusedKernel from_builtin(const BuiltinEntry* entry) noexcept {
    LoadedFusedKernel k;
    if (entry != nullptr) {
      k.solve = entry->solve;
      k.work = entry->work;
      k.check = entry->check;
      k.lanes = entry->lanes;
      k.builtin = true;
    }
    return k;
  }

  static LoadedFusedKernel load_shared(const std::filesystem::path& path,
                                       bool with_counters = false) {
    auto lib = open_shared_library(path);
    if (!lib || !*lib) {
      fail("Cannot open compiled kernel '%s'. Check the cached file and its dependencies.",
           path.u8string().c_str());
    }
    LoadedFusedKernel k;
    k.solve = lib->symbol<sm_kernel_solve_fn>("sm_fused_solve");
    k.work = lib->symbol<sm_kernel_work_fn>("sm_fused_work");
    k.check = lib->symbol<sm_kernel_check_fn>("sm_fused_check");
    k.lanes = lib->symbol<sm_kernel_lanes_fn>("sm_fused_lanes");
    if (with_counters) {
      k.counter_offset = lib->symbol<sm_kernel_work_fn>("sm_fused_counter_offset");
    }
    if (!k.ok() || k.lanes == nullptr || (with_counters && k.counter_offset == nullptr)) {
      fail("The compiled kernel '%s' lacks required entry points.", path.u8string().c_str());
    }
    k.compiled_bytes = detail::file_size_or_zero(path);
    k.owner = std::move(lib);
    return k;
  }
};

}  // namespace runtime
}  // namespace smkov

#endif  // SMKOV_RUNTIME_MODULE_RUNTIME_H
