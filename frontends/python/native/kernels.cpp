// Kernels that are compiled for the structure of a model while the program runs.

#include "kernels.h"

#include <algorithm>
#include <filesystem>
#include <mutex>
#include <utility>

#include "smkov/runtime/header_dependencies.h"
#include "smkov/runtime/module_runtime.h"
#include "smkov/runtime/module_source.h"

namespace smkov_python {
namespace {

namespace runtime = smkov::runtime;

runtime::SessionModuleCache<runtime::LoadedFusedKernel>& loaded_kernels() {
  static runtime::SessionModuleCache<runtime::LoadedFusedKernel> cache;
  return cache;
}

std::filesystem::path to_path(PyObject* object) {
  return std::filesystem::u8path(to_string(object));
}

Ref to_python(const std::vector<std::string>& values) {
  return make_tuple(values.size(),
                    [&](std::size_t i) { return smkov_python::to_python(values[i]); });
}

// Identifies the contents of the headers that a kernel is compiled from.
std::string kernel_headers_hash(const std::filesystem::path& include) {
  auto headers =
      smkov::cache::installed_header_dependencies(include, runtime::header_scope_roots("fused"));
  std::sort(headers.begin(), headers.end());
  return smkov::cache::header_fingerprint(include, headers);
}

}  // namespace

std::shared_ptr<const runtime::LoadedFusedKernel> find_compiled_kernel(
    const std::string& structure) {
  return loaded_kernels().get(structure);
}

// (probe) -> flags. probe(flags) tells whether the compiler accepts a tuple of flags.
PyObject* kernel_flags(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView arguments(args);
    PyObject* probe = arguments[0];
#ifdef _WIN32
    constexpr bool kWindows = true;
#else
    constexpr bool kWindows = false;
#endif
    return smkov_python::to_python(
        runtime::resolve_compile_flags(true, kWindows, [probe](const auto& flags) {
          const Ref values = to_python(flags);
          return to_bool(Ref(PyObject_CallFunctionObjArgs(probe, values.get(), nullptr)).get());
        }));
  });
}

// (structure, flags, include directory, cache directory, version file, compile or None[, compiler]).
// Without `compile` only the cache on disk is searched. compile(source, output, flags) returns
// whether the build succeeded and the compiler's messages as a tuple of lines. Returns the reason
// that no kernel was loaded, or None.
PyObject* load_kernel(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    const std::string structure = to_string(parts[0]);
    const std::string flags = to_string(parts[1]);
    const std::filesystem::path include = to_path(parts[2]);
    runtime::ModuleBuildConfig config;
    config.cache_dir = to_path(parts[3]);
    config.version_file = to_path(parts[4]);
    PyObject* compile = parts[5];
    config.cached_only = is_none(compile);
    if (parts.size() >= 7 && !is_none(parts[6])) {
      const std::string compiler = to_string(parts[6]);
      if (!compiler.empty()) {
        config.compiler_file = std::filesystem::u8path(compiler);
      }
    }

    const std::string source =
        runtime::emit_fused_module(structure, flags, kernel_headers_hash(include));
    runtime::ModuleArtifactResult built;
    auto kernel = runtime::load_or_rebuild_module(
        source, flags, config,
        [compile](const std::filesystem::path& from, const std::filesystem::path& to,
                  const std::string& options) {
          const Ref from_text = smkov_python::to_python(from.u8string());
          const Ref to_text = smkov_python::to_python(to.u8string());
          const Ref option_text = smkov_python::to_python(options);
          const Ref result(PyObject_CallFunctionObjArgs(compile, from_text.get(), to_text.get(),
                                                        option_text.get(), nullptr));
          const TupleView fields(result.get());
          const TupleView lines(fields[1]);
          runtime::CompileInvocationResult invocation;
          invocation.ok = to_bool(fields[0]);
          for (std::size_t i = 0; i < lines.size(); ++i) {
            invocation.log.push_back(to_string(lines[i]));
          }
          return invocation;
        },
        // Deleting a loaded library fails on Windows and is harmless elsewhere.
        [](const std::filesystem::path&) { return false; },
        [](const std::filesystem::path& path) {
          return std::make_shared<runtime::LoadedFusedKernel>(
              runtime::LoadedFusedKernel::load_shared(path));
        },
        built);
    if (!built.ok || !kernel) {
      const std::string reason = runtime::extract_compiler_errors(built.log);
      return smkov_python::to_python(reason.empty() ? runtime::module_status_name(built.status)
                                                    : reason);
    }
    const auto bytes = static_cast<double>(kernel->compiled_bytes);
    loaded_kernels().put(structure, std::move(kernel), bytes);
    return Ref(Py_NewRef(Py_None));
  });
}

PyObject* forget_kernels(PyObject*, PyObject*) noexcept {
  return translate_errors([] {
    loaded_kernels().clear();
    return Ref(Py_NewRef(Py_None));
  });
}

}  // namespace smkov_python
