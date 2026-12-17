// Intensities and payments written in C++: compiled while the program runs, or taken from a
// function pointer of another library.

#include <smkov/cpu/plugin.h>
#include <smkov/ir/cpp_split.h>
#include <smkov/module/header_dependencies.h>
#include <smkov/module/module_runtime.h>
#include <smkov/module/module_source.h>
#include <smkov/module/shared_library.h>
#include <smkov/solve/native_block.h>
#include <smkov/solve/split_check.h>
#include <smkov/solve/types.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "python_support.h"

namespace smkov_python {
namespace {

namespace runtime = smkov::runtime;

// The entry points of a compiled function, and the library that holds them, if smkov loaded it.
struct NativeModule {
  std::shared_ptr<runtime::SharedLibrary> library;
  smkov::sm_row_fn row = nullptr;
  smkov::sm_points_fn points = nullptr;
  // A module of smkov.cpp() reads an offset per parameter before the values; a function of
  // SM_POINT_FUNCTION reads the values one after another.
  smkov::runtime::ParLayout layout = smkov::runtime::ParLayout::Raw;
};

void delete_module(PyObject* capsule) {
  delete static_cast<NativeModule*>(PyCapsule_GetPointer(capsule, kNativeCapsule));
}

Ref to_capsule(NativeModule module) {
  auto owned = std::make_unique<NativeModule>(std::move(module));
  Ref capsule(PyCapsule_New(owned.get(), kNativeCapsule, delete_module));
  owned.release();
  return capsule;
}

const NativeModule& from_capsule(PyObject* capsule) {
  auto* module = static_cast<NativeModule*>(PyCapsule_GetPointer(capsule, kNativeCapsule));
  if (module == nullptr) {
    throw PythonError{};
  }
  return *module;
}

std::vector<std::string> to_strings(PyObject* object) {
  const TupleView items(object);
  std::vector<std::string> out;
  for (std::size_t i = 0; i < items.size(); ++i) {
    out.push_back(to_string(items[i]));
  }
  return out;
}

std::filesystem::path to_path(PyObject* object) {
  return std::filesystem::u8path(to_string(object));
}

// Identifies the contents of the headers that a function is compiled from.
std::string native_headers_hash(const std::filesystem::path& include) {
  auto headers =
      smkov::cache::installed_header_dependencies(include, runtime::header_scope_roots("native"));
  std::sort(headers.begin(), headers.end());
  return smkov::cache::header_fingerprint(include, headers);
}

// The parameter block of a compiled function: the values, after an offset per parameter in the
// module layout, and a guard of NaN.
std::vector<double> parameter_block(PyObject* parameters, smkov::runtime::ParLayout layout) {
  const TupleView groups(parameters);
  std::vector<ArrayView<double>> arrays;
  std::vector<const double*> values;
  std::vector<std::size_t> lengths;
  std::size_t total = 0;
  for (std::size_t g = 0; g < groups.size(); ++g) {
    arrays.emplace_back(groups[g]);
    values.push_back(arrays.back().data());
    lengths.push_back(arrays.back().size());
    total += arrays.back().size();
  }
  std::vector<double> block(smkov::runtime::par_block_size(layout, groups.size(), total, 0));
  smkov::runtime::pack_par_block(layout, values.data(), lengths.data(), groups.size(), nullptr, 0,
                                 block.data());
  return block;
}

// The covariates of each individual next to each other: x[b * nx + j] is column j of b.
std::vector<double> covariates(PyObject* columns, const std::vector<std::string>& names,
                               int individuals) {
  const TupleView data(columns);
  std::vector<ArrayView<double>> arrays;
  std::vector<const double*> pointers;
  for (std::size_t j = 0; j < data.size(); ++j) {
    arrays.emplace_back(data[j]);
    if (arrays.back().size() != static_cast<std::size_t>(individuals)) {
      smkov::fail("internal: data column '%s' does not have one value per individual.",
                  j < names.size() ? names[j].c_str() : "");
    }
    pointers.push_back(arrays.back().data());
  }
  const int nx = static_cast<int>(data.size());
  std::vector<double> x(std::max<std::size_t>(1, static_cast<std::size_t>(individuals) * nx), 0);
  const auto error =
      smkov::runtime::pack_covariates(pointers.data(), nx, individuals, false, x.data());
  if (error != smkov::runtime::CovariateError::Ok) {
    smkov::fail(
        "The data columns of a C++ function must be finite. Remove or replace NaN and "
        "infinite values.");
  }
  return x;
}

}  // namespace

// (code, data names, parameter names, includes, simd, flags, include directory, cache
// directory, version file, compile, compiler) -> capsule. Raises ValueError with the
// compiler's messages when the code does not compile.
PyObject* cpp_module(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    runtime::NativeModuleSpec spec;
    spec.code = to_string(parts[0]);
    spec.data_names = to_strings(parts[1]);
    spec.param_names = to_strings(parts[2]);
    spec.includes = to_strings(parts[3]);
    const bool simd = to_bool(parts[4]);
    spec.flags = to_string(parts[5]);
    const std::filesystem::path include = to_path(parts[6]);
    spec.headers_hash = native_headers_hash(include);
    spec.plugin_header = "smkov/cpu/plugin.h";
    runtime::ModuleBuildConfig config;
    config.cache_dir = to_path(parts[7]);
    config.version_file = to_path(parts[8]);
    PyObject* compile = parts[9];
    const std::string compiler = to_string(parts[10]);
    if (!compiler.empty()) {
      config.compiler_file = std::filesystem::u8path(compiler);
    }
    const std::string source = runtime::emit_native_module(spec, simd);
    runtime::ModuleArtifactResult built;
    auto module = runtime::load_or_rebuild_module(
        source, spec.flags, config,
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
          NativeModule loaded;
          loaded.layout = smkov::runtime::ParLayout::Module;
          loaded.library = runtime::open_shared_library(path);
          if (!*loaded.library) {
            smkov::fail("The compiled C++ function could not be loaded from %s.",
                        path.u8string().c_str());
          }
          loaded.row = loaded.library->symbol<smkov::sm_row_fn>("sm_user_row");
          loaded.points = loaded.library->symbol<smkov::sm_points_fn>("sm_user_points");
          if (loaded.row == nullptr || loaded.points == nullptr) {
            smkov::fail("The compiled C++ function has no entry point.");
          }
          return std::make_shared<NativeModule>(std::move(loaded));
        },
        built);
    if (!built.ok || !module) {
      const std::string reason = runtime::extract_compiler_errors(built.log);
      smkov::fail("The C++ code does not compile:\n%s",
                  (reason.empty() ? runtime::module_status_name(built.status) : reason).c_str());
    }
    return to_capsule(*module);
  });
}

// (row address, points address or 0) -> capsule. The caller keeps the library loaded.
PyObject* native_pointer(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    NativeModule module;
    const auto address = [](PyObject* object) {
      void* pointer = PyLong_AsVoidPtr(object);
      if (pointer == nullptr && PyErr_Occurred() != nullptr) {
        throw PythonError{};
      }
      return pointer;
    };
    void* row = address(parts[0]);
    void* points = address(parts[1]);
    if (row == nullptr) {
      smkov::fail("A native row function pointer is required.");
    }
    static_assert(sizeof(row) == sizeof(module.row), "unexpected function pointer size");
    std::memcpy(&module.row, &row, sizeof(row));
    std::memcpy(&module.points, &points, sizeof(points));
    return to_capsule(std::move(module));
  });
}

// (capsule, t, d, x, parameters) -> values at the points (t[i], d[i]) of the individuals whose
// covariates are x[i * nx .. (i + 1) * nx).
PyObject* native_points(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    const NativeModule& module = from_capsule(parts[0]);
    const ArrayView<double> t(parts[1]);
    const ArrayView<double> d(parts[2]);
    const ArrayView<double> x(parts[3]);
    const std::vector<double> par = parameter_block(parts[4], module.layout);
    const std::size_t count = t.size();
    if (d.size() != count || (count > 0 && x.size() % count != 0)) {
      smkov::fail("internal: the points of a C++ function have different lengths.");
    }
    const std::size_t nx = count == 0 ? 0 : x.size() / count;
    const double zero = 0.0;
    std::vector<double> out(count);
    for (std::size_t i = 0; i < count; ++i) {
      module.row(t.data()[i], d.data() + i, 1, nx == 0 ? &zero : x.data() + i * nx, par.data(),
                 out.data() + i);
    }
    return to_python(std::move(out));
  });
}

PyObject* validate_cpp_names(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    runtime::validate_cpp_names(to_strings(parts[0]), to_strings(parts[1]));
    return Ref(Py_NewRef(Py_None));
  });
}

PyObject* cpp_code_axes(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    const unsigned axes = runtime::cpp_code_axes(to_string(parts[0]), to_strings(parts[1]));
    return Ref(PyLong_FromUnsignedLong(axes));
  });
}

// (code, data names, param names) -> terms of bound parts:
// float, or (code, used_data, used_params, axes), or None when whole.
PyObject* cpp_split(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    const auto split = runtime::split_cpp_parts(to_string(parts[0]), to_strings(parts[1]),
                                                to_strings(parts[2]));
    if (!split) {
      return Ref(Py_NewRef(Py_None));
    }
    return make_tuple(split->size(), [&](std::size_t i) {
      const auto& term = (*split)[i];
      return make_tuple(term.size(), [&](std::size_t j) {
        const auto& part = term[j];
        if (part.is_value) {
          return Ref(PyFloat_FromDouble(part.value));
        }
        Ref code_obj = smkov_python::to_python(part.text);
        Ref data_obj = make_tuple(part.data.size(), [&](std::size_t k) {
          return smkov_python::to_python(part.data[k]);
        });
        Ref param_obj = make_tuple(part.params.size(), [&](std::size_t k) {
          return smkov_python::to_python(part.params[k]);
        });
        return Ref(Py_BuildValue("(OOOk)", code_obj.get(), data_obj.get(), param_obj.get(),
                                 static_cast<unsigned long>(part.axes)));
      });
    });
  });
}

PyObject* simd_available(PyObject*, PyObject*) noexcept {
  return translate_errors([] { return Ref(PyBool_FromLong(SM_HAVE_SIMD != 0 ? 1 : 0)); });
}

namespace {

smkov::model::Function read_native(PyObject* object, int individuals);

// ("split", whole, terms, horizon, step): the sum of products of the parts in `terms` (numbers
// or native functions). It must give the values of `whole`, the code as written.
smkov::model::Function read_split(PyObject* object, int individuals) {
  const TupleView parts(object);
  const smkov::model::Function whole = read_native(parts[1], individuals);
  const TupleView terms(parts[2]);
  smkov::model::Function::Terms read;
  for (std::size_t i = 0; i < terms.size(); ++i) {
    const TupleView term(terms[i]);
    auto& factors = read.emplace_back();
    for (std::size_t j = 0; j < term.size(); ++j) {
      factors.push_back(PyFloat_Check(term[j]) ? smkov::model::Function(to_double(term[j]))
                                               : read_native(term[j], individuals));
    }
  }
  auto split = smkov::model::Function::sum_of_products(std::move(read));
  const std::string mismatch = smkov::model::split_mismatch(
      whole, split, individuals, to_double(parts[3]), to_double(parts[4]));
  if (!mismatch.empty()) {
    smkov::fail(
        "smkov.cpp(): split by its inputs, the function gives other values than the "
        "code as written (%s). A macro from `includes` that expands to an expression "
        "without parentheses can do that. Use smkov.cpp(..., split=False) to keep the "
        "function whole.",
        mismatch.c_str());
  }
  return split;
}

}  // namespace

smkov::model::Function read_native_binding(PyObject* object, int individuals) {
  return to_string(TupleView(object)[0]) == "split" ? read_split(object, individuals)
                                                    : read_native(object, individuals);
}

namespace {

// ("native", capsule, data columns, parameters, axes)
smkov::model::Function read_native(PyObject* object, int individuals) {
  const TupleView parts(object);
  const NativeModule& module = from_capsule(parts[1]);
  const int nx = static_cast<int>(TupleView(parts[2]).size());
  auto x = std::make_shared<std::vector<double>>(covariates(parts[2], {}, individuals));
  auto par = std::make_shared<std::vector<double>>(parameter_block(parts[3], module.layout));
  const auto axes = static_cast<unsigned>(to_int(parts[4]));
  struct Owner {
    std::shared_ptr<runtime::SharedLibrary> library;
    std::shared_ptr<std::vector<double>> x;
    std::shared_ptr<std::vector<double>> par;
  };
  auto owner = std::make_shared<Owner>(Owner{module.library, x, par});
  return smkov::model::Function::native(module.row, module.points, x->data(), x->size(), nx,
                                        par->data(), par->size(), axes, std::move(owner));
}

}  // namespace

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
          const Ref values = make_tuple(
              flags.size(), [&](std::size_t i) { return smkov_python::to_python(flags[i]); });
          return to_bool(Ref(PyObject_CallFunctionObjArgs(probe, values.get(), nullptr)).get());
        }));
  });
}

}  // namespace smkov_python
