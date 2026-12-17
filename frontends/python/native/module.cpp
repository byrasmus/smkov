// The smkov._core extension module: method table and the result buffer type.

#include <smkov/base/fastmath.h>
#include <smkov/table/validation.h>

#include "python_support.h"

// The command that compiled this module. It can compile kernels on the same computer.
#ifndef SMKOV_BUILD_COMPILER
#define SMKOV_BUILD_COMPILER ""
#endif

namespace smkov_python {
namespace {

struct BufferObject {
  PyObject_HEAD std::shared_ptr<double>* values;
  Py_ssize_t size;
};

PyObject* buffer_type = nullptr;

void buffer_dealloc(PyObject* self) {
  PyTypeObject* type = Py_TYPE(self);
  delete reinterpret_cast<BufferObject*>(self)->values;
  reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free))(self);
  Py_DECREF(type);
}

int buffer_get(PyObject* self, Py_buffer* view, int flags) {
  auto* buffer = reinterpret_cast<BufferObject*>(self);
  static Py_ssize_t stride = sizeof(double);
  static char format[] = "d";
  view->obj = Py_NewRef(self);
  view->buf = buffer->values->get();
  view->len = buffer->size * stride;
  view->readonly = 0;
  view->itemsize = stride;
  view->format = (flags & PyBUF_FORMAT) != 0 ? format : nullptr;
  view->ndim = 1;
  view->shape = (flags & PyBUF_ND) != 0 ? &buffer->size : nullptr;
  view->strides = (flags & PyBUF_STRIDES) == PyBUF_STRIDES ? &stride : nullptr;
  view->suboffsets = nullptr;
  view->internal = nullptr;
  return 0;
}

PyObject* compare_table(PyObject*, PyObject* args) noexcept {
  return translate_errors([&] {
    TupleView fields(args);
    ArrayView<double> actual(fields[0]);
    ArrayView<double> reference(fields[1]);
    if (actual.size() != reference.size())
      throw smkov::error("Table and model predictions must have the same size.");
    const auto out =
        smkov::table::compare(actual.data(), reference.data(), actual.size(), to_double(fields[2]));
    return Ref(Py_BuildValue(
        "(nnndddd)", static_cast<Py_ssize_t>(out.worst), static_cast<Py_ssize_t>(out.first_above),
        static_cast<Py_ssize_t>(out.above), out.max_abs, out.max_rel, out.max_combined, out.rmse));
  });
}

PyObject* sample_table_grid(PyObject*, PyObject* args) noexcept {
  return translate_errors([&] {
    TupleView fields(args);
    TupleView raw_sizes(fields[0]);
    std::vector<std::size_t> sizes(raw_sizes.size());
    for (std::size_t i = 0; i < raw_sizes.size(); ++i) {
      const int v = to_int(raw_sizes[i]);
      if (v < 1)
        throw smkov::error("Grid axis sizes must be positive.");
      sizes[i] = static_cast<std::size_t>(v);
    }
    const int limit = to_int(fields[1]);
    if (limit < 1)
      throw smkov::error("max_points must be positive.");
    const auto sample = smkov::table::sample_grid(sizes, static_cast<std::size_t>(limit));
    Ref cols(PyTuple_New(static_cast<Py_ssize_t>(sample.axis_indices.size())));
    for (std::size_t a = 0; a < sample.axis_indices.size(); ++a) {
      Ref col(PyTuple_New(static_cast<Py_ssize_t>(sample.count)));
      for (std::size_t i = 0; i < sample.count; ++i) {
        PyTuple_SetItem(col.get(), static_cast<Py_ssize_t>(i),
                        Ref(PyLong_FromSize_t(sample.axis_indices[a][i])).release());
      }
      PyTuple_SetItem(cols.get(), static_cast<Py_ssize_t>(a), col.release());
    }
    return cols;
  });
}

PyObject* check_deterministic(PyObject*, PyObject* args) noexcept {
  return translate_errors([&] {
    TupleView fields(args);
    ArrayView<double> first(fields[0]);
    ArrayView<double> repeat(fields[1]);
    if (first.size() != repeat.size())
      throw smkov::error("Determinism probe vectors must have the same size.");
    const bool ok = smkov::table::check_deterministic(first.data(), repeat.data(), first.size(),
                                                      to_double(fields[2]));
    return Ref(PyBool_FromLong(ok ? 1 : 0));
  });
}

PyMethodDef methods[] = {
    {"solve", solve, METH_VARARGS, "Solve a model given as names, IR nodes and arrays."},
    {"describe", describe, METH_VARARGS, "Describe a solve grid and outputs without solving."},
    {"prepare_projection", prepare_projection, METH_VARARGS, "Prepare a native projection plan."},
    {"default_threads", default_threads, METH_NOARGS,
     "All processors, or the limit that OMP_NUM_THREADS and OMP_THREAD_LIMIT set."},
    {"devices", devices, METH_NOARGS, "Return CPU and OpenCL hardware information."},
    {"horizon_steps", horizon_steps, METH_VARARGS, "Convert a horizon to solver steps."},
    {"ir_function", ir_function, METH_VARARGS,
     "Prepare an IR function, given as nodes and names, for use in many solves."},
    {"rate_limits", rate_limits, METH_NOARGS, "Return the rate file byte and node limits."},
    {"encode_rate", encode_rate, METH_VARARGS, "Encode a scalar rate graph."},
    {"encode_rate_network", encode_rate_network, METH_VARARGS, "Encode a fitted rate network."},
    {"is_json_file", is_json_file, METH_O, "Detect whether a rate file starts with JSON."},
    {"read_rate_file", read_rate_file, METH_O, "Read and decode a scalar rate file."},
    {"write_rate_file", write_rate_file, METH_VARARGS, "Atomically write a rate file."},
    {"compare_table", compare_table, METH_VARARGS, "Compare table and model predictions."},
    {"sample_table_grid", sample_table_grid, METH_VARARGS, "Sample evenly spaced Cartesian grid indices."},
    {"check_deterministic", check_deterministic, METH_VARARGS, "Check repeated model predictions for determinism."},
    {"is_machine_code", is_machine_code, METH_VARARGS,
     "Whether an IR function runs as machine code on this computer."},
    {"kernel_flags", kernel_flags, METH_VARARGS,
     "The compiler flags for smkov.cpp() functions on this computer."},
    {"cpp_module", cpp_module, METH_VARARGS, "Compile and load an intensity written in C++."},
    {"native_pointer", native_pointer, METH_VARARGS,
     "Wrap the row and points functions of another library."},
    {"cpp_split", cpp_split, METH_VARARGS,
     "Split a C++ expression into bound sum-of-products parts."},
    {"cpp_code_axes", cpp_code_axes, METH_VARARGS, "Solver axis bitmask read by C++ code."},
    {"native_points", native_points, METH_VARARGS, "Evaluate a C++ function at points."},
    {"validate_cpp_names", validate_cpp_names, METH_VARARGS,
     "Validate data and parameter C++ identifiers."},
    {"simd_available", simd_available, METH_NOARGS,
     "Whether C++ functions are compiled with SIMD instructions on this computer."},
    {"fit_glm", fit_glm, METH_VARARGS, "Fit a GLM on structured design blocks."},
    {"predict_glm", predict_glm, METH_VARARGS, "Evaluate a fitted GLM on design blocks."},
    {"predict_glm_terms", predict_glm_terms, METH_VARARGS,
     "The contribution of each term to the linear predictor."},
    {"spline_basis", spline_basis, METH_VARARGS, "The design columns of a spline."},
    {"spline_polynomial", spline_polynomial, METH_VARARGS,
     "The polynomial pieces of a spline's columns."},
    {"expand_interaction", expand_interaction, METH_VARARGS,
     "The design columns of an interaction of any terms."},
    {"read_xgboost", read_xgboost, METH_VARARGS, "Read a portable XGBoost model."},
    {"xgboost_json_limit", xgboost_json_limit, METH_NOARGS, "Return the XGBoost model size limit."},
    {"parse_link", parse_link, METH_VARARGS, "The (name, power) of a link."},
    {"state_frame", state_frame, METH_VARARGS, "A long table of state probabilities."},
    {"duration_frame", duration_frame, METH_VARARGS, "A long table of duration probabilities."},
    {"cashflow_frame", cashflow_frame, METH_VARARGS, "A long table of cashflow views."},
    {nullptr, nullptr, 0, nullptr}};

PyModuleDef definition = {PyModuleDef_HEAD_INIT,
                          "smkov._core",
                          "Native smkov engine.",
                          -1,
                          methods,
                          nullptr,
                          nullptr,
                          nullptr,
                          nullptr};

}  // namespace

int add_float(PyObject* module, const char* name, double value) {
  PyObject* number = PyFloat_FromDouble(value);
  if (number == nullptr) {
    return -1;
  }
  const int status = PyModule_AddObjectRef(module, name, number);
  Py_DECREF(number);
  return status;
}

Ref to_python(std::shared_ptr<double> values, std::size_t size) {
  auto* type = reinterpret_cast<PyTypeObject*>(buffer_type);
  const auto allocate = reinterpret_cast<allocfunc>(PyType_GetSlot(type, Py_tp_alloc));
  Ref object(allocate(type, 0));
  auto* buffer = reinterpret_cast<BufferObject*>(object.get());
  buffer->values = nullptr;
  buffer->values = new std::shared_ptr<double>(std::move(values));
  buffer->size = static_cast<Py_ssize_t>(size);
  return object;
}

Ref to_python(std::vector<double> values) {
  const auto owner = std::make_shared<std::vector<double>>(std::move(values));
  return to_python(std::shared_ptr<double>(owner, owner->data()), owner->size());
}

int add_buffer_type(PyObject* module) {
  PyType_Slot slots[] = {{Py_tp_dealloc, reinterpret_cast<void*>(buffer_dealloc)},
                         {Py_bf_getbuffer, reinterpret_cast<void*>(buffer_get)},
                         {0, nullptr}};
  PyType_Spec spec = {"smkov._core.Buffer", sizeof(BufferObject), 0,
                      Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION, slots};
  buffer_type = PyType_FromSpec(&spec);
  if (buffer_type == nullptr) {
    return -1;
  }
  return PyModule_AddObjectRef(module, "Buffer", buffer_type);
}

}  // namespace smkov_python

PyMODINIT_FUNC PyInit__core() {
  PyObject* module = PyModule_Create(&smkov_python::definition);
  if (module != nullptr &&
      (smkov_python::add_buffer_type(module) != 0 ||
       PyModule_AddIntConstant(module, "INTERVAL_LOWER_BOUND", smkov::math::kIntervalLowerBound) !=
           0 ||
       PyModule_AddIntConstant(module, "INTERVAL_NAN_LAST", smkov::math::kIntervalNanLast) != 0 ||
       PyModule_AddStringConstant(module, "BUILD_COMPILER", SMKOV_BUILD_COMPILER) != 0)) {
    Py_DECREF(module);
    return nullptr;
  }
  return module;
}
