// Small RAII and conversion helpers over the CPython limited API.

#ifndef SMKOV_PYTHON_SUPPORT_H
#define SMKOV_PYTHON_SUPPORT_H

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <smkov/base/error.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace smkov::model {
struct Function;
}

namespace smkov_python {

// Thrown when a CPython call failed and the Python error indicator is set.
struct PythonError {};

// An owned reference. Construct it from a new reference; null throws.
class Ref {
 public:
  Ref() = default;
  explicit Ref(PyObject* owned) : object_(owned) {
    if (owned == nullptr) {
      throw PythonError{};
    }
  }
  Ref(Ref&& other) noexcept : object_(std::exchange(other.object_, nullptr)) {}
  Ref& operator=(Ref&& other) noexcept {
    std::swap(object_, other.object_);
    return *this;
  }
  Ref(const Ref&) = delete;
  Ref& operator=(const Ref&) = delete;
  ~Ref() {
    Py_XDECREF(object_);
  }

  PyObject* get() const {
    return object_;
  }
  PyObject* release() {
    return std::exchange(object_, nullptr);
  }

 private:
  PyObject* object_ = nullptr;
};

[[noreturn]] inline void raise_type_error(const char* message) {
  PyErr_SetString(PyExc_TypeError, message);
  throw PythonError{};
}

// Borrowed element access to the tuples that the Python layer builds.
class TupleView {
 public:
  explicit TupleView(PyObject* object) : object_(object) {
    if (object == nullptr || !PyTuple_Check(object)) {
      raise_type_error("internal: the native module expected a tuple");
    }
  }

  std::size_t size() const {
    return static_cast<std::size_t>(PyTuple_Size(object_));
  }
  PyObject* operator[](std::size_t index) const {
    PyObject* item = PyTuple_GetItem(object_, static_cast<Py_ssize_t>(index));
    if (item == nullptr) {
      throw PythonError{};
    }
    return item;
  }

 private:
  PyObject* object_;
};

inline bool is_none(PyObject* object) {
  return object == Py_None;
}

inline double to_double(PyObject* object) {
  const double value = PyFloat_AsDouble(object);
  if (value == -1.0 && PyErr_Occurred() != nullptr) {
    throw PythonError{};
  }
  return value;
}

inline int to_int(PyObject* object) {
  const long value = PyLong_AsLong(object);
  if (value == -1 && PyErr_Occurred() != nullptr) {
    throw PythonError{};
  }
  if (value < INT32_MIN || value > INT32_MAX) {
    PyErr_SetString(PyExc_OverflowError, "An integer argument exceeds 32 bits.");
    throw PythonError{};
  }
  return static_cast<int>(value);
}

inline bool to_bool(PyObject* object) {
  const int value = PyObject_IsTrue(object);
  if (value < 0) {
    throw PythonError{};
  }
  return value != 0;
}

inline std::string to_string(PyObject* object) {
  Py_ssize_t size = 0;
  const char* text = PyUnicode_AsUTF8AndSize(object, &size);
  if (text == nullptr) {
    throw PythonError{};
  }
  return std::string(text, static_cast<std::size_t>(size));
}

// A borrowed contiguous one-dimensional array. `T` is double or std::int32_t.
template <class T>
class ArrayView {
 public:
  explicit ArrayView(PyObject* object) {
    if (PyObject_GetBuffer(object, &view_, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) != 0) {
      throw PythonError{};
    }
    held_ = true;
    if (view_.ndim != 1 || view_.itemsize != static_cast<Py_ssize_t>(sizeof(T)) ||
        !matches_format(view_.format)) {
      release();
      raise_type_error("internal: the native module expected a one-dimensional array");
    }
  }
  ArrayView(ArrayView&& other) noexcept
      : view_(other.view_), held_(std::exchange(other.held_, false)) {}
  ArrayView(const ArrayView&) = delete;
  ArrayView& operator=(const ArrayView&) = delete;
  ArrayView& operator=(ArrayView&&) = delete;
  ~ArrayView() {
    release();
  }

  const T* data() const {
    return static_cast<const T*>(view_.buf);
  }
  std::size_t size() const {
    return static_cast<std::size_t>(view_.len) / sizeof(T);
  }
  std::vector<T> copy() const {
    return size() == 0 ? std::vector<T>{} : std::vector<T>(data(), data() + size());
  }

 private:
  static bool matches_format(const char* format) {
    if (format == nullptr || format[0] == '\0' || format[1] != '\0') {
      return false;
    }
    return sizeof(T) == sizeof(double) ? format[0] == 'd' : format[0] == 'i' || format[0] == 'l';
  }
  void release() {
    if (held_) {
      PyBuffer_Release(&view_);
      held_ = false;
    }
  }

  Py_buffer view_{};
  bool held_ = false;
};

// Releases the interpreter lock while the engine runs.
class AllowThreads {
 public:
  AllowThreads() : state_(PyEval_SaveThread()) {}
  ~AllowThreads() {
    PyEval_RestoreThread(state_);
  }
  AllowThreads(const AllowThreads&) = delete;
  AllowThreads& operator=(const AllowThreads&) = delete;

  // Runs pending signal handlers, so that Ctrl-C stops a long solve.
  void check_signals() {
    PyEval_RestoreThread(state_);
    const int failed = PyErr_CheckSignals();
    state_ = PyEval_SaveThread();
    if (failed != 0) {
      throw PythonError{};
    }
  }

  // Temporarily re-acquires the GIL on the calling thread to run a Python callback.
  template <class F>
  void with_gil(F&& fn) {
    PyEval_RestoreThread(state_);
    try {
      fn();
    } catch (...) {
      state_ = PyEval_SaveThread();
      throw;
    }
    state_ = PyEval_SaveThread();
  }

 private:
  PyThreadState* state_;
};

inline void set_item(PyObject* tuple, std::size_t index, Ref value) {
  if (PyTuple_SetItem(tuple, static_cast<Py_ssize_t>(index), value.release()) != 0) {
    throw PythonError{};
  }
}

// Builds a tuple whose element i is make(i).
template <class Make>
Ref make_tuple(std::size_t size, Make&& make) {
  Ref tuple(PyTuple_New(static_cast<Py_ssize_t>(size)));
  for (std::size_t i = 0; i < size; ++i) {
    set_item(tuple.get(), i, make(i));
  }
  return tuple;
}

inline Ref to_python(const std::string& text) {
  return Ref(PyUnicode_FromStringAndSize(text.data(), static_cast<Py_ssize_t>(text.size())));
}

inline void set_entry(const Ref& dict, const char* key, Ref value) {
  if (PyDict_SetItemString(dict.get(), key, value.get()) != 0) {
    throw PythonError{};
  }
}

// Moves engine results into a Python object that exposes them as a writable
// one-dimensional float64 buffer without copying.
Ref to_python(std::shared_ptr<double> values, std::size_t size);
Ref to_python(std::vector<double> values);
int add_buffer_type(PyObject* module);
int add_float(PyObject* module, const char* name, double value);

// Runs a module function and translates C++ exceptions to Python ones.
template <class Body>
PyObject* translate_errors(Body&& body) noexcept {
  try {
    return body().release();
  } catch (const PythonError&) {
    return nullptr;
  } catch (const smkov::error& failure) {
    PyErr_SetString(PyExc_ValueError, failure.what());
  } catch (const std::bad_alloc&) {
    PyErr_NoMemory();
  } catch (const std::exception& failure) {
    PyErr_SetString(PyExc_RuntimeError, failure.what());
  } catch (...) {
    PyErr_SetString(PyExc_RuntimeError, "internal: unknown native error");
  }
  return nullptr;
}

PyObject* solve(PyObject* module, PyObject* args) noexcept;
PyObject* describe(PyObject* module, PyObject* args) noexcept;
PyObject* prepare_projection(PyObject* module, PyObject* args) noexcept;
PyObject* default_threads(PyObject* module, PyObject* args) noexcept;
PyObject* devices(PyObject* module, PyObject* args) noexcept;
PyObject* horizon_steps(PyObject* module, PyObject* args) noexcept;
PyObject* ir_function(PyObject* module, PyObject* args) noexcept;
PyObject* rate_limits(PyObject*, PyObject*) noexcept;
PyObject* encode_rate(PyObject*, PyObject*) noexcept;
PyObject* encode_rate_network(PyObject*, PyObject*) noexcept;
PyObject* is_json_file(PyObject*, PyObject*) noexcept;
PyObject* read_rate_file(PyObject*, PyObject*) noexcept;
PyObject* write_rate_file(PyObject*, PyObject*) noexcept;
PyObject* is_machine_code(PyObject* module, PyObject* args) noexcept;
PyObject* fit_glm(PyObject* module, PyObject* args) noexcept;
PyObject* predict_glm(PyObject* module, PyObject* args) noexcept;
PyObject* predict_glm_terms(PyObject* module, PyObject* args) noexcept;
PyObject* spline_basis(PyObject* module, PyObject* args) noexcept;
PyObject* spline_polynomial(PyObject* module, PyObject* args) noexcept;
PyObject* expand_interaction(PyObject* module, PyObject* args) noexcept;
inline constexpr const char* kXgboostCapsule = "smkov.XGBoost";
PyObject* read_xgboost(PyObject* module, PyObject* args) noexcept;
PyObject* xgboost_json_limit(PyObject* module, PyObject* args) noexcept;
smkov::model::Function read_xgboost_binding(PyObject* object, int individuals);
PyObject* kernel_flags(PyObject* module, PyObject* args) noexcept;
inline constexpr const char* kNativeCapsule = "smkov.NativeFunction";
PyObject* cpp_module(PyObject* module, PyObject* args) noexcept;
PyObject* native_pointer(PyObject* module, PyObject* args) noexcept;
PyObject* native_points(PyObject* module, PyObject* args) noexcept;
PyObject* validate_cpp_names(PyObject* module, PyObject* args) noexcept;
PyObject* cpp_code_axes(PyObject* module, PyObject* args) noexcept;
PyObject* simd_available(PyObject* module, PyObject* args) noexcept;
PyObject* cpp_split(PyObject* module, PyObject* args) noexcept;
smkov::model::Function read_native_binding(PyObject* object, int individuals);
PyObject* parse_link(PyObject* module, PyObject* args) noexcept;
PyObject* state_frame(PyObject* module, PyObject* args) noexcept;
PyObject* duration_frame(PyObject* module, PyObject* args) noexcept;
PyObject* cashflow_frame(PyObject* module, PyObject* args) noexcept;

}  // namespace smkov_python

#endif  // SMKOV_PYTHON_SUPPORT_H
