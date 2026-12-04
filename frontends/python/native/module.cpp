// The smkov._core extension module: method table and the result buffer type.

#include "python_support.h"

namespace smkov_python {
namespace {

struct BufferObject {
  PyObject_HEAD std::vector<double>* values;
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
  view->buf = buffer->values->data();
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

PyMethodDef methods[] = {
    {"solve", solve, METH_VARARGS, "Solve a model given as names, IR nodes and arrays."},
    {"default_threads", default_threads, METH_NOARGS,
     "All processors, or the limit that OMP_NUM_THREADS and OMP_THREAD_LIMIT set."},
    {"is_machine_code", is_machine_code, METH_VARARGS,
     "Whether an IR function runs as machine code on this computer."},
    {"fit_glm", fit_glm, METH_VARARGS, "Fit a GLM on structured design blocks."},
    {"predict_glm", predict_glm, METH_VARARGS, "Evaluate a fitted GLM on design blocks."},
    {"parse_link", parse_link, METH_VARARGS, "The (name, power) of a link."},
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

Ref to_python(std::vector<double> values) {
  auto* type = reinterpret_cast<PyTypeObject*>(buffer_type);
  const auto allocate = reinterpret_cast<allocfunc>(PyType_GetSlot(type, Py_tp_alloc));
  Ref object(allocate(type, 0));
  auto* buffer = reinterpret_cast<BufferObject*>(object.get());
  buffer->values = nullptr;
  buffer->values = new std::vector<double>(std::move(values));
  buffer->size = static_cast<Py_ssize_t>(buffer->values->size());
  return object;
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
  if (module != nullptr && smkov_python::add_buffer_type(module) != 0) {
    Py_DECREF(module);
    return nullptr;
  }
  return module;
}
