// Portable XGBoost model binding for the Python projection frontend.
#include "python_support.h"
#include "smkov/runtime/xgboost_model.h"
#include "smkov/xgboost_json.h"

namespace smkov_python {

namespace xgb = smkov::xgboost;
using ForestHandle = std::shared_ptr<const xgb::BuiltForest>;

namespace {

Ref strings(const std::vector<std::string>& values) {
  Ref out(PyTuple_New(static_cast<Py_ssize_t>(values.size())));
  for (std::size_t i = 0; i < values.size(); ++i)
    set_item(out.get(), i, Ref(PyUnicode_FromString(values[i].c_str())));
  return out;
}

Ref jax_nodes(const xgb::SavedForest& saved) {
  const auto& packed = saved.packed;
  const std::size_t size = packed.nodes.size();
  std::vector<double> feature(size), left(size), right(size), default_left(size), value(size);
  for (std::size_t i = 0; i < size; ++i) {
    const xgb::Node& node = packed.nodes[i];
    const bool leaf = node.feature == xgb::kLeaf;
    feature[i] = leaf ? -1.0 : node.feature;
    left[i] = node.left;
    right[i] = node.right;
    default_left[i] = !leaf && node.missing == node.left ? 1.0 : 0.0;
    value[i] =
        leaf ? static_cast<double>(node.value) : smkov::detail::xgb_double_threshold(node.value);
  }
  Ref out(PyTuple_New(7));
  set_item(out.get(), 0,
           Ref(PyFloat_FromDouble(xgb::initial_score(saved.base_score, saved.log_link))));
  set_item(out.get(), 1, to_python(std::vector<double>(packed.roots.begin(), packed.roots.end())));
  std::size_t next = 2;
  for (auto* column : {&feature, &left, &right, &default_left, &value})
    set_item(out.get(), next++, to_python(std::move(*column)));
  return out;
}

}  // namespace

PyObject* xgboost_json_limit(PyObject*, PyObject*) noexcept {
  return PyLong_FromSize_t(xgb::kMaxModelJsonBytes);
}

PyObject* read_xgboost(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    char* bytes = nullptr;
    Py_ssize_t size = 0;
    if (PyBytes_AsStringAndSize(parts[0], &bytes, &size) != 0)
      throw PythonError{};
    const TupleView overrides(parts[1]);
    std::vector<std::string> features;
    for (std::size_t i = 0; i < overrides.size(); ++i)
      features.push_back(to_string(overrides[i]));
    const std::string label = to_string(parts[2]);
    const auto saved = xgb::read_saved_json({bytes, static_cast<std::size_t>(size)},
                                            std::move(features), label.c_str());
    auto owner = std::make_unique<ForestHandle>(std::make_shared<xgb::BuiltForest>(
        xgb::build_forest(saved.packed, saved.features, saved.base_score, saved.log_link, false)));
    Ref columns = strings((*owner)->data_names);
    Ref capsule(PyCapsule_New(owner.get(), kXgboostCapsule, [](PyObject* object) {
      delete static_cast<ForestHandle*>(PyCapsule_GetPointer(object, kXgboostCapsule));
    }));
    owner.release();
    Ref names = strings(saved.features);
    Ref nodes = jax_nodes(saved);
    return Ref(Py_BuildValue("(sOOOiiO)", saved.objective.c_str(), names.get(), capsule.get(),
                             columns.get(), saved.log_link, saved.needs_baseline, nodes.get()));
  });
}

smkov::model::Function read_xgboost_binding(PyObject* object, int individuals) {
  const TupleView parts(object);
  const auto* handle = static_cast<ForestHandle*>(PyCapsule_GetPointer(parts[0], kXgboostCapsule));
  if (handle == nullptr)
    throw PythonError{};
  const TupleView data(parts[1]);
  std::vector<ArrayView<double>> views;
  std::vector<const double*> columns;
  views.reserve(data.size());
  for (std::size_t i = 0; i < data.size(); ++i) {
    views.emplace_back(data[i]);
    if (views.back().size() != static_cast<std::size_t>(individuals))
      smkov::fail("Each XGBoost data column must have one value per individual.");
    columns.push_back(views.back().data());
  }
  const TupleView options(parts[2]);
  return smkov::model::bind_xgboost(*handle, columns, individuals, to_double(options[0]),
                                    to_int(options[1]));
}

}  // namespace smkov_python
