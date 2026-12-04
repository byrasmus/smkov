// Forests that were saved by XGBoost.

#include <cstddef>
#include <string>
#include <vector>

#include "python_support.h"
#include "smkov/xgboost/detail/xgboost_forest_pack.h"

namespace smkov_python {

namespace xgb = smkov::xgboost;

// (trees, features, base score, log link, label), where a tree is (left, right, feature,
// default left, value, deleted nodes) as in the saved model.
// Returns the score before the first tree, the root of each tree, and for each distinct node
// its feature (-1 for a leaf), left child, right child, whether a missing value goes left, and
// the threshold or the score. Children come before their parents.
PyObject* pack_forest(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    const TupleView items(parts[0]);
    const int n_features = to_int(parts[1]);
    const double base = to_double(parts[2]);
    const bool log_link = to_bool(parts[3]);
    const std::string label = to_string(parts[4]);
    xgb::check_base_score(base, log_link, label.c_str());
    std::vector<ArrayView<double>> arrays;
    arrays.reserve(5 * items.size());
    std::vector<xgb::Tree> trees(items.size());
    for (std::size_t i = 0; i < items.size(); ++i) {
      const TupleView item(items[i]);
      const std::size_t first = arrays.size();
      for (std::size_t j = 0; j < 5; ++j) {
        arrays.emplace_back(item[j]);
        if (arrays.back().size() != arrays[first].size()) {
          smkov::fail("internal: the node arrays of a tree differ in length.");
        }
      }
      const ArrayView<double>* tree = &arrays[first];
      trees[i] = {tree[0].data(), tree[1].data(), tree[2].data(),
                  tree[3].data(), tree[4].data(), static_cast<int>(tree[0].size()),
                  to_int(item[5])};
    }
    std::vector<int> features(static_cast<std::size_t>(n_features));
    for (int f = 0; f < n_features; ++f) {
      features[static_cast<std::size_t>(f)] = f;
    }
    const xgb::Packed packed = xgb::pack(trees, features.data(), n_features, label.c_str());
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
    set_item(out.get(), 0, Ref(PyFloat_FromDouble(xgb::initial_score(base, log_link))));
    set_item(out.get(), 1,
             to_python(std::vector<double>(packed.roots.begin(), packed.roots.end())));
    std::size_t next = 2;
    for (auto* column : {&feature, &left, &right, &default_left, &value}) {
      set_item(out.get(), next++, to_python(std::move(*column)));
    }
    return out;
  });
}

}  // namespace smkov_python
