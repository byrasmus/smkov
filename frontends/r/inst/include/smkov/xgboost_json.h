// Read the stable XGBoost JSON model format without a training runtime.
#ifndef SMKOV_XGBOOST_JSON_H
#define SMKOV_XGBOOST_JSON_H

#include "xgboost/detail/xgboost_forest_pack.h"
#include "xgboost/detail/xgboost_json_reader.h"

namespace smkov::xgboost {

inline constexpr std::size_t kMaxModelJsonBytes = 128u * 1024u * 1024u;

struct SavedForest {
  Packed packed;
  std::vector<std::string> features;
  std::string objective;
  double base_score;
  bool log_link;
  bool needs_baseline;
};

namespace detail {

inline int model_count(const ModelJson& doc, ModelJson::Id id, const char* name,
                       const char* label) {
  const auto text = doc.raw(id);
  int value = 0;
  if (!text.empty()) {
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() && value >= 0)
      return value;
  }
  fail("%s: invalid %s.", label, name);
}

inline int optional_model_count(const ModelJson& doc, ModelJson::Id id, const char* name,
                                const char* label) {
  return id == ModelJson::kAbsent ? 1 : model_count(doc, id, name, label);
}

inline std::vector<double> tree_numbers(const ModelJson& doc, ModelJson::Id id, int count,
                                        const char* field, const char* label, bool flags = false) {
  const auto tokens = doc.array(id, field);
  if (tokens.size() != static_cast<std::size_t>(count))
    fail("%s: invalid %s array; expected %d entries.", label, field, count);
  std::vector<double> numbers;
  numbers.reserve(tokens.size());
  for (const auto token : tokens) {
    const auto kind = doc.kind(token);
    const bool numeric = kind == '-' || (kind >= '0' && kind <= '9');
    const double value =
        flags && (kind == 't' || kind == 'f')
            ? static_cast<double>(kind == 't')
            : (numeric ? json_double(doc.raw(token)) : std::numeric_limits<double>::quiet_NaN());
    if (!std::isfinite(value) || (flags && value != 0 && value != 1))
      fail("%s: the numbers in %s must be valid and finite.", label, field);
    numbers.push_back(value);
  }
  return numbers;
}

struct SavedTree {
  std::vector<double> left;
  std::vector<double> right;
  std::vector<double> feature;
  std::vector<double> missing_left;
  std::vector<double> values;
  int deleted;

  Tree view() const {
    return {left.data(),    right.data(),
            feature.data(), missing_left.data(),
            values.data(),  static_cast<int>(left.size()),
            deleted};
  }
};

inline SavedTree read_saved_tree(const ModelJson& doc, ModelJson::Id tree, const char* label) {
  const auto meta = doc.field(tree, "tree_param");
  const int count = model_count(doc, doc.field(meta, "num_nodes"), "num_nodes", label);
  const int deleted = model_count(doc, doc.field(meta, "num_deleted"), "num_deleted", label);
  if (optional_model_count(doc, doc.field(meta, "size_leaf_vector"), "size_leaf_vector", label) > 1)
    fail("%s: only scalar leaves are supported.", label);
  const auto categories = doc.field(tree, "categories");
  const auto split = doc.field(tree, "split_type");
  if ((categories != ModelJson::kAbsent && !doc.array(categories, "categories").empty()) ||
      (split != ModelJson::kAbsent && [&] {
        const auto types = tree_numbers(doc, split, count, "split_type", label);
        return std::any_of(types.begin(), types.end(), [](double type) { return type != 0; });
      }()))
    fail("%s: categorical splits are unsupported.", label);
  const auto values = [&](const char* field, bool flags = false) {
    return tree_numbers(doc, doc.field(tree, field), count, field, label, flags);
  };
  SavedTree out{values("left_children"),      values("right_children"),   values("split_indices"),
                values("default_left", true), values("split_conditions"), deleted};
  for (double value : out.values) {
    if (std::fabs(value) >= kFloatLimit)
      fail("%s: the numbers in split_conditions must be finite float32 values.", label);
  }
  return out;
}

}  // namespace detail

// Feature overrides name the inputs in the fitted model's column order.
inline SavedForest read_saved_json(std::string_view bytes, std::vector<std::string> features = {},
                                   const char* label = "XGBoost model") {
  if (bytes.size() > kMaxModelJsonBytes)
    fail("%s: the JSON model exceeds the size limit.", label);
  const detail::ModelJson doc(bytes, label);
  const auto learner = doc.field(0, "learner");
  const auto booster = doc.field(learner, "gradient_booster");
  if (doc.raw(doc.field(booster, "name")) != "gbtree")
    fail("%s: the booster must be 'gbtree'.", label);
  const auto objective_id = doc.field(doc.field(learner, "objective"), "name");
  const std::string objective = doc.string(objective_id);
  const bool cox = objective == "survival:cox";
  const bool log_link = cox || objective == "count:poisson";
  if (!log_link && objective != "reg:squarederror")
    fail(
        "%s: the objective '%s' is not supported. Use count:poisson, reg:squarederror or "
        "survival:cox.",
        label, objective.c_str());

  const auto parameters = doc.field(learner, "learner_model_param");
  const auto count = [&](const char* name) {
    return detail::model_count(doc, doc.field(parameters, name), name, label);
  };
  if (count("num_class") != 0 ||
      detail::optional_model_count(doc, doc.field(parameters, "num_target"), "num_target", label) !=
          1)
    fail("%s: only models with one output are supported.", label);
  const int feature_count = count("num_feature");
  if (features.empty()) {
    const auto names = doc.field(learner, "feature_names");
    if (names != detail::ModelJson::kAbsent) {
      for (auto name : doc.array(names, "feature_names"))
        features.push_back(doc.string(name));
    }
  }
  if (feature_count < 1 || features.size() != static_cast<std::size_t>(feature_count) ||
      std::any_of(features.begin(), features.end(), [](const auto& name) { return name.empty(); }))
    fail("%s: give the names of its %d features in model order (%d input name(s)).", label,
         feature_count, feature_count);

  auto base_text = doc.raw(doc.field(parameters, "base_score"));
  if (base_text.size() >= 2 && base_text.front() == '[' && base_text.back() == ']')
    base_text = base_text.substr(1, base_text.size() - 2);
  const double base_score = detail::json_double(base_text);
  check_base_score(base_score, log_link, label);

  const auto model = doc.field(booster, "model");
  const auto trees = doc.array(doc.field(model, "trees"), "trees");
  const auto meta = doc.field(model, "gbtree_model_param");
  const int tree_count = detail::model_count(doc, doc.field(meta, "num_trees"), "num_trees", label);
  if (trees.size() != static_cast<std::size_t>(tree_count))
    fail("%s: the number of trees differs from num_trees.", label);
  const auto info =
      detail::tree_numbers(doc, doc.field(model, "tree_info"), tree_count, "tree_info", label);
  if (std::any_of(info.begin(), info.end(), [](double group) { return group != 0.0; }))
    fail("%s: only models with one output are supported.", label);

  std::vector<detail::SavedTree> stored;
  stored.reserve(trees.size());
  for (std::size_t i = 0; i < trees.size(); ++i) {
    const std::string tree_label = std::string(label) + ": tree " + std::to_string(i);
    stored.push_back(detail::read_saved_tree(doc, trees[i], tree_label.c_str()));
  }
  std::vector<Tree> views;
  views.reserve(stored.size());
  for (const auto& tree : stored)
    views.push_back(tree.view());
  auto packed = pack(views, features, label);
  return {std::move(packed), std::move(features), objective, base_score, log_link, cox};
}

}  // namespace smkov::xgboost

#endif  // SMKOV_XGBOOST_JSON_H
