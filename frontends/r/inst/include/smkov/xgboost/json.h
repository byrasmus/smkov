// Read the stable XGBoost JSON model format without a training runtime.

#ifndef SMKOV_XGBOOST_JSON_H
#define SMKOV_XGBOOST_JSON_H

#include <smkov/base/error.h>
#include <smkov/xgboost/forest.h>

#include <charconv>
#include <cstdint>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace smkov::xgboost::detail {

class ModelJson {
 public:
  using Id = std::uint32_t;
  static constexpr Id kAbsent = static_cast<Id>(-1);

  ModelJson(std::string_view bytes, const char* label) : bytes_(bytes), label_(label) {
    value(0);
    whitespace();
    if (pos_ != bytes_.size())
      malformed();
  }

  Id field(Id id, std::string_view key) const {
    if (kind(id) != '{')
      invalid("expected a saved model from Booster.save_model() or xgb.save() in JSON format");
    Id found = kAbsent;
    for (Id child = id + 1; child < tokens_[id].next;) {
      const Id value = child + 1;
      if (raw(child) == key ||
          (raw(child).find('\\') != std::string_view::npos && string(child) == key)) {
        if (found != kAbsent)
          invalid("repeated JSON model field");
        found = value;
      }
      child = tokens_[value].next;
    }
    return found;
  }

  std::vector<Id> array(Id id, const char* name) const {
    if (kind(id) != '[')
      fail("%s: invalid %s array.", label_, name);
    std::vector<Id> out;
    for (Id child = id + 1; child < tokens_[id].next; child = tokens_[child].next)
      out.push_back(child);
    return out;
  }

  char kind(Id id) const {
    return id == kAbsent ? '\0' : bytes_[tokens_[id].begin];
  }

  std::string_view raw(Id id) const {
    if (id == kAbsent)
      return {};
    const Token& token = tokens_[id];
    if (kind(id) == '"')
      return bytes_.substr(token.begin + 1, token.end - token.begin - 2);
    return bytes_.substr(token.begin, token.end - token.begin);
  }

  std::string string(Id id) const {
    if (kind(id) != '"')
      invalid("expected a JSON string");
    const auto text = raw(id);
    std::string out;
    for (std::size_t i = 0; i < text.size(); ++i) {
      const char ch = text[i];
      if (ch != '\\') {
        out.push_back(ch);
        continue;
      }
      const char escape = text[++i];
      if (escape == 'u') {
        unsigned code = hex4(text.substr(i + 1, 4));
        i += 4;
        if (code >= 0xd800 && code <= 0xdbff) {
          if (text.substr(i + 1, 2) != "\\u" || i + 6 >= text.size())
            invalid("invalid unicode in model name");
          const unsigned low = hex4(text.substr(i + 3, 4));
          if (low < 0xdc00 || low > 0xdfff)
            invalid("invalid unicode in model name");
          code = 0x10000 + ((code - 0xd800) << 10) + low - 0xdc00;
          i += 6;
        }
        if (code == 0 || (code >= 0xdc00 && code <= 0xdfff))
          invalid("invalid unicode in model name");
        utf8(out, code);
      } else {
        constexpr std::string_view escapes = "\"\\/bfnrt";
        out.push_back("\"\\/\b\f\n\r\t"[escapes.find(escape)]);
      }
    }
    return out;
  }

  [[noreturn]] void invalid(const char* reason) const {
    fail("%s: %s.", label_, reason);
  }

 private:
  struct Token {
    Id begin;
    Id end;
    Id next;
  };
  std::string_view bytes_;
  const char* label_;
  std::vector<Token> tokens_;
  std::size_t pos_ = 0;

  [[noreturn]] void malformed() const {
    fail("%s: could not read JSON at byte %llu.", label_,
         static_cast<unsigned long long>(pos_ + 1));
  }
  char peek() const {
    return pos_ < bytes_.size() ? bytes_[pos_] : '\0';
  }
  bool take(char ch) {
    if (pos_ == bytes_.size() || bytes_[pos_] != ch)
      return false;
    ++pos_;
    return true;
  }
  void whitespace() {
    while (peek() == ' ' || peek() == '\n' || peek() == '\r' || peek() == '\t')
      ++pos_;
  }
  static bool digit(char ch) {
    return ch >= '0' && ch <= '9';
  }
  void digits() {
    if (!digit(peek()))
      malformed();
    while (digit(peek()))
      ++pos_;
  }
  void number() {
    take('-');
    if (!take('0'))
      digits();
    if (take('.'))
      digits();
    if (take('e') || take('E')) {
      if (!take('+'))
        take('-');
      digits();
    }
  }
  void quoted() {
    ++pos_;
    while (pos_ < bytes_.size()) {
      if (take('"'))
        return;
      if (take('\\')) {
        if (take('u')) {
          hex4(bytes_.substr(pos_, 4));
          pos_ += 4;
        } else {
          if (std::string_view("\"\\/bfnrt").find(peek()) == std::string_view::npos)
            malformed();
          ++pos_;
        }
      } else if (static_cast<unsigned char>(bytes_[pos_++]) < 0x20) {
        malformed();
      }
    }
    malformed();
  }
  void collection(unsigned depth) {
    const bool object = take('{');
    if (!object)
      ++pos_;
    const char end = object ? '}' : ']';
    whitespace();
    if (take(end))
      return;
    do {
      whitespace();
      if (object) {
        if (peek() != '"')
          malformed();
        value(depth);
        whitespace();
        if (!take(':'))
          malformed();
      }
      value(depth);
      whitespace();
    } while (take(','));
    if (!take(end))
      malformed();
  }
  void value(unsigned depth) {
    if (depth > 64 || tokens_.size() >= 8u * 1024u * 1024u)
      invalid("the JSON model is too complex");
    whitespace();
    const auto id = tokens_.size();
    tokens_.push_back({static_cast<Id>(pos_), 0, 0});
    const char lead = peek();
    if (lead == '{' || lead == '[') {
      collection(depth + 1);
    } else if (lead == '"') {
      quoted();
    } else if (lead == '-' || digit(lead)) {
      number();
    } else {
      const std::string_view literal = lead == 't' ? "true" : lead == 'f' ? "false" : "null";
      if (bytes_.substr(pos_, literal.size()) != literal)
        malformed();
      pos_ += literal.size();
    }
    tokens_[id].end = static_cast<Id>(pos_);
    tokens_[id].next = static_cast<Id>(tokens_.size());
  }
  unsigned hex4(std::string_view text) const {
    unsigned value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value, 16);
    if (text.size() != 4 || parsed.ec != std::errc{} || parsed.ptr != text.data() + 4)
      malformed();
    return value;
  }
  static void utf8(std::string& out, unsigned code) {
    if (code < 0x80) {
      out.push_back(static_cast<char>(code));
      return;
    }
    const unsigned count = code < 0x800 ? 1 : code < 0x10000 ? 2 : 3;
    const unsigned prefix = count == 1 ? 0xc0 : count == 2 ? 0xe0 : 0xf0;
    out.push_back(static_cast<char>(prefix | (code >> (6 * count))));
    for (unsigned i = count; i > 0; --i)
      out.push_back(static_cast<char>(0x80 | ((code >> (6 * (i - 1))) & 0x3f)));
  }
};

inline double json_double(std::string_view text) {
  if (text.empty())
    return std::numeric_limits<double>::quiet_NaN();
  double number = 0;
#if (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11) || defined(_MSC_VER)
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), number);
  if (parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size())
    return number;
#else
  std::istringstream input{std::string(text)};
  input.imbue(std::locale::classic());
  if (input >> number && input.eof())
    return number;
#endif
  return std::numeric_limits<double>::quiet_NaN();
}

}  // namespace smkov::xgboost::detail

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
