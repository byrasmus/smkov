// Private character classes, literal checks, and sum/product regrouping used
// by the axis-aware C++ expression splitter (smkov/runtime/cpp_split.h).

#ifndef SMKOV_RUNTIME_DETAIL_CPP_SPLIT_TERMS_H
#define SMKOV_RUNTIME_DETAIL_CPP_SPLIT_TERMS_H

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace smkov {
namespace runtime {

namespace detail {

inline bool is_ascii_space(unsigned char ch) {
  return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\f' || ch == '\v';
}

inline bool is_ascii_digit(unsigned char ch) {
  return ch >= '0' && ch <= '9';
}

inline bool is_ident_start(unsigned char ch) {
  return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch == '_';
}

inline bool is_ident_char(unsigned char ch) {
  return is_ident_start(ch) || is_ascii_digit(ch);
}

inline std::string trim_ascii(std::string_view sv) {
  std::size_t first = 0;
  while (first < sv.size() && is_ascii_space(static_cast<unsigned char>(sv[first]))) {
    ++first;
  }
  std::size_t last = sv.size();
  while (last > first && is_ascii_space(static_cast<unsigned char>(sv[last - 1]))) {
    --last;
  }
  return std::string(sv.substr(first, last - first));
}

inline bool is_allowed_inner_op(char ch) {
  constexpr std::string_view kInnerOps = ",<>=!&|%?:^~.";
  return kInnerOps.find(ch) != std::string_view::npos;
}

inline bool is_allowed_any_op(char ch) {
  constexpr std::string_view kOuter = "+-*/()[]";
  return kOuter.find(ch) != std::string_view::npos;
}

inline bool is_disallowed_keyword(std::string_view word) {
  static const char* const kWords[] = {
      "return",     "if",           "else",        "for",
      "while",      "do",           "throw",       "new",
      "delete",     "sizeof",       "goto",        "switch",
      "case",       "const",        "static_cast", "reinterpret_cast",
      "const_cast", "dynamic_cast",
  };
  for (const char* kw : kWords) {
    if (word == kw) {
      return true;
    }
  }
  return false;
}

inline bool is_plain_number_literal(std::string_view sv) {
  if (sv.empty()) {
    return false;
  }
  std::size_t i = 0;
  bool has_digits = false;
  while (i < sv.size() && is_ascii_digit(static_cast<unsigned char>(sv[i]))) {
    has_digits = true;
    ++i;
  }
  if (i < sv.size() && sv[i] == '.') {
    ++i;
    while (i < sv.size() && is_ascii_digit(static_cast<unsigned char>(sv[i]))) {
      has_digits = true;
      ++i;
    }
  }
  if (!has_digits) {
    return false;
  }
  if (i < sv.size() && (sv[i] == 'e' || sv[i] == 'E')) {
    ++i;
    if (i < sv.size() && (sv[i] == '+' || sv[i] == '-')) {
      ++i;
    }
    std::size_t exp_start = i;
    while (i < sv.size() && is_ascii_digit(static_cast<unsigned char>(sv[i]))) {
      ++i;
    }
    if (i == exp_start) {
      return false;
    }
  }
  return i == sv.size();
}

struct SplitFactor {
  std::string text;
  std::string key;
};

struct SplitTerm {
  std::string text;
  std::string key;
  std::vector<SplitFactor> factors;
  bool minus = false;
};

inline std::string wrap_parens(const std::string& text) {
  return "(" + text + ")";
}

inline std::string join_sum_terms(const std::vector<SplitTerm>& terms,
                                  const std::vector<std::size_t>& indices) {
  std::string out;
  for (std::size_t pos = 0; pos < indices.size(); ++pos) {
    const SplitTerm& tm = terms[indices[pos]];
    if (pos == 0) {
      if (tm.minus) {
        out += "-";
      }
    } else {
      out += tm.minus ? " - " : " + ";
    }
    out += wrap_parens(tm.text);
  }
  return out;
}

inline std::vector<std::string> group_product_parts(const SplitTerm& term) {
  std::vector<std::string> own;
  own.reserve(term.factors.size());
  std::string last;
  for (const SplitFactor& factor : term.factors) {
    if (!factor.key.empty()) {
      last = factor.key;
      own.push_back(factor.key);
    } else {
      own.push_back(last);
    }
  }
  std::string first_non_empty;
  for (const std::string& key : own) {
    if (!key.empty()) {
      first_non_empty = key;
      break;
    }
  }
  for (std::string& key : own) {
    if (key.empty()) {
      key = first_non_empty;
    }
  }

  std::vector<std::string> unique_keys;
  for (const std::string& key : own) {
    if (std::find(unique_keys.begin(), unique_keys.end(), key) == unique_keys.end()) {
      unique_keys.push_back(key);
    }
  }

  std::vector<std::string> parts;
  parts.reserve(unique_keys.size());
  for (const std::string& group : unique_keys) {
    std::string combined;
    for (std::size_t k = 0; k < term.factors.size(); ++k) {
      if (own[k] != group) {
        continue;
      }
      if (!combined.empty()) {
        combined += " * ";
      }
      combined += wrap_parens(term.factors[k].text);
    }
    parts.push_back(std::move(combined));
  }
  return parts;
}

}  // namespace detail

}  // namespace runtime
}  // namespace smkov

#endif  // SMKOV_RUNTIME_DETAIL_CPP_SPLIT_TERMS_H
