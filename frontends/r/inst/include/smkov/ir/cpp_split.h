// Axis-aware top-level expression splitter for user-supplied C++ snippets.
//
// Splits a single C++ expression at top-level `+`, `-`, and `*` into parts
// grouped by the axes they read (individual data columns `b`, time `t`,
// duration `d`), so each part can be evaluated on the smallest grid it needs.
// Operands are never rewritten: each emitted piece is wrapped in parentheses
// verbatim. Constructs the splitter cannot prove safe (statements, comments,
// casts, dereferences, loose operators outside brackets) return std::nullopt
// so the caller keeps the expression whole.

#ifndef SMKOV_IR_CPP_SPLIT_H
#define SMKOV_IR_CPP_SPLIT_H

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <optional>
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

namespace smkov {
namespace runtime {

// Relative tolerance when a split is checked against the expression as
// written: each part rounds on its own, so the bound scales with the summed
// magnitudes of the parts.
inline constexpr double kCppSplitRelTol = 1e-9;

struct CppToken {
  enum Kind { kWhitespace, kNumber, kIdentifier, kOperator };
  Kind kind = kOperator;
  std::size_t start = 0;
  std::size_t end = 0;  // inclusive byte offset
  std::string text;
};

struct CppSplitPart {
  bool is_value = false;
  double value = 0.0;
  std::string text;
};

using CppSplitTerm = std::vector<CppSplitPart>;
using CppSplitResult = std::vector<CppSplitTerm>;

// Tokenize a C++ snippet into whitespace, numeric literals, identifiers
// (including `::`-qualified names), and single-character operators.
inline std::vector<CppToken> tokenize_cpp(std::string_view code) {
  std::vector<CppToken> tokens;
  const std::size_t n = code.size();
  std::size_t i = 0;
  while (i < n) {
    const unsigned char ch = static_cast<unsigned char>(code[i]);
    if (detail::is_ascii_space(ch)) {
      const std::size_t start = i;
      while (i < n && detail::is_ascii_space(static_cast<unsigned char>(code[i]))) {
        ++i;
      }
      tokens.push_back(
          {CppToken::kWhitespace, start, i - 1, std::string(code.substr(start, i - start))});
      continue;
    }
    if (detail::is_ascii_digit(ch) ||
        (ch == '.' && i + 1 < n &&
         detail::is_ascii_digit(static_cast<unsigned char>(code[i + 1])))) {
      const std::size_t start = i;
      if (ch == '.') {
        ++i;
        while (i < n && detail::is_ascii_digit(static_cast<unsigned char>(code[i]))) {
          ++i;
        }
      } else {
        while (i < n && detail::is_ascii_digit(static_cast<unsigned char>(code[i]))) {
          ++i;
        }
        if (i < n && code[i] == '.') {
          ++i;
          while (i < n && detail::is_ascii_digit(static_cast<unsigned char>(code[i]))) {
            ++i;
          }
        }
      }
      if (i < n && (code[i] == 'e' || code[i] == 'E')) {
        std::size_t j = i + 1;
        if (j < n && (code[j] == '+' || code[j] == '-')) {
          ++j;
        }
        std::size_t exp_digits = j;
        while (j < n && detail::is_ascii_digit(static_cast<unsigned char>(code[j]))) {
          ++j;
        }
        if (j > exp_digits) {
          i = j;
        }
      }
      while (i < n && detail::is_ident_char(static_cast<unsigned char>(code[i]))) {
        ++i;
      }
      tokens.push_back(
          {CppToken::kNumber, start, i - 1, std::string(code.substr(start, i - start))});
      continue;
    }
    if (detail::is_ident_start(ch)) {
      const std::size_t start = i;
      while (i < n && detail::is_ident_char(static_cast<unsigned char>(code[i]))) {
        ++i;
      }
      while (i + 2 < n && code[i] == ':' && code[i + 1] == ':' &&
             detail::is_ident_start(static_cast<unsigned char>(code[i + 2]))) {
        i += 2;
        while (i < n && detail::is_ident_char(static_cast<unsigned char>(code[i]))) {
          ++i;
        }
      }
      tokens.push_back(
          {CppToken::kIdentifier, start, i - 1, std::string(code.substr(start, i - start))});
      continue;
    }
    tokens.push_back({CppToken::kOperator, i, i, std::string(1, code[i])});
    ++i;
  }
  return tokens;
}

// Strip C++ comments and string/character literals while preserving line structure,
// so identifier scanning ignores text inside comments or quotes.
namespace detail {

inline std::string strip_cpp_comments_and_literals(std::string_view code) {
  std::string out;
  out.reserve(code.size());
  const std::size_t n = code.size();
  std::size_t i = 0;
  while (i < n) {
    if (code[i] == '/' && i + 1 < n && code[i + 1] == '/') {
      i += 2;
      while (i < n && code[i] != '\n') {
        ++i;
      }
      out.push_back(' ');
      continue;
    }
    if (code[i] == '/' && i + 1 < n && code[i + 1] == '*') {
      i += 2;
      while (i + 1 < n && !(code[i] == '*' && code[i + 1] == '/')) {
        ++i;
      }
      i = (i + 1 < n) ? (i + 2) : n;
      out.push_back(' ');
      continue;
    }
    if (code[i] == '"' || code[i] == '\'') {
      const char quote = code[i++];
      while (i < n && code[i] != quote) {
        if (code[i] == '\\' && i + 1 < n) {
          i += 2;
        } else {
          ++i;
        }
      }
      if (i < n) {
        ++i;
      }
      out.push_back(' ');
      continue;
    }
    out.push_back(code[i++]);
  }
  return out;
}

}  // namespace detail

// Extract all identifier tokens appearing in `code`, ignoring comments and literals.
inline std::vector<std::string> cpp_identifiers(std::string_view code) {
  const std::string stripped = detail::strip_cpp_comments_and_literals(code);
  const std::vector<CppToken> tokens = tokenize_cpp(stripped);
  std::vector<std::string> ids;
  for (const CppToken& tk : tokens) {
    if (tk.kind == CppToken::kIdentifier) {
      ids.push_back(tk.text);
    }
  }
  return ids;
}

// Split a single C++ expression into a sum of products grouped by the axes
// (individual `data` columns, `t`, `d`) read by each piece. Returns
// std::nullopt when the expression cannot or should not be split.
inline std::optional<CppSplitResult> split_cpp_expression(
    std::string_view code, const std::vector<std::string>& data_names) {
  std::string body = detail::trim_ascii(code);
  if (!body.empty() && body.back() == ';') {
    body.pop_back();
    while (!body.empty() && detail::is_ascii_space(static_cast<unsigned char>(body.back()))) {
      body.pop_back();
    }
  }
  if (body.size() >= 6 && body.compare(0, 6, "return") == 0 &&
      (body.size() == 6 || !detail::is_ident_char(static_cast<unsigned char>(body[6])))) {
    body.erase(0, 6);
  }
  if (body.find("//") != std::string::npos || body.find("/*") != std::string::npos) {
    return std::nullopt;
  }

  const std::vector<CppToken> raw_tokens = tokenize_cpp(body);
  std::vector<CppToken> tokens;
  tokens.reserve(raw_tokens.size());
  for (const CppToken& tk : raw_tokens) {
    if (tk.kind != CppToken::kWhitespace) {
      tokens.push_back(tk);
    }
  }
  const std::size_t n = tokens.size();
  if (n == 0) {
    return std::nullopt;
  }

  for (const CppToken& tk : tokens) {
    if (tk.kind == CppToken::kOperator) {
      const char ch = tk.text[0];
      if (!detail::is_allowed_any_op(ch) && !detail::is_allowed_inner_op(ch)) {
        return std::nullopt;
      }
    } else if (tk.kind == CppToken::kIdentifier && detail::is_disallowed_keyword(tk.text)) {
      return std::nullopt;
    }
  }

  std::vector<int> depth(n, 0);
  std::vector<bool> is_open(n, false);
  std::vector<bool> is_close(n, false);
  int cur_depth = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (tokens[i].kind == CppToken::kOperator) {
      const char ch = tokens[i].text[0];
      if (ch == '(' || ch == '[') {
        is_open[i] = true;
        ++cur_depth;
      } else if (ch == ')' || ch == ']') {
        is_close[i] = true;
        --cur_depth;
      }
    }
    if (cur_depth < 0) {
      return std::nullopt;
    }
    depth[i] = cur_depth;
  }
  if (cur_depth != 0) {
    return std::nullopt;
  }

  std::vector<std::size_t> cut;
  std::vector<std::size_t> star;
  std::vector<std::size_t> slash;
  for (std::size_t i = 0; i < n; ++i) {
    const bool is_top = (depth[i] == 0 && !is_close[i]) || (depth[i] == 1 && is_open[i]);
    if (!is_top) {
      continue;
    }
    const bool after_operand =
        i > 0 && (tokens[i - 1].kind == CppToken::kNumber ||
                  tokens[i - 1].kind == CppToken::kIdentifier || is_close[i - 1]);
    if (tokens[i].kind != CppToken::kOperator) {
      if (after_operand) {
        return std::nullopt;
      }
      continue;
    }
    const char ch = tokens[i].text[0];
    if (detail::is_allowed_inner_op(ch)) {
      return std::nullopt;
    }
    if (ch == '+' || ch == '-') {
      if (i + 1 < n && tokens[i + 1].kind == CppToken::kOperator && tokens[i + 1].text[0] == ch &&
          tokens[i + 1].start == tokens[i].end + 1) {
        return std::nullopt;
      }
      if (after_operand) {
        cut.push_back(i);
      }
    } else if (ch == '*') {
      if (!after_operand) {
        return std::nullopt;
      }
      star.push_back(i);
    } else if (ch == '/') {
      slash.push_back(i);
    } else if (ch == '(') {
      if (after_operand && tokens[i - 1].kind != CppToken::kIdentifier) {
        return std::nullopt;
      }
    } else if (ch == '[') {
      if (!after_operand || tokens[i - 1].kind == CppToken::kNumber) {
        return std::nullopt;
      }
    }
  }

  std::unordered_set<std::string_view> data_set;
  data_set.reserve(data_names.size());
  for (const std::string& name : data_names) {
    data_set.insert(name);
  }

  const auto piece = [&](std::size_t from, std::size_t to) -> std::string {
    const std::size_t b0 = tokens[from].start;
    const std::size_t b1 = tokens[to].end;
    return detail::trim_ascii(std::string_view(body).substr(b0, b1 - b0 + 1));
  };

  const auto key_of = [&](std::size_t from, std::size_t to) -> std::string {
    bool has_b = false;
    bool has_t = false;
    bool has_d = false;
    for (std::size_t idx = from; idx <= to; ++idx) {
      if (tokens[idx].kind != CppToken::kIdentifier) {
        continue;
      }
      const std::string_view id = tokens[idx].text;
      if (!has_b && data_set.find(id) != data_set.end()) {
        has_b = true;
      }
      if (id == "t") {
        has_t = true;
      }
      if (id == "d") {
        has_d = true;
      }
    }
    std::string key;
    if (has_b) {
      key.push_back('b');
    }
    if (has_t) {
      key.push_back('t');
    }
    if (has_d) {
      key.push_back('d');
    }
    return key;
  };

  // Bounds use sentinel index `n + 1` at the end, and 1-based offset +1 for
  // simplicity when slicing between cuts.
  std::vector<std::size_t> bounds;
  bounds.reserve(cut.size() + 2);
  bounds.push_back(0);
  for (std::size_t c : cut) {
    bounds.push_back(c + 1);
  }
  bounds.push_back(n + 1);

  std::vector<detail::SplitTerm> terms;
  terms.reserve(bounds.size() - 1);
  for (std::size_t j = 0; j + 1 < bounds.size(); ++j) {
    const std::size_t from1 = bounds[j] + 1;
    const std::size_t to1 = bounds[j + 1] - 1;
    if (from1 > to1) {
      return std::nullopt;
    }
    const std::size_t from = from1 - 1;
    const std::size_t to = to1 - 1;
    bool has_slash = false;
    for (std::size_t sl : slash) {
      if (sl > from && sl < to) {
        has_slash = true;
        break;
      }
    }
    std::vector<std::size_t> fb;
    fb.push_back(from1 - 1);
    if (!has_slash) {
      for (std::size_t st : star) {
        if (st > from && st < to) {
          fb.push_back(st + 1);
        }
      }
    }
    fb.push_back(to1 + 1);

    detail::SplitTerm term;
    term.text = piece(from, to);
    term.key = key_of(from, to);
    term.minus = j > 0 && tokens[bounds[j] - 1].text == "-";
    term.factors.reserve(fb.size() - 1);
    for (std::size_t k = 0; k + 1 < fb.size(); ++k) {
      const std::size_t f_from1 = fb[k] + 1;
      const std::size_t f_to1 = fb[k + 1] - 1;
      if (f_from1 > f_to1) {
        return std::nullopt;
      }
      term.factors.push_back({piece(f_from1 - 1, f_to1 - 1), key_of(f_from1 - 1, f_to1 - 1)});
    }
    terms.push_back(std::move(term));
  }

  std::vector<std::size_t> const_indices;
  std::vector<std::string> group_keys;
  for (std::size_t i = 0; i < terms.size(); ++i) {
    if (terms[i].key.empty()) {
      const_indices.push_back(i);
    } else if (std::find(group_keys.begin(), group_keys.end(), terms[i].key) == group_keys.end()) {
      group_keys.push_back(terms[i].key);
    }
  }
  if (group_keys.empty()) {
    return std::nullopt;
  }

  std::vector<std::vector<std::size_t>> groups(group_keys.size());
  for (std::size_t i = 0; i < terms.size(); ++i) {
    if (terms[i].key.empty()) {
      continue;
    }
    const auto it = std::find(group_keys.begin(), group_keys.end(), terms[i].key);
    groups[static_cast<std::size_t>(it - group_keys.begin())].push_back(i);
  }

  std::vector<std::vector<std::string>> parts_of(groups.size());
  std::vector<bool> one_leaf(groups.size(), false);
  for (std::size_t i = 0; i < groups.size(); ++i) {
    if (groups[i].size() == 1) {
      parts_of[i] = detail::group_product_parts(terms[groups[i][0]]);
      one_leaf[i] = parts_of[i].size() == 1;
    } else {
      one_leaf[i] = true;
    }
  }

  CppSplitResult out;
  if (!const_indices.empty()) {
    std::optional<std::size_t> target_group;
    for (std::size_t i = 0; i < one_leaf.size(); ++i) {
      if (one_leaf[i]) {
        target_group = i;
        break;
      }
    }
    if (target_group) {
      auto& grp = groups[*target_group];
      grp.insert(grp.end(), const_indices.begin(), const_indices.end());
      std::sort(grp.begin(), grp.end());
    } else {
      bool all_literals = true;
      for (std::size_t idx : const_indices) {
        if (!detail::is_plain_number_literal(terms[idx].text)) {
          all_literals = false;
          break;
        }
      }
      if (all_literals) {
        double sum = 0.0;
        for (std::size_t idx : const_indices) {
          const double v = std::strtod(terms[idx].text.c_str(), nullptr);
          sum += terms[idx].minus ? -v : v;
        }
        out.push_back({CppSplitPart{true, sum, ""}});
      } else {
        out.push_back({CppSplitPart{false, 0.0, detail::join_sum_terms(terms, const_indices)}});
      }
    }
  }

  for (std::size_t i = 0; i < groups.size(); ++i) {
    const auto& idx = groups[i];
    if (idx.size() > 1) {
      out.push_back({CppSplitPart{false, 0.0, detail::join_sum_terms(terms, idx)}});
    } else {
      std::vector<std::string> parts = parts_of[i];
      if (terms[idx[0]].minus) {
        parts[0] = "-" + detail::wrap_parens(parts[0]);
      }
      CppSplitTerm out_term;
      out_term.reserve(parts.size());
      for (std::string& part : parts) {
        out_term.push_back(CppSplitPart{false, 0.0, std::move(part)});
      }
      out.push_back(std::move(out_term));
    }
  }

  std::size_t total_parts = 0;
  for (const CppSplitTerm& tm : out) {
    total_parts += tm.size();
  }
  if (total_parts < 2) {
    return std::nullopt;
  }
  return out;
}

inline bool is_valid_cpp_identifier(std::string_view name) {
  if (name.empty() || !detail::is_ident_start(static_cast<unsigned char>(name[0]))) {
    return false;
  }
  for (std::size_t i = 1; i < name.size(); ++i) {
    if (!detail::is_ident_char(static_cast<unsigned char>(name[i]))) {
      return false;
    }
  }
  return true;
}

// Bitmask of solver axes read by `code` (1 = time, 2 = duration, 4 = individual).
inline unsigned cpp_code_axes(std::string_view code, const std::vector<std::string>& data) {
  const auto ids = cpp_identifiers(code);
  const std::unordered_set<std::string> id_set(ids.begin(), ids.end());
  unsigned axes = 0;
  if (id_set.count("t") != 0) {
    axes |= 1u;
  }
  if (id_set.count("d") != 0) {
    axes |= 2u;
  }
  for (const std::string& col : data) {
    if (id_set.count(col) != 0) {
      axes |= 4u;
      break;
    }
  }
  return axes;
}

struct BoundCppSplitPart {
  bool is_value = false;
  double value = 0.0;
  std::string text;
  std::vector<std::string> data;
  std::vector<std::string> params;
  unsigned axes = 0;
};

using BoundCppSplitTerm = std::vector<BoundCppSplitPart>;
using BoundCppSplitResult = std::vector<BoundCppSplitTerm>;

// Split `code` and attach each part's referenced `data`, `params` (matching
// `p` or `p_`), and solver axis bitmask.
inline std::optional<BoundCppSplitResult> split_cpp_parts(
    std::string_view code, const std::vector<std::string>& data,
    const std::vector<std::string>& params) {
  const auto split = split_cpp_expression(code, data);
  if (!split) {
    return std::nullopt;
  }
  BoundCppSplitResult out;
  out.reserve(split->size());
  for (const auto& term : *split) {
    BoundCppSplitTerm bound_term;
    bound_term.reserve(term.size());
    for (const auto& part : term) {
      if (part.is_value) {
        bound_term.push_back(BoundCppSplitPart{true, part.value, "", {}, {}, 0u});
        continue;
      }
      const auto ids = cpp_identifiers(part.text);
      const std::unordered_set<std::string> id_set(ids.begin(), ids.end());
      BoundCppSplitPart bp;
      bp.text = part.text;
      if (id_set.count("t") != 0) {
        bp.axes |= 1u;
      }
      if (id_set.count("d") != 0) {
        bp.axes |= 2u;
      }
      for (const std::string& col : data) {
        if (id_set.count(col) != 0) {
          bp.data.push_back(col);
          bp.axes |= 4u;
        }
      }
      for (const std::string& par : params) {
        if (id_set.count(par) != 0 || id_set.count(par + "_") != 0) {
          bp.params.push_back(par);
        }
      }
      bound_term.push_back(std::move(bp));
    }
    out.push_back(std::move(bound_term));
  }
  return out;
}

}  // namespace runtime
}  // namespace smkov

#endif  // SMKOV_IR_CPP_SPLIT_H
