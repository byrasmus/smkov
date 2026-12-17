// Language-independent C++ source generation for runtime-compiled and
// precompiled smkov native user modules (`sm_cpp()`, specialized XGBoost).

#ifndef SMKOV_MODULE_MODULE_SOURCE_H
#define SMKOV_MODULE_MODULE_SOURCE_H

#include <smkov/base/error.h>
#include <smkov/ir/cpp_split.h>

#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace smkov {
namespace runtime {

struct NativeModuleSpec {
  std::string code;
  std::vector<std::string> data_names;
  std::vector<std::string> param_names;
  std::vector<std::string> includes;
  std::string flags;
  std::string headers_hash;
  bool xgb_specialized = false;
  // The header that defines the plugin interface: R's adds its pointer helpers to the engine's.
  std::string plugin_header = "smkov_plugin.h";
};

namespace detail {

inline bool ms_is_space(unsigned char ch) {
  return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\f' || ch == '\v';
}

inline bool ms_is_ident(unsigned char ch) {
  return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') ||
         ch == '_';
}

inline std::string ms_trim(std::string_view sv) {
  std::size_t a = 0;
  while (a < sv.size() && ms_is_space(static_cast<unsigned char>(sv[a])))
    ++a;
  std::size_t b = sv.size();
  while (b > a && ms_is_space(static_cast<unsigned char>(sv[b - 1])))
    --b;
  return std::string(sv.substr(a, b - a));
}

inline bool ms_contains_word(std::string_view text, std::string_view word) {
  std::size_t pos = 0;
  while ((pos = text.find(word, pos)) != std::string_view::npos) {
    const bool left_ok = pos == 0 || !ms_is_ident(static_cast<unsigned char>(text[pos - 1]));
    const std::size_t end = pos + word.size();
    const bool right_ok = end == text.size() || !ms_is_ident(static_cast<unsigned char>(text[end]));
    if (left_ok && right_ok)
      return true;
    pos += 1;
  }
  return false;
}

// The code without its comments. Text in quotes stays as it is.
inline std::string ms_without_comments(std::string_view code) {
  std::string out;
  char quote = '\0';
  for (std::size_t i = 0; i < code.size(); ++i) {
    const char c = code[i];
    const char next = i + 1 < code.size() ? code[i + 1] : '\0';
    if (quote != '\0') {
      out += c;
      if (c == '\\' && next != '\0')
        out += code[++i];
      else if (c == quote)
        quote = '\0';
    } else if (c == '/' && (next == '/' || next == '*')) {
      const bool line = next == '/';
      const std::size_t end = code.find(line ? "\n" : "*/", i + 2);
      if (end == std::string_view::npos)
        break;
      out += line ? '\n' : ' ';
      i = line ? end : end + 1;
    } else {
      if (c == '"' ||
          (c == '\'' && (i == 0 || !ms_is_ident(static_cast<unsigned char>(code[i - 1])))))
        quote = c;
      out += c;
    }
  }
  return out;
}

inline void ms_append(std::vector<std::string>& dst, const std::vector<std::string>& src) {
  dst.insert(dst.end(), src.begin(), src.end());
}

inline std::string ms_join_lines(const std::vector<std::string>& lines) {
  std::size_t total = 0;
  for (const std::string& l : lines)
    total += l.size() + 1;
  std::string out;
  out.reserve(total);
  for (std::size_t i = 0; i < lines.size(); ++i) {
    if (i > 0)
      out.push_back('\n');
    out += lines[i];
  }
  return out;
}

inline std::vector<std::string> ms_simd_call(const NativeModuleSpec& spec, const std::string& width,
                                             bool points) {
  const bool scalar_t = !points && ms_contains_word(spec.code, "treal");
  return {
      "  smkov::detail::" + std::string(points ? "points" : "row") + "_simd" +
          (scalar_t ? "_t" : "") + "<" + width + ">(",
      "      [x, par](auto tt, auto dd) __attribute__((always_inline)) {",
      "        return sm_user::eval(tt, dd, x, par);",
      "      }, t, d, n, out);",
  };
}

struct ScalarCalls {
  std::vector<std::string> row;
  std::vector<std::string> points;
};

inline ScalarCalls ms_scalar_calls(const NativeModuleSpec& spec, bool simd_pragma) {
  ScalarCalls out;
  if (spec.xgb_specialized) {
    out.row = {"    sm_user::row(t, d, n, x, par, out);"};
    out.points = {"    sm_user::points(t, d, n, x, par, out);"};
    return out;
  }
  std::vector<std::string> pragma;
  if (simd_pragma) {
    pragma = {"#if defined(_OPENMP) || defined(SMKOV_OPENMP_SIMD)", "#pragma omp simd", "#endif"};
  }
  const std::string indent = simd_pragma ? "  " : "    ";
  const std::string loop = indent + "for (int k = 0; k < n; ++k) out[k] = ";
  ms_append(out.row, pragma);
  out.row.push_back(loop + "sm_user::eval<double>(t, d[k], x, par);");
  ms_append(out.points, pragma);
  out.points.push_back(loop + "sm_user::eval<double>(t[k], d[k], x, par);");
  return out;
}

inline std::vector<std::string> ms_user_block(const NativeModuleSpec& spec) {
  if (spec.xgb_specialized) {
    return {"#include <" + spec.plugin_header + ">", "#include <smkov/xgboost/forest.h>",
            spec.code};
  }
  std::string body = ms_trim(spec.code);
  const std::string plain = ms_without_comments(body);
  if (!ms_contains_word(plain, "return")) {
    body = ms_trim(plain);
    if (!body.empty() && body.back() == ';') {
      body.pop_back();
      while (!body.empty() && ms_is_space(static_cast<unsigned char>(body.back())))
        body.pop_back();
    }
    body = "return (" + body + ");";
  }

  std::vector<std::string> out;
  out.push_back("#include <" + spec.plugin_header + ">");
  ms_append(out, spec.includes);
  out.push_back("namespace {");
  out.push_back("struct sm_user {");
  out.push_back("  template <class real, class treal = real>");
  out.push_back("  static SM_INLINE real eval([[maybe_unused]] const treal t, "
                "[[maybe_unused]] const real d,");
  out.push_back("                             [[maybe_unused]] const double* sm_x,");
  out.push_back("                             [[maybe_unused]] const double* sm_par) {");
  out.push_back("    SM_USING_MATH;");
  for (std::size_t i = 0; i < spec.data_names.size(); ++i) {
    out.push_back("    [[maybe_unused]] const double " + spec.data_names[i] + " = sm_x[" +
                  std::to_string(i) + "];");
  }
  for (std::size_t i = 0; i < spec.param_names.size(); ++i) {
    const std::string& p = spec.param_names[i];
    out.push_back(
        "    [[maybe_unused]] const double* const " + p + "_ = sm_par + static_cast<int>(sm_par[" +
        std::to_string(i) + "]); [[maybe_unused]] const double " + p + " = *" + p +
        "_; [[maybe_unused]] const int " + p + "_len_ = static_cast<int>(sm_par[" +
        std::to_string(i + 1) + "]) - static_cast<int>(sm_par[" + std::to_string(i) + "]);");
  }
  out.push_back("#line 1 \"sm_cpp\"");
  out.push_back(std::move(body));
  out.push_back("  }");
  out.push_back("};");
  out.push_back("}  // namespace");
  return out;
}

inline std::vector<std::string> ms_emit_entry(const std::string& symbol, const std::string& kind,
                                              const std::string& attr,
                                              const std::vector<std::string>& body) {
  const std::string args =
      kind == "row" ? "double t, const double* d" : "const double* t, const double* d";
  std::vector<std::string> out;
  out.push_back("extern \"C\" " + attr + (attr.empty() ? "" : " ") + "void " + symbol + "(" + args +
                ", int n, const double* x, const double* par, double* out) {");
  out.push_back("  try {");
  ms_append(out, body);
  out.push_back("  } catch (...) { smkov::detail::fail_row(out, n); }");
  out.push_back("}");
  return out;
}

}  // namespace detail

// Emit the C++ source for a runtime-compiled native module (sm_user_row and sm_user_points).
inline std::string emit_native_module(const NativeModuleSpec& spec, bool simd) {
  const detail::ScalarCalls scalar =
      !simd ? detail::ms_scalar_calls(spec, true) : detail::ScalarCalls{};
  const std::string entry_attr = spec.xgb_specialized ? "" : "SM_FLATTEN";
  const std::vector<std::string> row =
      simd ? detail::ms_simd_call(spec, "SM_NATIVE_WIDTH", false) : scalar.row;
  const std::vector<std::string> points =
      simd ? detail::ms_simd_call(spec, "SM_NATIVE_WIDTH", true) : scalar.points;

  std::vector<std::string> lines;
  lines.push_back("// smkov sm_cpp module, format 4; simd: " + std::to_string(simd ? 1 : 0) +
                  "; flags: " + spec.flags + "; headers: " + spec.headers_hash);
  detail::ms_append(lines, detail::ms_user_block(spec));
  lines.push_back("// exceptions never leave the module: a failure is reported as NaN results");
  detail::ms_append(lines, detail::ms_emit_entry("sm_user_row", "row", entry_attr, row));
  detail::ms_append(lines, detail::ms_emit_entry("sm_user_points", "points", entry_attr, points));
  return detail::ms_join_lines(lines);
}

// Emit the C++ source for a package-precompiled native module with named entry
// points and optional x86-64 AVX2+FMA runtime-dispatched copies.
inline std::string emit_precompiled_native_module(const std::string& symbol_prefix,
                                                  const NativeModuleSpec& spec, bool simd,
                                                  const std::string& header_mark) {
  const detail::ScalarCalls scalar = detail::ms_scalar_calls(spec, false);
  const std::string entry_attr = spec.xgb_specialized ? "" : "SM_FLATTEN";
  const auto simd_or_scalar = [&](const std::vector<std::string>& simd_body,
                                  const std::vector<std::string>& scalar_body) {
    if (!simd)
      return scalar_body;
    std::vector<std::string> out{"#if SM_HAVE_SIMD"};
    detail::ms_append(out, simd_body);
    out.push_back("#else");
    detail::ms_append(out, scalar_body);
    out.push_back("#endif");
    return out;
  };

  std::vector<std::string> lines;
  if (!header_mark.empty())
    lines.push_back(header_mark);
  lines.push_back("// A compiled part of an intensity or payment (see sm_cpp() in smkov).");
  detail::ms_append(lines, detail::ms_user_block(spec));
  detail::ms_append(lines,
                    detail::ms_emit_entry(
                        symbol_prefix + "_row", "row", entry_attr,
                        simd_or_scalar(detail::ms_simd_call(spec, "SM_NATIVE_WIDTH", false),
                                       scalar.row)));
  detail::ms_append(lines,
                    detail::ms_emit_entry(
                        symbol_prefix + "_points", "points", entry_attr,
                        simd_or_scalar(detail::ms_simd_call(spec, "SM_NATIVE_WIDTH", true),
                                       scalar.points)));
  if (simd) {
    lines.push_back("#if SM_X86_DISPATCH");
    detail::ms_append(lines,
                      detail::ms_emit_entry(symbol_prefix + "_row_avx2", "row",
                                            "__attribute__((target(\"avx2,fma\"), flatten))",
                                            detail::ms_simd_call(spec, "4", false)));
    detail::ms_append(lines,
                      detail::ms_emit_entry(symbol_prefix + "_points_avx2", "points",
                                            "__attribute__((target(\"avx2,fma\"), flatten))",
                                            detail::ms_simd_call(spec, "4", true)));
    lines.push_back("#endif");
  }
  return detail::ms_join_lines(lines);
}

// Whether `name` collides with a C++ keyword, template local, or math helper
// exposed inside generated sm_cpp() / native module bodies.
inline bool is_reserved_cpp_name(std::string_view name) {
  static constexpr std::string_view kReserved[] = {
      "t",     "d",     "real",  "sm_x",   "sm_par",    "sm_user",   "sm_user_row", "double",
      "int",   "auto",  "const", "return", "select",    "exp",       "log",         "log1p",
      "expm1", "sin",   "cos",   "tanh",   "sigmoid",   "softplus",  "sqrt",        "fabs",
      "fmin",  "fmax",  "pow",   "sm_dot", "sm_affine", "indicator", "floor",       "ceil",
      "round", "trunc", "log2",  "log10",  "sm_lookup", "sm_interp"};
  for (std::string_view reserved : kReserved) {
    if (name == reserved)
      return true;
  }
  return false;
}

// Validate `data` and `params` identifiers for user-supplied C++ functions.
inline void validate_cpp_names(const std::vector<std::string>& data,
                               const std::vector<std::string>& params) {
  std::unordered_set<std::string_view> seen;
  seen.reserve(data.size() + params.size());
  const auto check_one = [&](const std::string& name) {
    if (!is_valid_cpp_identifier(name)) {
      fail("'%s' is not a valid C++ identifier.", name.c_str());
    }
    if (is_reserved_cpp_name(name)) {
      fail("'%s' is reserved in C++ functions; use another name.", name.c_str());
    }
    if (!seen.insert(name).second) {
      fail("The names in data and params must be unique.");
    }
  };
  for (const std::string& name : data) {
    check_one(name);
  }
  for (const std::string& name : params) {
    check_one(name);
  }
}

}  // namespace runtime
}  // namespace smkov

#endif  // SMKOV_MODULE_MODULE_SOURCE_H
