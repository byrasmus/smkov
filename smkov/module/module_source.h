// Language-independent C++ source generation for runtime-compiled and
// precompiled smkov modules (`sm_cpp()`, `sm_r()`, specialized XGBoost
// evaluators, and `smkov/fused.h` structure kernels).

#ifndef SMKOV_MODULE_MODULE_SOURCE_H
#define SMKOV_MODULE_MODULE_SOURCE_H

#include <cstddef>
#include <string>
#include <string_view>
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
  bool has_stage = false;
  int stage_count = 0;
  std::vector<bool> stage_duration;
  std::vector<int> ir_node_ids;
  std::vector<int> ir_node_lines;  // 1-based line numbers inside `code`
  std::vector<std::string> ir_node_ops;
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
  while (a < sv.size() && ms_is_space(static_cast<unsigned char>(sv[a]))) {
    ++a;
  }
  std::size_t b = sv.size();
  while (b > a && ms_is_space(static_cast<unsigned char>(sv[b - 1]))) {
    --b;
  }
  return std::string(sv.substr(a, b - a));
}

inline bool ms_contains_word(std::string_view text, std::string_view word) {
  std::size_t pos = 0;
  while ((pos = text.find(word, pos)) != std::string_view::npos) {
    const bool left_ok = pos == 0 || !ms_is_ident(static_cast<unsigned char>(text[pos - 1]));
    const std::size_t end = pos + word.size();
    const bool right_ok = end == text.size() || !ms_is_ident(static_cast<unsigned char>(text[end]));
    if (left_ok && right_ok) {
      return true;
    }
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

inline bool ms_any_true(const std::vector<bool>& v) {
  for (bool b : v) {
    if (b) {
      return true;
    }
  }
  return false;
}

inline void ms_append(std::vector<std::string>& dst, const std::vector<std::string>& src) {
  dst.insert(dst.end(), src.begin(), src.end());
}

inline std::string ms_join_lines(const std::vector<std::string>& lines) {
  std::size_t total = 0;
  for (const std::string& l : lines) {
    total += l.size() + 1;
  }
  std::string out;
  out.reserve(total);
  for (std::size_t i = 0; i < lines.size(); ++i) {
    if (i > 0) {
      out.push_back('\n');
    }
    out += lines[i];
  }
  return out;
}

inline std::vector<std::string> ms_ir_support(std::size_t n) {
  const std::string ns = std::to_string(n);
  return {
      "#include <atomic>",
      "#include <cstdint>",
      "#include <type_traits>",
      "namespace {",
      "std::atomic<bool> sm_ir_armed{false};",
      "std::atomic<std::uint64_t> sm_ir_visits[" + ns + "]{};",
      "std::atomic<std::uint64_t> sm_ir_padding[" + ns + "]{};",
      "template <class Pack> static SM_INLINE int sm_ir_pack_padding(int& remaining) {",
      "  remaining -= Pack::width;",
      "  return remaining < 0 ? -remaining : 0;",
      "}",
      "template <class T> static SM_INLINE void sm_ir_visit(int i, int padding) {",
      "  if (!sm_ir_armed.load(std::memory_order_relaxed)) return;",
      "  if constexpr (std::is_same_v<std::remove_cv_t<T>, double>) {",
      "    sm_ir_visits[i].fetch_add(1, std::memory_order_relaxed);",
      "  } else {",
      "    sm_ir_visits[i].fetch_add(std::remove_cv_t<T>::width, std::memory_order_relaxed);",
      "    if (padding) sm_ir_padding[i].fetch_add(padding, std::memory_order_relaxed);",
      "  }",
      "}",
      "template <class Real, bool Vary, class T> static SM_INLINE T sm_ir_value(int i, int "
      "padding, T value) {",
      "  sm_ir_visit<std::conditional_t<Vary, Real, double>>(i, padding);",
      "  return value;",
      "}",
      "}",
      "extern \"C\" int sm_user_ir_control(double* out, int size) {",
      "  if (size != " + ns + ") return 1;",
      "  if (!out) return sm_ir_armed.exchange(true) ? 1 : 0;",
      "  if (!sm_ir_armed.exchange(false)) return 1;",
      "  for (int i = 0; i < size; ++i) {",
      "    out[i] = static_cast<double>(sm_ir_visits[i].exchange(0));",
      "    out[size + i] = static_cast<double>(sm_ir_padding[i].exchange(0));",
      "  }",
      "  return 0;",
      "}",
  };
}

inline std::vector<std::string> ms_stage_setup(const NativeModuleSpec& spec,
                                               const std::string& time_expr,
                                               const std::string& extra) {
  const std::string cnt = std::to_string(spec.stage_count + 1);
  std::vector<std::string> out;
  out.push_back("    double staged[" + cnt + "];");
  if (!extra.empty()) {
    out.push_back("    const double* rows[" + cnt + "];");
    out.push_back("    int nk;");
  }
  out.push_back("    sm_user::stage(" + time_expr + ", x, par, staged" + extra + ");");
  return out;
}

inline std::vector<std::string> ms_simd_call(const NativeModuleSpec& spec, const std::string& width,
                                             bool points) {
  const bool staged = spec.has_stage;
  const bool duration = ms_any_true(spec.stage_duration);
  const bool counted = !spec.ir_node_ids.empty();
  const bool scalar_t = !points && !counted && ms_contains_word(spec.code, "treal");
  const std::string extra = duration ? ", rows, nk" : "";
  const std::string indent = staged ? "    " : "  ";

  std::vector<std::string> out;
  if (staged) {
    ms_append(out, ms_stage_setup(spec, "t", extra));
  }
  if (counted) {
    out.push_back(indent + "int sm_remaining = n;");
  }
  std::string head = indent + "smkov::detail::" + (points ? "points" : "row") + "_simd" +
                     (scalar_t ? "_t" : "") + "<" + width + (counted ? ", true" : "") + ">(";
  out.push_back(std::move(head));

  std::string cap = indent + "    [x, par";
  if (staged) {
    cap += ", &staged";
  }
  if (duration) {
    cap += ", &rows, nk";
  }
  if (counted) {
    cap += ", &sm_remaining";
  }
  cap += "](auto tt, auto dd) __attribute__((always_inline)) {";
  out.push_back(std::move(cap));

  std::string call = indent + "      return sm_user::eval(tt, dd, x, par";
  if (staged) {
    call += ", staged";
  }
  call += extra;
  if (counted) {
    call += ", sm_ir_pack_padding<decltype(dd)>(sm_remaining)";
  }
  call += ");";
  out.push_back(std::move(call));

  out.push_back(indent + "    }, " + std::string(staged ? "staged[0]" : "t") + ", d, n, out);");
  return out;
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
  if (spec.has_stage) {
    const bool duration = ms_any_true(spec.stage_duration);
    const std::string extra = duration ? ", rows, nk" : "";
    ms_append(out.row, ms_stage_setup(spec, "t", extra));
    out.row.push_back(
        "    for (int k = 0; k < n; ++k) out[k] = sm_user::eval<double>(staged[0], d[k], x, par, "
        "staged" +
        extra + ");");
    out.points.push_back("    for (int k = 0; k < n; ++k) {");
    for (const std::string& line : ms_stage_setup(spec, "t[k]", extra)) {
      out.points.push_back("  " + line);
    }
    out.points.push_back("      out[k] = sm_user::eval<double>(staged[0], d[k], x, par, staged" +
                         extra + ");");
    out.points.push_back("    }");
    return out;
  }
  std::vector<std::string> pragma;
  if (simd_pragma) {
    pragma = {
        "#if defined(_OPENMP) || defined(SMKOV_OPENMP_SIMD)",
        "#pragma omp simd",
        "#endif",
    };
  }
  const std::string indent = simd_pragma ? "  " : "    ";
  const std::string loop = indent + "for (int k = 0; k < n; ++k) out[k] = ";
  ms_append(out.row, pragma);
  out.row.push_back(loop + "sm_user::eval<double>(t, d[k], x, par);");
  ms_append(out.points, pragma);
  out.points.push_back(loop + "sm_user::eval<double>(t[k], d[k], x, par);");
  return out;
}

inline std::vector<std::string> ms_stage_user(const NativeModuleSpec& spec) {
  const int start = static_cast<int>(spec.param_names.size());
  const bool duration = ms_any_true(spec.stage_duration);
  std::vector<std::string> out;
  if (duration) {
    ms_append(out, {
                       "  static SM_INLINE double stage_load(const double* row, "
                       "double k, int nk) {",
                       "    return row ? smkov::math::sm_lookup(row, k, nk) : "
                       "std::numeric_limits<double>::quiet_NaN();",
                       "  }",
                       "#if SM_HAVE_SIMD",
                       "  template <int W>",
                       "  static SM_INLINE smkov::simd::pack<W> stage_load(const double* row, "
                       "const smkov::simd::pack<W>& k, int nk) {",
                       "    using P = smkov::simd::pack<W>;",
                       "    if (!row) return P(std::numeric_limits<double>::quiet_NaN());",
                       "    const double first = k.v[0];",
                       "    if (first >= 0 && first <= nk - W) {",
                       "      const int start = static_cast<int>(first);",
                       "      bool consecutive = first == start;",
                       "      for (int i = 1; i < W; ++i) consecutive &= k.v[i] == start + i;",
                       "      if (consecutive) return P::load(row + start);",
                       "    }",
                       "    return smkov::math::sm_lookup(row, k, nk);",
                       "  }",
                       "  template <int W>",
                       "  static SM_INLINE smkov::simd::dual_pack<W> stage_load(const double* "
                       "row, const smkov::simd::dual_pack<W>& k, int nk) {",
                       "    return smkov::simd::dual_pack<W>(stage_load(row, k.lo, nk), "
                       "stage_load(row, k.hi, nk));",
                       "  }",
                       "#endif",
                   });
  }
  out.push_back(
      std::string("  static SM_INLINE void stage(double n, const double* x, const double* par, ") +
      "double* out" + (duration ? ", const double** rows, int& nk" : "") + ") {");
  out.push_back("    using smkov::math::sm_lookup;");
  out.push_back("    const double* time = par + static_cast<int>(par[" + std::to_string(start) +
                "]);");
  out.push_back("    out[0] = sm_lookup(time + 1, n, static_cast<int>(time[0]));");
  out.push_back("    const double b = x[" + std::to_string(spec.data_names.size()) + "];");
  if (duration) {
    out.push_back("    const double* durations = par + static_cast<int>(par[" +
                  std::to_string(start + spec.stage_count + 1) + "]);");
    out.push_back("    nk = static_cast<int>(durations[0]);");
    out.push_back("    rows[0] = durations + 1;");
    std::string varies = "    constexpr bool varies[] = {";
    for (std::size_t i = 0; i < spec.stage_duration.size(); ++i) {
      if (i > 0) {
        varies += ", ";
      }
      varies += spec.stage_duration[i] ? "true" : "false";
    }
    varies += "};";
    out.push_back(std::move(varies));
  }
  out.push_back("    for (int j = 1; j <= " + std::to_string(spec.stage_count) + "; ++j) {");
  out.push_back("      const double* table = par + static_cast<int>(par[" + std::to_string(start) +
                " + j]);");
  if (duration) {
    ms_append(out, {
                       "      if (varies[j - 1]) {",
                       "        const double offset = n * table[1] + b * table[2];",
                       "        rows[j] = offset >= 0 && offset <= table[0] - nk ? table + 3 + "
                       "static_cast<int>(offset) : nullptr;",
                       "        continue;",
                       "      }",
                   });
  }
  out.push_back(
      "      out[j] = sm_lookup(table + 3, n * table[1] + b * table[2], "
      "static_cast<int>(table[0]));");
  out.push_back("    }");
  out.push_back("  }");
  return out;
}

inline std::vector<std::string> ms_user_block(const NativeModuleSpec& spec) {
  if (spec.xgb_specialized) {
    return {"#include <" + spec.plugin_header + ">", "#include <smkov/xgboost/forest.h>",
            spec.code};
  }
  std::string body = spec.code;
  if (!spec.ir_node_lines.empty()) {
    std::vector<std::string> lines;
    std::size_t pos = 0;
    while (true) {
      const std::size_t nl = body.find('\n', pos);
      if (nl == std::string::npos) {
        lines.push_back(body.substr(pos));
        break;
      }
      lines.push_back(body.substr(pos, nl - pos));
      pos = nl + 1;
    }
    for (std::size_t i = 0; i < spec.ir_node_lines.size(); ++i) {
      const int line_no = spec.ir_node_lines[i];
      if (line_no >= 1 && static_cast<std::size_t>(line_no) <= lines.size()) {
        const std::size_t idx = static_cast<std::size_t>(line_no - 1);
        const int node = i < spec.ir_node_ids.size() ? spec.ir_node_ids[i] : 0;
        const std::string& op = i < spec.ir_node_ops.size() ? spec.ir_node_ops[i] : std::string();
        lines[idx] += "\nsm_ir_visit<decltype(v" + std::to_string(node) + ")>(" +
                      std::to_string(i) + ", sm_padding);  // " + op;
      }
    }
    body = ms_join_lines(lines);
  }
  body = ms_trim(body);
  const std::string plain = ms_without_comments(body);
  if (!ms_contains_word(plain, "return")) {
    body = ms_trim(plain);
    if (!body.empty() && body.back() == ';') {
      body.pop_back();
      while (!body.empty() && ms_is_space(static_cast<unsigned char>(body.back()))) {
        body.pop_back();
      }
    }
    body = "return (" + body + ");";
  }

  const bool staged_duration = ms_any_true(spec.stage_duration);
  std::vector<std::string> out;
  out.push_back("#include <" + spec.plugin_header + ">");
  if (!spec.ir_node_ids.empty()) {
    ms_append(out, ms_ir_support(spec.ir_node_ids.size()));
  }
  ms_append(out, spec.includes);
  out.push_back("namespace {");
  out.push_back("struct sm_user {");
  if (spec.has_stage) {
    ms_append(out, ms_stage_user(spec));
  }
  out.push_back("  template <class real, class treal = real>");
  out.push_back(std::string("  static SM_INLINE real eval([[maybe_unused]] const treal t, "
                            "[[maybe_unused]] const real ") +
                (staged_duration ? "sm_k," : "d,"));
  out.push_back("                             [[maybe_unused]] const double* sm_x,");
  std::string par_line = "                             [[maybe_unused]] const double* sm_par";
  if (spec.has_stage) {
    par_line += staged_duration ? ", [[maybe_unused]] const double* sm_staged"
                                : ", const double* sm_staged";
  }
  if (staged_duration) {
    par_line += ", const double* const* sm_rows, int sm_nk";
  }
  if (!spec.ir_node_ids.empty()) {
    par_line += ", [[maybe_unused]] int sm_padding = 0";
  }
  par_line += ") {";
  out.push_back(std::move(par_line));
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
  if (staged_duration) {
    out.push_back("    [[maybe_unused]] const real d = stage_load(sm_rows[0], sm_k, sm_nk);");
  }
  out.push_back("#line 1 \"sm_cpp\"");
  out.push_back(std::move(body));
  out.push_back("  }");
  out.push_back("};");
  out.push_back("}  // namespace");
  return out;
}

}  // namespace detail

}  // namespace runtime
}  // namespace smkov

namespace smkov {
namespace runtime {

// Emit the C++ source for a runtime-compiled native module (sm_user_row and
// sm_user_points entry points, optional IR counters and staged tables).
inline std::string emit_native_module(const NativeModuleSpec& spec, bool simd) {
  const detail::ScalarCalls scalar =
      !simd ? detail::ms_scalar_calls(spec, true) : detail::ScalarCalls{};
  const std::string entry_attr = spec.xgb_specialized ? "" : "SM_FLATTEN ";
  const std::vector<std::string> row =
      simd ? detail::ms_simd_call(spec, "SM_NATIVE_WIDTH", false) : scalar.row;
  std::vector<std::string> points;
  if (simd && spec.has_stage) {
    points = detail::ms_scalar_calls(spec, false).points;
  } else if (simd) {
    points = detail::ms_simd_call(spec, "SM_NATIVE_WIDTH", true);
  } else {
    points = scalar.points;
  }

  std::vector<std::string> lines;
  lines.push_back("// smkov sm_cpp module, format 4; simd: " + std::to_string(simd ? 1 : 0) +
                  "; flags: " + spec.flags + "; headers: " + spec.headers_hash);
  detail::ms_append(lines, detail::ms_user_block(spec));
  lines.push_back("// exceptions never leave the module: a failure is reported as NaN results");
  lines.push_back("extern \"C\" " + entry_attr +
                  "void sm_user_row(double t, const double* d, int n, const double* x,");
  lines.push_back("                                          const double* par, double* out) {");
  lines.push_back("  try {");
  detail::ms_append(lines, row);
  lines.push_back("  } catch (...) { smkov::detail::fail_row(out, n); }");
  lines.push_back("}");
  lines.push_back("extern \"C\" " + entry_attr +
                  "void sm_user_points(const double* t, const double* d, int n,");
  lines.push_back(
      "                                             const double* x, const double* par, double* "
      "out) {");
  lines.push_back("  try {");
  detail::ms_append(lines, points);
  lines.push_back("  } catch (...) { smkov::detail::fail_row(out, n); }");
  lines.push_back("}");
  return detail::ms_join_lines(lines);
}

// Emit the C++ source for a package-precompiled native module with named entry
// points and optional x86-64 AVX2+FMA runtime-dispatched copies.
inline std::string emit_precompiled_native_module(const std::string& symbol_prefix,
                                                  const NativeModuleSpec& spec, bool simd,
                                                  const std::string& header_mark) {
  const auto call_row = [&](const std::string& width) -> std::vector<std::string> {
    if (spec.has_stage) {
      return detail::ms_simd_call(spec, width, false);
    }
    return {"    smkov::detail::row_simd<" + width +
            ">([x, par](auto tt, auto dd) __attribute__((always_inline)) "
            "{ return sm_user::eval(tt, dd, x, par); }, t, d, n, out);"};
  };
  const auto call_points = [&](const std::string& width) -> std::vector<std::string> {
    if (spec.has_stage) {
      return detail::ms_scalar_calls(spec, false).points;
    }
    return {"    smkov::detail::points_simd<" + width +
            ">([x, par](auto tt, auto dd) __attribute__((always_inline)) "
            "{ return sm_user::eval(tt, dd, x, par); }, t, d, n, out);"};
  };
  const detail::ScalarCalls scalar = detail::ms_scalar_calls(spec, false);
  const std::string entry_attr = spec.xgb_specialized ? "" : "SM_FLATTEN";

  const auto emit_entry = [&](const std::string& kind, const std::string& attr,
                              const std::string& suffix,
                              const std::vector<std::string>& body) -> std::vector<std::string> {
    const std::string args =
        kind == "row" ? "double t, const double* d" : "const double* t, const double* d";
    std::vector<std::string> out;
    out.push_back("extern \"C\" " + attr + " void " + symbol_prefix + "_" + kind + suffix + "(" +
                  args + ", int n, const double* x, const double* par,");
    out.push_back("                                 double* out) {");
    out.push_back("  try {");
    detail::ms_append(out, body);
    out.push_back("  } catch (...) { smkov::detail::fail_row(out, n); }");
    out.push_back("}");
    return out;
  };
  const auto simd_or_scalar = [&](const std::vector<std::string>& simd_body,
                                  const std::vector<std::string>& scalar_body) {
    if (!simd) {
      return scalar_body;
    }
    std::vector<std::string> out;
    out.push_back("#if SM_HAVE_SIMD");
    detail::ms_append(out, simd_body);
    out.push_back("#else");
    detail::ms_append(out, scalar_body);
    out.push_back("#endif");
    return out;
  };

  std::vector<std::string> lines;
  if (!header_mark.empty()) {
    lines.push_back(header_mark);
  }
  lines.push_back(
      "// A compiled part of an intensity or payment (see sm_cpp() and sm_r() in smkov).");
  detail::ms_append(lines, detail::ms_user_block(spec));
  detail::ms_append(lines, emit_entry("row", entry_attr, "",
                                      simd_or_scalar(call_row("SM_NATIVE_WIDTH"), scalar.row)));
  detail::ms_append(lines,
                    emit_entry("points", entry_attr, "",
                               simd_or_scalar(call_points("SM_NATIVE_WIDTH"), scalar.points)));
  if (simd) {
    lines.push_back("#if SM_X86_DISPATCH");
    detail::ms_append(lines, emit_entry("row", "__attribute__((target(\"avx2,fma\"), flatten))",
                                        "_avx2", call_row("4")));
    detail::ms_append(lines, emit_entry("points", "__attribute__((target(\"avx2,fma\"), flatten))",
                                        "_avx2", call_points("4")));
    lines.push_back("#endif");
  }
  return detail::ms_join_lines(lines);
}

// Emit the C++ source for a model-structure fused kernel (smkov/cpu/fused.h).
inline std::string emit_fused_module(const std::string& structure, const std::string& flags,
                                     const std::string& headers_hash) {
  return "// smkov fused kernel, format 1; flags: " + flags + "; headers: " + headers_hash +
         "\n#include <smkov/cpu/fused.h>\nSM_FUSED_KERNEL(\"" + structure + "\", " + structure +
         ")";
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
    if (name == reserved) {
      return true;
    }
  }
  return false;
}

}  // namespace runtime
}  // namespace smkov

#endif  // SMKOV_MODULE_MODULE_SOURCE_H
