// Language-independent C++ source generation for runtime-compiled and
// precompiled smkov modules (`sm_cpp()`, `sm_r()`, specialized XGBoost
// evaluators, and `smkov/fused.h` structure kernels).

#ifndef SMKOV_RUNTIME_MODULE_SOURCE_H
#define SMKOV_RUNTIME_MODULE_SOURCE_H

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include <smkov/module/module_source_blocks.h>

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

#endif  // SMKOV_RUNTIME_MODULE_SOURCE_H
