// Runtime CPU ISA discovery, in-memory MD5 hashing, and compiler log
// classification shared across language bindings.

#ifndef SMKOV_RUNTIME_COMPILER_DIAGNOSTICS_H
#define SMKOV_RUNTIME_COMPILER_DIAGNOSTICS_H

#include <smkov/base/md5.h>
#include <smkov/cpu/plugin.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace smkov {
namespace runtime {

// In-memory MD5 hex digest (32 lowercase hex chars).
inline std::string md5_hex(std::string_view text) {
  detail::Md5 hasher;
  hasher.update(text.data(), text.size());
  return hasher.finalize_hex();
}

// In-memory MD5 hex digest of lines joined with '\n' (and trailing '\n').
inline std::string md5_lines_hex(const std::vector<std::string>& lines) {
  detail::Md5 hasher;
  const char nl = '\n';
  for (const auto& line : lines) {
    hasher.update(line.data(), line.size());
    hasher.update(&nl, 1u);
  }
  return hasher.finalize_hex();
}

// Candidate compiler ISA flags for runtime-compiled modules on this CPU.
inline std::string cpu_isa_flags() {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
      __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("fma")) {
    return "-mavx512f -mavx512dq -mavx512vl -mfma";
  }
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
    return "-mavx2 -mfma";
  if (__builtin_cpu_supports("sse4.2"))
    return "-msse4.2";
#elif defined(__aarch64__) || defined(_M_ARM64)
  return "-mcpu=native";
#endif
  return "";
}

// Human-readable label of the SIMD instruction set used by compiled-in paths.
inline std::string simd_info() {
#if SM_X86_DISPATCH
  if (smkov::detail::cpu_has_avx2_fma())
    return "avx2+fma (runtime dispatch)";
#endif
#if !SM_HAVE_SIMD
  return "scalar";
#elif defined(__AVX512F__)
  return "avx512 (compiled in)";
#elif defined(__AVX2__)
  return "avx2 (compiled in)";
#elif defined(__x86_64__)
  return "sse2";
#elif defined(__aarch64__) || defined(_M_ARM64)
  return "neon";
#else
  return "generic vectors";
#endif
}

namespace detail {

inline std::string to_lower_ascii(std::string_view s) {
  std::string out(s.size(), '\0');
  for (std::size_t i = 0; i < s.size(); ++i) {
    out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
  }
  return out;
}

inline bool starts_with(std::string_view s, std::size_t pos, std::string_view prefix) {
  return pos + prefix.size() <= s.size() && s.substr(pos, prefix.size()) == prefix;
}

inline bool is_tool_boundary(char c) {
  return std::isspace(static_cast<unsigned char>(c)) || c == '/' || c == '\\' || c == '-';
}

inline bool line_indicates_missing_toolchain(std::string_view line) {
  const std::string lower = to_lower_ascii(line);
  if (lower.find("rtools is required") != std::string::npos) {
    return true;
  }
  static constexpr std::string_view kTools[] = {"g++", "clang++", "c++", "gcc", "clang", "make"};
  static constexpr std::string_view kMissing[] = {"command not found", "not found",
                                                  "no such file or directory"};
  for (std::string_view tool : kTools) {
    std::size_t pos = 0;
    while ((pos = lower.find(tool, pos)) != std::string::npos) {
      std::size_t end = pos + tool.size();
      if (starts_with(lower, end, ".exe")) {
        end += 4u;
      }
      // Pattern 1: (^|[space/\-])tool[.exe]:\s*(command not found|not found|no such file...)
      if ((pos == 0 || is_tool_boundary(lower[pos - 1u])) && end < lower.size() &&
          lower[end] == ':') {
        std::size_t cur = end + 1u;
        while (cur < lower.size() && std::isspace(static_cast<unsigned char>(lower[cur]))) {
          ++cur;
        }
        for (std::string_view msg : kMissing) {
          if (starts_with(lower, cur, msg)) {
            return true;
          }
        }
      }
      // Pattern 2: ['"]?tool[.exe]['"]? is not recognized
      std::size_t after = end;
      if (after < lower.size() && (lower[after] == '\'' || lower[after] == '"')) {
        ++after;
      }
      if (starts_with(lower, after, " is not recognized")) {
        return true;
      }
      pos += 1u;
    }
  }
  return false;
}

}  // namespace detail

// Extract up to 12 error lines (case-insensitive "error"), or the last 15
// lines of the compiler log if none match, joined with '\n'.
inline std::string extract_compiler_errors(const std::vector<std::string>& log) {
  std::vector<std::string_view> hits;
  for (const auto& line : log) {
    if (detail::to_lower_ascii(line).find("error") != std::string::npos) {
      hits.push_back(line);
      if (hits.size() == 12u) {
        break;
      }
    }
  }
  if (hits.empty()) {
    const std::size_t start = log.size() > 15u ? (log.size() - 15u) : 0u;
    const std::size_t count = std::min<std::size_t>(12u, log.size() - start);
    for (std::size_t i = 0; i < count; ++i) {
      hits.push_back(log[start + i]);
    }
  }
  std::string out;
  for (std::size_t i = 0; i < hits.size(); ++i) {
    if (i > 0) {
      out.push_back('\n');
    }
    out.append(hits[i].data(), hits[i].size());
  }
  return out;
}

// Whether a compiler log indicates a missing C++ toolchain.
inline bool is_toolchain_missing(const std::vector<std::string>& log) {
  for (const auto& line : log) {
    if (detail::line_indicates_missing_toolchain(line)) {
      return true;
    }
  }
  return false;
}

// Whether a compiler log indicates out-of-memory termination.
inline bool is_compiler_oom(const std::vector<std::string>& log) {
  static constexpr std::string_view kPatterns[] = {"out of memory", "virtual memory exhausted",
                                                   "cannot allocate memory", "bad_alloc"};
  for (const auto& line : log) {
    const std::string lower = detail::to_lower_ascii(line);
    for (std::string_view pat : kPatterns) {
      if (lower.find(pat) != std::string::npos) {
        return true;
      }
    }
  }
  return false;
}

// Preprocessor macro enabling explicit OpenMP SIMD loops in generated kernels.
inline constexpr const char* kOpenmpSimdDefine = "-DSMKOV_OPENMP_SIMD";

// Portable base vectorization/IEEE-754-safe math flags shared by runtime modules
// and precompiled packages. Clang fuses a * b + c only within one source expression
// by default, so the SIMD types' operators never give a fused multiply-add without
// -ffp-contract=fast (GCC's default; changes nothing there).
inline constexpr const char* kBaseFlags[] = {"-ftree-vectorize", "-fopenmp-simd", "-fno-math-errno",
                                             "-fno-trapping-math", "-ffp-contract=fast"};

// Whether a compiler probe log warns about an unsupported flag (Clang exits 0).
inline bool is_unknown_flag_warning(const std::vector<std::string>& log) {
  static constexpr std::string_view kPatterns[] = {
      "unknown argument", "unrecognized command-line option", "unsupported option"};
  for (const auto& line : log) {
    const std::string lower = detail::to_lower_ascii(line);
    for (std::string_view pat : kPatterns) {
      if (lower.find(pat) != std::string::npos) {
        return true;
      }
    }
  }
  return false;
}

namespace detail {

inline std::vector<std::string> split_ws_tokens(std::string_view text) {
  std::vector<std::string> tokens;
  std::size_t i = 0;
  while (i < text.size()) {
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) {
      ++i;
    }
    const std::size_t start = i;
    while (i < text.size() && !std::isspace(static_cast<unsigned char>(text[i]))) {
      ++i;
    }
    if (i > start) {
      tokens.emplace_back(text.substr(start, i - start));
    }
  }
  return tokens;
}

inline std::string join_space(const std::vector<std::string>& tokens) {
  std::string out;
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    if (i > 0) {
      out.push_back(' ');
    }
    out.append(tokens[i]);
  }
  return out;
}

inline bool has_prefix(std::string_view s, std::string_view prefix) {
  return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

inline bool log_has_exact_error(const std::vector<std::string>& log) {
  for (const auto& line : log) {
    if (line.find("error:") != std::string::npos) {
      return true;
    }
  }
  return false;
}

}  // namespace detail

// Space-separated base flags for precompiled user packages, including the
// SMKOV_OPENMP_SIMD define that enables SM_SIMD / SM_FUSED_SIMD without -fopenmp.
inline std::string precompile_base_flags() {
  std::vector<std::string> tokens;
  tokens.reserve(std::size(kBaseFlags) + 1u);
  for (const char* fl : kBaseFlags) {
    tokens.emplace_back(fl);
  }
  tokens.emplace_back(kOpenmpSimdDefine);
  return detail::join_space(tokens);
}

// Append -DSMKOV_OPENMP_SIMD whenever -fopenmp-simd is present as a token.
inline std::string ensure_openmp_simd_define(std::string_view flags) {
  const auto tokens = detail::split_ws_tokens(flags);
  bool has_omp_simd = false;
  bool has_define = false;
  for (const auto& tok : tokens) {
    if (tok == "-fopenmp-simd") {
      has_omp_simd = true;
    } else if (tok == kOpenmpSimdDefine) {
      has_define = true;
    }
  }
  std::string out(flags);
  if (has_omp_simd && !has_define) {
    if (!out.empty()) {
      out.push_back(' ');
    }
    out.append(kOpenmpSimdDefine);
  }
  return out;
}

// Root headers defining each compilation scope's fingerprint. Core scopes
// reference language-neutral core headers; a binding may include its own
// adapter header (e.g. "smkov_plugin.h" in R) via `binding_plugin_header`.
inline std::vector<std::string> header_scope_roots(std::string_view scope,
                                                   std::string_view binding_plugin_header = {}) {
  std::vector<std::string> roots;
  const auto add_plugin = [&] {
    if (!binding_plugin_header.empty()) {
      roots.emplace_back(binding_plugin_header);
    }
    roots.emplace_back("smkov/cpu/plugin.h");
  };
  if (scope == "native") {
    add_plugin();
    roots.emplace_back("smkov/ir/r_ops.h");
    roots.emplace_back("smkov/xgboost/forest.h");
    return roots;
  }
  if (scope == "fused") {
    return {"smkov/cpu/fused.h"};
  }
  if (scope == "compiled") {
    add_plugin();
    roots.emplace_back("smkov/ir/r_ops.h");
    roots.emplace_back("smkov/xgboost/forest.h");
    roots.emplace_back("smkov/cpu/fused.h");
    return roots;
  }
  if (scope == "solver") {
    return {"smkov/cpu/solver.h", "smkov/cpu/fused.h"};
  }
  return {};
}

// Cache filename stem shared across compiled modules and failure markers.
inline std::string module_cache_stem(std::string_view source_hash, int plugin_abi) {
  return "sm_" + std::string(source_hash) + "_" + std::to_string(plugin_abi);
}

enum class DirectBuildAction { kOk = 0, kFallback = 1, kError = 2 };

// Decide whether a direct compiler invocation succeeded, should fall back to
// the binding's standard build driver, or represents a definitive C++ error.
inline DirectBuildAction classify_direct_build(bool ok, const std::vector<std::string>& log) {
  if (ok) {
    return DirectBuildAction::kOk;
  }
  // A rejected flag says nothing about the source: the standard driver reads
  // the toolchain's configuration itself.
  if (is_unknown_flag_warning(log)) {
    return DirectBuildAction::kFallback;
  }
  for (const auto& line : log) {
    const std::string lower = detail::to_lower_ascii(line);
    if (lower.find("no such file or directory") != std::string::npos ||
        lower.find("undefined reference") != std::string::npos) {
      return DirectBuildAction::kFallback;
    }
  }
  if (detail::log_has_exact_error(log) || is_compiler_oom(log)) {
    return DirectBuildAction::kError;
  }
  return DirectBuildAction::kFallback;
}

// Persist a .failed marker only for deterministic C++ compile errors, never
// for transient OOM or missing-toolchain failures.
inline bool should_cache_compile_failure(const std::vector<std::string>& log) {
  return detail::log_has_exact_error(log) && !is_compiler_oom(log) && !is_toolchain_missing(log);
}

// Resolve IEEE-754-safe optimization flags for an explicit ISA string using a
// caller-provided probe callback `bool probe(const std::vector<std::string>&)`.
template <typename ProbeFn>
inline std::string resolve_compile_flags_for_isa(std::string_view isa, bool native_isa,
                                                 bool is_windows, ProbeFn&& probe) {
  std::vector<std::string> isa_tokens;
  if (native_isa && !isa.empty()) {
    isa_tokens = detail::split_ws_tokens(isa);
    bool has_x86_simd = false;
    for (const auto& tok : isa_tokens) {
      if (detail::has_prefix(tok, "-mavx") || detail::has_prefix(tok, "-msse")) {
        has_x86_simd = true;
        break;
      }
    }
    if (is_windows && has_x86_simd) {
      isa_tokens.emplace_back("-Wa,-muse-unaligned-vector-move");
    }
  }

  std::vector<std::string> bundle;
  bundle.reserve(std::size(kBaseFlags) + isa_tokens.size());
  for (const char* fl : kBaseFlags) {
    bundle.emplace_back(fl);
  }
  bundle.insert(bundle.end(), isa_tokens.begin(), isa_tokens.end());
  if (probe(bundle)) {
    return detail::join_space(bundle);
  }

  std::vector<std::string> kept;
  for (const char* fl : kBaseFlags) {
    const std::string flag(fl);
    if (probe(std::vector<std::string>{flag})) {
      kept.push_back(flag);
    } else if (flag == "-ftree-vectorize" && probe(std::vector<std::string>{"-fvectorize"})) {
      kept.emplace_back("-fvectorize");
    }
  }
  if (!isa_tokens.empty()) {
    if (probe(isa_tokens)) {
      kept.insert(kept.end(), isa_tokens.begin(), isa_tokens.end());
    } else {
      bool has_avx512 = false;
      for (const auto& tok : isa_tokens) {
        if (detail::has_prefix(tok, "-mavx512")) {
          has_avx512 = true;
          break;
        }
      }
      if (has_avx512) {
        std::vector<std::string> avx2 = {"-mavx2", "-mfma"};
        if (is_windows) {
          avx2.emplace_back("-Wa,-muse-unaligned-vector-move");
        }
        if (probe(avx2)) {
          kept.insert(kept.end(), avx2.begin(), avx2.end());
        }
      }
    }
  }
  return detail::join_space(kept);
}

// Resolve optimization flags for the current host CPU.
template <typename ProbeFn>
inline std::string resolve_compile_flags(bool native_isa, bool is_windows, ProbeFn&& probe) {
  return resolve_compile_flags_for_isa(cpu_isa_flags(), native_isa, is_windows,
                                       std::forward<ProbeFn>(probe));
}

}  // namespace runtime
}  // namespace smkov

#endif  // SMKOV_RUNTIME_COMPILER_DIAGNOSTICS_H
