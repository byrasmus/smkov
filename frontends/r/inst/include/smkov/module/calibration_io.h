// Private text escaping, number parsing, atomic file replacement, and
// platform/CPU identification behind smkov/runtime/calibration_store.h.

#ifndef SMKOV_RUNTIME_DETAIL_CALIBRATION_IO_H
#define SMKOV_RUNTIME_DETAIL_CALIBRATION_IO_H

#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace smkov {
namespace runtime {

namespace detail {

inline std::filesystem::path cs_path(const std::string& utf8) {
#ifdef _WIN32
  return std::filesystem::u8path(utf8);
#else
  return std::filesystem::path(utf8);
#endif
}

inline int cs_pid() {
#ifdef _WIN32
  return _getpid();
#else
  return static_cast<int>(getpid());
#endif
}

inline std::string cs_escape(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char ch : sv) {
    if (ch == '\\') {
      out += "\\\\";
    } else if (ch == '\t') {
      out += "\\t";
    } else if (ch == '\n') {
      out += "\\n";
    } else if (ch == '\r') {
      out += "\\r";
    } else {
      out.push_back(ch);
    }
  }
  return out;
}

inline bool cs_unescape(std::string_view sv, std::string& out) {
  out.clear();
  out.reserve(sv.size());
  for (std::size_t i = 0; i < sv.size(); ++i) {
    if (sv[i] != '\\') {
      out.push_back(sv[i]);
      continue;
    }
    if (i + 1 >= sv.size()) {
      return false;
    }
    const char next = sv[++i];
    if (next == '\\') {
      out.push_back('\\');
    } else if (next == 't') {
      out.push_back('\t');
    } else if (next == 'n') {
      out.push_back('\n');
    } else if (next == 'r') {
      out.push_back('\r');
    } else {
      return false;
    }
  }
  return true;
}

inline std::vector<std::string_view> cs_split_char(std::string_view sv, char sep) {
  std::vector<std::string_view> parts;
  std::size_t pos = 0;
  while (true) {
    const std::size_t hit = sv.find(sep, pos);
    if (hit == std::string_view::npos) {
      parts.push_back(sv.substr(pos));
      break;
    }
    parts.push_back(sv.substr(pos, hit - pos));
    pos = hit + 1;
  }
  return parts;
}

inline bool cs_parse_int(std::string_view sv, int& out) {
  if (sv.empty()) {
    return false;
  }
  int value = 0;
  const char* const beg = sv.data();
  const char* const end = beg + sv.size();
  const auto res = std::from_chars(beg, end, value);
  if (res.ec != std::errc{} || res.ptr != end) {
    return false;
  }
  out = value;
  return true;
}

inline bool cs_parse_double(std::string_view sv, double& out) {
  if (sv.empty()) {
    return false;
  }
  const std::string s(sv);
  char* end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (end == s.c_str() || *end != '\0' || !std::isfinite(v)) {
    return false;
  }
  out = v;
  return true;
}

inline std::string cs_format_double(double v) {
  if (!std::isfinite(v)) {
    v = 0.0;
  }
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.17g", v);
  return std::string(buf);
}

inline std::string cs_strip_cr(std::string line) {
  if (!line.empty() && line.back() == '\r') {
    line.pop_back();
  }
  return line;
}

inline bool cs_write_atomic(const std::string& path_utf8, const std::string& content) {
  try {
    const std::filesystem::path target = cs_path(path_utf8);
    std::error_code ec;
    if (target.has_parent_path()) {
      std::filesystem::create_directories(target.parent_path(), ec);
    }
    static std::atomic<unsigned int> seq{0};
    const unsigned int id = seq.fetch_add(1, std::memory_order_relaxed);
    const std::filesystem::path tmp =
        cs_path(path_utf8 + ".tmp." + std::to_string(cs_pid()) + "." + std::to_string(id));
    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      if (!out.is_open()) {
        return false;
      }
      out.write(content.data(), static_cast<std::streamsize>(content.size()));
      out.flush();
      if (!out.good()) {
        out.close();
        std::filesystem::remove(tmp, ec);
        return false;
      }
    }
    std::filesystem::rename(tmp, target, ec);
    if (ec) {
      std::filesystem::remove(tmp, ec);
      return false;
    }
    return true;
  } catch (...) {
    return false;
  }
}

inline std::string cs_platform_tag() {
#if defined(_WIN32)
  constexpr const char* kOs = "windows";
#elif defined(__APPLE__)
  constexpr const char* kOs = "macos";
#elif defined(__linux__)
  constexpr const char* kOs = "linux";
#else
  constexpr const char* kOs = "unix";
#endif
#if defined(__x86_64__) || defined(_M_X64)
  constexpr const char* kArch = "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
  constexpr const char* kArch = "arm64";
#else
  constexpr const char* kArch = "other";
#endif
  return std::string(kOs) + "-" + kArch;
}

inline std::string cs_cpu_brand() {
  std::string cpu;
#if defined(_WIN32)
  if (const char* env = std::getenv("PROCESSOR_IDENTIFIER")) {
    cpu = env;
  }
#elif defined(__APPLE__)
  char buf[256];
  std::size_t size = sizeof(buf);
  if (sysctlbyname("machdep.cpu.brand_string", buf, &size, nullptr, 0) == 0 && size > 0) {
    cpu.assign(buf, buf[size - 1] == '\0' ? size - 1 : size);
  }
#else
  std::ifstream in("/proc/cpuinfo");
  std::string line;
  for (int i = 0; i < 64 && std::getline(in, line); ++i) {
    if (line.rfind("model name", 0) == 0) {
      const std::size_t colon = line.find(':');
      if (colon != std::string::npos) {
        std::size_t start = colon + 1;
        while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) {
          ++start;
        }
        cpu = line.substr(start);
        break;
      }
    }
  }
#endif
  for (char& ch : cpu) {
    if (ch == '\t' || ch == '\r' || ch == '\n') {
      ch = ' ';
    }
  }
  while (!cpu.empty() && cpu.back() == ' ') {
    cpu.pop_back();
  }
  return cpu;
}

}  // namespace detail

}  // namespace runtime
}  // namespace smkov

#endif  // SMKOV_RUNTIME_DETAIL_CALIBRATION_IO_H
