// Language-neutral machine fingerprinting and atomic disk persistence for
// hardware calibration timings (CPU thread counts, CPU/GPU planner timings)
// and isolated GPU driver safety probes. Stores only hardware fingerprints,
// timings, mode names, and driver probe status -- never numerical solve results.

#ifndef SMKOV_MODULE_CALIBRATION_H
#define SMKOV_MODULE_CALIBRATION_H

#include <algorithm>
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
#include <type_traits>
#include <unordered_set>
#include <utility>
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

namespace smkov {
namespace runtime {

struct ThreadCalibrationRecord {
  std::string hash;
  int best = 1;
  std::vector<int> candidates;
  std::vector<double> times;
  double at = 0.0;
};

struct DeviceCalibrationRecord {
  std::string key;
  double cpu_ms = 0.0;
  double gpu_ms = 0.0;
  std::string best_gpu_mode;
  bool has_cpu = false;
  bool has_gpu = false;
};

struct GpuProbeRecord {
  std::string fingerprint;
  bool ok = true;
  std::string reason;
  double at = 0.0;
};

// Portable host fingerprint tying saved hardware timings to OS, architecture,
// CPU model, and available OpenMP thread count.
inline std::string machine_fingerprint(int openmp_procs) {
  static const std::string base = detail::cs_platform_tag() + "|" + detail::cs_cpu_brand() + "|";
  return base + std::to_string(openmp_procs);
}

// ---- CPU group thread calibration store ------------------------------------

inline std::vector<ThreadCalibrationRecord> load_thread_calibrations(
    const std::string& path_utf8, std::string_view expected_machine) {
  std::vector<ThreadCalibrationRecord> out;
  std::ifstream in(detail::cs_path(path_utf8), std::ios::binary);
  if (!in.is_open()) {
    return out;
  }
  std::string line;
  if (!std::getline(in, line)) {
    return out;
  }
  line = detail::cs_strip_cr(std::move(line));
  const auto hdr = detail::cs_split_char(line, '\t');
  std::string machine;
  if (hdr.size() != 3 || hdr[0] != "smkov-cal-v1" || hdr[1] != "threads" ||
      !detail::cs_unescape(hdr[2], machine) || machine != expected_machine) {
    return out;
  }
  while (std::getline(in, line)) {
    line = detail::cs_strip_cr(std::move(line));
    if (line.empty()) {
      continue;
    }
    const auto cols = detail::cs_split_char(line, '\t');
    if (cols.size() != 5) {
      continue;
    }
    ThreadCalibrationRecord rec;
    if (!detail::cs_unescape(cols[0], rec.hash) || rec.hash.empty() ||
        !detail::cs_parse_int(cols[1], rec.best) || rec.best < 1 ||
        !detail::cs_parse_double(cols[4], rec.at)) {
      continue;
    }
    const auto cand_toks = detail::cs_split_char(cols[2], ',');
    const auto time_toks = detail::cs_split_char(cols[3], ',');
    if (cand_toks.size() != time_toks.size()) {
      continue;
    }
    bool ok = true;
    if (!(cand_toks.size() == 1 && cand_toks[0].empty() && time_toks[0].empty())) {
      rec.candidates.reserve(cand_toks.size());
      rec.times.reserve(time_toks.size());
      for (std::size_t i = 0; i < cand_toks.size(); ++i) {
        int c = 0;
        double t = 0.0;
        if (!detail::cs_parse_int(cand_toks[i], c) || !detail::cs_parse_double(time_toks[i], t)) {
          ok = false;
          break;
        }
        rec.candidates.push_back(c);
        rec.times.push_back(t);
      }
    }
    if (ok) {
      out.push_back(std::move(rec));
    }
  }
  return out;
}

inline bool save_thread_calibration(const std::string& path_utf8, std::string_view machine,
                                    const ThreadCalibrationRecord& record,
                                    std::size_t max_entries = 256) {
  if (record.hash.empty() || record.best < 1) {
    return false;
  }
  std::vector<ThreadCalibrationRecord> entries = load_thread_calibrations(path_utf8, machine);
  entries.erase(
      std::remove_if(entries.begin(), entries.end(),
                     [&](const ThreadCalibrationRecord& r) { return r.hash == record.hash; }),
      entries.end());
  entries.push_back(record);
  std::stable_sort(entries.begin(), entries.end(),
                   [](const ThreadCalibrationRecord& a, const ThreadCalibrationRecord& b) {
                     return a.at > b.at;
                   });
  if (entries.size() > max_entries) {
    entries.resize(max_entries);
  }
  std::string buf = "smkov-cal-v1\tthreads\t" + detail::cs_escape(machine) + "\n";
  for (const ThreadCalibrationRecord& r : entries) {
    buf += detail::cs_escape(r.hash) + "\t" + std::to_string(r.best) + "\t";
    for (std::size_t i = 0; i < r.candidates.size(); ++i) {
      if (i > 0) {
        buf.push_back(',');
      }
      buf += std::to_string(r.candidates[i]);
    }
    buf.push_back('\t');
    for (std::size_t i = 0; i < r.times.size(); ++i) {
      if (i > 0) {
        buf.push_back(',');
      }
      buf += detail::cs_format_double(r.times[i]);
    }
    buf += "\t" + detail::cs_format_double(r.at) + "\n";
  }
  return detail::cs_write_atomic(path_utf8, buf);
}

// ---- CPU/GPU device calibration store --------------------------------------

inline std::vector<DeviceCalibrationRecord> load_device_calibrations(
    const std::string& path_utf8, std::string_view expected_machine) {
  std::vector<DeviceCalibrationRecord> out;
  std::ifstream in(detail::cs_path(path_utf8), std::ios::binary);
  if (!in.is_open()) {
    return out;
  }
  std::string line;
  if (!std::getline(in, line)) {
    return out;
  }
  line = detail::cs_strip_cr(std::move(line));
  const auto hdr = detail::cs_split_char(line, '\t');
  std::string machine;
  if (hdr.size() != 3 || hdr[0] != "smkov-cal-v1" || hdr[1] != "devices" ||
      !detail::cs_unescape(hdr[2], machine) || machine != expected_machine) {
    return out;
  }
  while (std::getline(in, line)) {
    line = detail::cs_strip_cr(std::move(line));
    if (line.empty()) {
      continue;
    }
    const auto cols = detail::cs_split_char(line, '\t');
    if (cols.size() != 6) {
      continue;
    }
    DeviceCalibrationRecord rec;
    int has_cpu = 0;
    int has_gpu = 0;
    if (!detail::cs_unescape(cols[0], rec.key) || rec.key.empty() ||
        !detail::cs_parse_double(cols[1], rec.cpu_ms) ||
        !detail::cs_parse_double(cols[2], rec.gpu_ms) ||
        !detail::cs_unescape(cols[3], rec.best_gpu_mode) ||
        !detail::cs_parse_int(cols[4], has_cpu) || !detail::cs_parse_int(cols[5], has_gpu)) {
      continue;
    }
    rec.has_cpu = has_cpu != 0;
    rec.has_gpu = has_gpu != 0;
    out.push_back(std::move(rec));
  }
  return out;
}

inline bool save_device_calibrations(const std::string& path_utf8, std::string_view machine,
                                     const std::vector<DeviceCalibrationRecord>& current,
                                     std::size_t max_entries = 256) {
  std::vector<DeviceCalibrationRecord> merged;
  merged.reserve(std::min(max_entries, current.size() + max_entries));
  std::unordered_set<std::string> seen;
  for (const DeviceCalibrationRecord& r : current) {
    if (r.key.empty() || !seen.insert(r.key).second) {
      continue;
    }
    merged.push_back(r);
    if (merged.size() >= max_entries) {
      break;
    }
  }
  if (merged.size() < max_entries) {
    const std::vector<DeviceCalibrationRecord> prev = load_device_calibrations(path_utf8, machine);
    for (const DeviceCalibrationRecord& r : prev) {
      if (r.key.empty() || !seen.insert(r.key).second) {
        continue;
      }
      merged.push_back(r);
      if (merged.size() >= max_entries) {
        break;
      }
    }
  }
  std::string buf = "smkov-cal-v1\tdevices\t" + detail::cs_escape(machine) + "\n";
  for (const DeviceCalibrationRecord& r : merged) {
    buf += detail::cs_escape(r.key) + "\t" + detail::cs_format_double(r.cpu_ms) + "\t" +
           detail::cs_format_double(r.gpu_ms) + "\t" + detail::cs_escape(r.best_gpu_mode) + "\t" +
           (r.has_cpu ? "1" : "0") + "\t" + (r.has_gpu ? "1" : "0") + "\n";
  }
  return detail::cs_write_atomic(path_utf8, buf);
}

// ---- GPU driver safety probe store -----------------------------------------

inline std::vector<GpuProbeRecord> load_gpu_probes(const std::string& path_utf8) {
  std::vector<GpuProbeRecord> out;
  std::ifstream in(detail::cs_path(path_utf8), std::ios::binary);
  if (!in.is_open()) {
    return out;
  }
  std::string line;
  if (!std::getline(in, line)) {
    return out;
  }
  line = detail::cs_strip_cr(std::move(line));
  if (line != "smkov-cal-v1\tgpu_probe") {
    return out;
  }
  while (std::getline(in, line)) {
    line = detail::cs_strip_cr(std::move(line));
    if (line.empty()) {
      continue;
    }
    const auto cols = detail::cs_split_char(line, '\t');
    if (cols.size() != 4) {
      continue;
    }
    GpuProbeRecord rec;
    int ok_flag = 0;
    if (!detail::cs_unescape(cols[0], rec.fingerprint) || rec.fingerprint.empty() ||
        !detail::cs_parse_int(cols[1], ok_flag) || !detail::cs_unescape(cols[2], rec.reason) ||
        !detail::cs_parse_double(cols[3], rec.at)) {
      continue;
    }
    rec.ok = ok_flag != 0;
    out.push_back(std::move(rec));
  }
  return out;
}

inline bool save_gpu_probe(const std::string& path_utf8, const GpuProbeRecord& record,
                           std::size_t max_entries = 64) {
  if (record.fingerprint.empty()) {
    return false;
  }
  std::vector<GpuProbeRecord> entries = load_gpu_probes(path_utf8);
  entries.erase(
      std::remove_if(entries.begin(), entries.end(),
                     [&](const GpuProbeRecord& r) { return r.fingerprint == record.fingerprint; }),
      entries.end());
  entries.push_back(record);
  std::stable_sort(entries.begin(), entries.end(),
                   [](const GpuProbeRecord& a, const GpuProbeRecord& b) { return a.at > b.at; });
  if (entries.size() > max_entries) {
    entries.resize(max_entries);
  }
  std::string buf = "smkov-cal-v1\tgpu_probe\n";
  for (const GpuProbeRecord& r : entries) {
    buf += detail::cs_escape(r.fingerprint) + "\t" + (r.ok ? "1" : "0") + "\t" +
           detail::cs_escape(r.reason) + "\t" + detail::cs_format_double(r.at) + "\n";
  }
  return detail::cs_write_atomic(path_utf8, buf);
}

}  // namespace runtime
}  // namespace smkov

#endif  // SMKOV_MODULE_CALIBRATION_H
