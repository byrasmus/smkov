// Language-neutral machine fingerprinting and atomic disk persistence for
// hardware calibration timings (CPU thread counts, CPU/GPU planner timings)
// and isolated GPU driver safety probes. Stores only hardware fingerprints,
// timings, mode names, and driver probe status -- never numerical solve results.

#ifndef SMKOV_RUNTIME_CALIBRATION_STORE_H
#define SMKOV_RUNTIME_CALIBRATION_STORE_H

#include <algorithm>
#include <atomic>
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

#include <smkov/module/calibration_io.h>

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

#endif  // SMKOV_RUNTIME_CALIBRATION_STORE_H
