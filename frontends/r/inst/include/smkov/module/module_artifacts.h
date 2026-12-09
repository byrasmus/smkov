// Shared on-disk artifacts for runtime-compiled modules.

#ifndef SMKOV_MODULE_MODULE_ARTIFACTS_H
#define SMKOV_MODULE_MODULE_ARTIFACTS_H

#include <smkov/module/calibration.h>
#include <smkov/module/compiler_diagnostics.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

namespace smkov::runtime {

inline std::filesystem::path canonical_module_path(const std::filesystem::path& path) {
  std::error_code error;
  auto canonical = std::filesystem::weakly_canonical(path, error);
  if (error) {
    return path;
  }
  return canonical;
}

inline std::vector<std::filesystem::path> canonicalize_paths(
    const std::vector<std::string>& paths) {
  std::vector<std::filesystem::path> result;
  result.reserve(paths.size());
  for (const auto& path : paths) {
    if (!path.empty()) {
      result.push_back(canonical_module_path(std::filesystem::u8path(path)));
    }
  }
  return result;
}

inline bool path_in_set(const std::filesystem::path& path,
                        const std::vector<std::filesystem::path>& canonical_paths) {
  return !canonical_paths.empty() &&
         std::find(canonical_paths.begin(), canonical_paths.end(), canonical_module_path(path)) !=
             canonical_paths.end();
}

}  // namespace smkov::runtime

#ifdef _WIN32
#include <smkov/module/shared_library.h>
#endif

namespace smkov {
namespace runtime {

inline bool cached_module(const std::filesystem::path& module) {
  std::error_code ec;
#ifdef _WIN32
  // Opening without FILE_FLAG_BACKUP_SEMANTICS rejects directories and gives
  // us the handle for the timestamp update in the same call.
  const HANDLE file = CreateFileW(module.c_str(), FILE_WRITE_ATTRIBUTES,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file != INVALID_HANDLE_VALUE) {
    FILETIME now;
    GetSystemTimeAsFileTime(&now);
    SetFileTime(file, nullptr, nullptr, &now);
    CloseHandle(file);
    return true;
  }
  return std::filesystem::is_regular_file(module, ec);
#else
  if (!std::filesystem::is_regular_file(module, ec)) {
    return false;
  }
  // A loaded library may reject timestamp updates. It is still usable.
  std::filesystem::last_write_time(module, std::filesystem::file_time_type::clock::now(), ec);
  return true;
#endif
}

inline std::optional<std::vector<std::string>> cached_compile_failure(
    const std::filesystem::path& marker, const std::filesystem::path& version_file, bool rebuild,
    const std::filesystem::path& compiler_file = {}) {
  std::error_code ec;
  const auto marker_time = std::filesystem::last_write_time(marker, ec);
  if (ec) {
    return std::nullopt;
  }
  bool stale = rebuild;
  if (!stale && !version_file.empty()) {
    const auto version_time = std::filesystem::last_write_time(version_file, ec);
    stale = !ec && marker_time < version_time;
  }
  if (!stale && !compiler_file.empty()) {
    const auto compiler_time = std::filesystem::last_write_time(compiler_file, ec);
    stale = !ec && marker_time < compiler_time;
  }
  if (stale) {
    std::filesystem::remove(marker, ec);
    return std::nullopt;
  }

  std::ifstream stream(marker, std::ios::binary);
  if (!stream) {
    return std::nullopt;
  }
  std::vector<std::string> log;
  std::string line;
  while (std::getline(stream, line)) {
    log.push_back(detail::cs_strip_cr(std::move(line)));
  }
  if (!stream.eof()) {
    return std::nullopt;
  }
  return log;
}

namespace detail {

template <class Stage>
bool publish_artifact(const std::filesystem::path& target, Stage stage) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(target, ec)) {
    return true;
  }
  static std::atomic<unsigned int> sequence{0};
  auto temp = target;
  const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
  temp += ".tmp." + std::to_string(cs_pid()) + "." + std::to_string(tick) + "." +
          std::to_string(sequence.fetch_add(1, std::memory_order_relaxed));
  try {
    if (stage(temp) && !std::filesystem::is_regular_file(target, ec)) {
      // Both a successful rename and a concurrent publisher expose a complete file.
      std::filesystem::rename(temp, target, ec);
    }
  } catch (...) {
    std::filesystem::remove(temp, ec);
    throw;
  }
  std::filesystem::remove(temp, ec);
  return std::filesystem::is_regular_file(target, ec);
}

}  // namespace detail

inline bool publish_module(const std::filesystem::path& built,
                           const std::filesystem::path& module) {
  return detail::publish_artifact(module, [&](const std::filesystem::path& temp) {
    std::error_code ec;
    return std::filesystem::copy_file(built, temp, ec);
  });
}

inline void remember_compile_failure(const std::filesystem::path& marker,
                                     const std::vector<std::string>& log) {
  if (!should_cache_compile_failure(log)) {
    return;
  }
  detail::publish_artifact(marker, [&](const std::filesystem::path& temp) {
    std::ofstream stream(temp, std::ios::binary);
    if (!stream) {
      return false;
    }
    for (const auto& line : log) {
      stream << line << '\n';
    }
    stream.close();
    return static_cast<bool>(stream);
  });
}

}  // namespace runtime
}  // namespace smkov

#endif  // SMKOV_MODULE_MODULE_ARTIFACTS_H
