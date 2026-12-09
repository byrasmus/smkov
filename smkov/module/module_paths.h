// Path identity for compiled module caches.

#ifndef SMKOV_RUNTIME_MODULE_PATHS_H
#define SMKOV_RUNTIME_MODULE_PATHS_H

#include <algorithm>
#include <filesystem>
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

#endif  // SMKOV_RUNTIME_MODULE_PATHS_H
