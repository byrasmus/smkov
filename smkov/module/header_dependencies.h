// Transitive dependencies of installed headers used by compiled modules.

#ifndef SMKOV_DETAIL_HEADER_DEPENDENCIES_H
#define SMKOV_DETAIL_HEADER_DEPENDENCIES_H

#include <smkov/base/error.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <smkov/base/md5.h>

namespace smkov {
namespace cache {
namespace detail {

inline bool rooted_header_path(std::string_view path) {
  return !path.empty() &&
         (path.front() == '/' || path.front() == '\\' || (path.size() > 1 && path[1] == ':'));
}

inline std::string normalize_header_path(std::string path) {
  if (rooted_header_path(path)) {
    return {};
  }
  std::replace(path.begin(), path.end(), '\\', '/');
  std::string result;
  std::string_view remaining(path);
  while (!remaining.empty()) {
    const auto separator = remaining.find('/');
    const auto part = remaining.substr(0, separator);
    if (part == "..") {
      if (result.empty()) {
        return {};
      }
      const auto parent = result.rfind('/');
      result.resize(parent == std::string::npos ? 0 : parent);
    } else if (!part.empty() && part != ".") {
      if (!result.empty()) {
        result += '/';
      }
      result += part;
    }
    if (separator == std::string_view::npos) {
      break;
    }
    remaining.remove_prefix(separator + 1);
  }
  return result;
}

struct HeaderInclude {
  std::string_view name;
  bool quoted = false;
};

inline HeaderInclude literal_include(std::string_view line) {
  constexpr std::string_view kWhitespace = " \t\r\n\f\v";
  constexpr std::string_view kDirective = "include";
  const auto marker = line.find_first_not_of(kWhitespace);
  if (marker == std::string_view::npos || line[marker] != '#') {
    return {};
  }
  const auto keyword = line.find_first_not_of(kWhitespace, marker + 1);
  if (keyword == std::string_view::npos || line.substr(keyword, kDirective.size()) != kDirective) {
    return {};
  }
  const auto opening = line.find_first_not_of(kWhitespace, keyword + kDirective.size());
  if (opening == std::string_view::npos || (line[opening] != '"' && line[opening] != '<')) {
    return {};
  }
  const bool quoted = line[opening] == '"';
  const auto closing = line.find(quoted ? '"' : '>', opening + 1);
  if (closing == std::string_view::npos) {
    return {};
  }
  return {line.substr(opening + 1, closing - opening - 1), quoted};
}

struct HeaderFile {
  std::string path;
  std::vector<std::string> lines;
};

}  // namespace detail

// The reader returns optional source lines for a normalized path inside the
// include root. Scan literal directives in all branches and ignore headers
// outside that root. The caller orders the result for its cache format.
template <class ReadHeader>
std::vector<std::string> header_dependencies(const std::vector<std::string>& roots,
                                             ReadHeader read_header) {
  std::unordered_map<std::string, bool> found;
  std::vector<detail::HeaderFile> pending;
  std::vector<std::string> dependencies;
  const auto visit = [&](std::string path) {
    if (path.empty()) {
      return false;
    }
    const auto [entry, inserted] = found.try_emplace(std::move(path), false);
    if (inserted) {
      auto lines = read_header(entry->first);
      if (lines) {
        pending.push_back({entry->first, std::move(*lines)});
        dependencies.push_back(entry->first);
        entry->second = true;
      }
    }
    return entry->second;
  };
  for (const auto& root : roots) {
    if (!visit(detail::normalize_header_path(root))) {
      fail("Cannot find the smkov header '%s'; reinstall the package.", root.c_str());
    }
  }
  while (!pending.empty()) {
    auto current = std::move(pending.back());
    pending.pop_back();
    const auto separator = current.path.rfind('/');
    for (const auto& line : current.lines) {
      const auto include = detail::literal_include(line);
      if (include.name.empty() || detail::rooted_header_path(include.name)) {
        continue;
      }
      if (include.quoted && separator != std::string::npos) {
        std::string relative = current.path.substr(0, separator + 1);
        relative += include.name;
        if (visit(detail::normalize_header_path(std::move(relative)))) {
          continue;
        }
      }
      visit(detail::normalize_header_path(std::string(include.name)));
    }
  }
  return dependencies;
}

inline std::vector<std::string> installed_header_dependencies(
    const std::filesystem::path& root, const std::vector<std::string>& roots) {
  const auto read = [&](const std::string& relative) -> std::optional<std::vector<std::string>> {
    std::ifstream stream(root / std::filesystem::u8path(relative), std::ios::binary);
    if (!stream) {
      return std::nullopt;
    }
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(stream, line)) {
      if (lines.empty() && line.compare(0, 3, "\xef\xbb\xbf") == 0) {
        line.erase(0, 3);
      }
      lines.push_back(std::move(line));
    }
    return stream.eof() && !stream.bad() ? std::optional(std::move(lines)) : std::nullopt;
  };
  return header_dependencies(roots, read);
}

// Preserve the cache format: ordered lines of relative path, a space, the
// binary file's lowercase MD5, and a newline. The binding supplies the order.
inline std::string header_fingerprint(const std::filesystem::path& root,
                                      const std::vector<std::string>& paths) {
  runtime::detail::Md5 combined;
  std::array<char, 8192> buffer;
  for (const auto& path : paths) {
    const auto relative = detail::normalize_header_path(path);
    if (relative.empty()) {
      fail("Invalid relative header path '%s'. Check the installed headers.", path.c_str());
    }
    std::ifstream stream(root / std::filesystem::u8path(relative), std::ios::binary);
    if (!stream) {
      fail("Cannot read the smkov header '%s'; reinstall the package.", path.c_str());
    }
    runtime::detail::Md5 file;
    while (stream) {
      stream.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
      file.update(buffer.data(), static_cast<std::size_t>(stream.gcount()));
    }
    if (!stream.eof() || stream.bad()) {
      fail("Cannot read the smkov header '%s'; reinstall the package.", path.c_str());
    }
    const std::string digest = file.finalize_hex();
    combined.update(path.data(), path.size());
    combined.update(" ", 1);
    combined.update(digest.data(), digest.size());
    combined.update("\n", 1);
  }
  return combined.finalize_hex();
}

}  // namespace cache
}  // namespace smkov

#endif  // SMKOV_DETAIL_HEADER_DEPENDENCIES_H
