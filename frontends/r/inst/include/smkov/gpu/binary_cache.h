// Shared on-disk OpenCL binary cache with bounded LRU eviction and stale .tmp sweep.

#ifndef SMKOV_GPU_DETAIL_BINARY_CACHE_H
#define SMKOV_GPU_DETAIL_BINARY_CACHE_H

#include <smkov/gpu/opencl_loader.h>
#include <smkov/module/compiled_module_cache.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace smkov {
namespace gpu {
namespace detail {

inline std::uint64_t binary_cache_fnv1a(std::string_view text) {
  std::uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : text) {
    h ^= static_cast<std::uint64_t>(c);
    h *= 1099511628211ULL;
  }
  return h;
}

inline std::mutex& shared_binary_cache_mu() {
  static std::mutex mu;
  return mu;
}

inline std::string& shared_binary_cache_dir_storage() {
  static std::string dir;
  return dir;
}

inline void set_shared_binary_cache_dir(const std::string& dir) {
  std::lock_guard<std::mutex> lock(shared_binary_cache_mu());
  shared_binary_cache_dir_storage() = dir;
}

inline std::string shared_binary_cache_dir() {
  std::lock_guard<std::mutex> lock(shared_binary_cache_mu());
  return shared_binary_cache_dir_storage();
}

inline std::string binary_cache_path(const std::string& dir, const std::string& fingerprint,
                                     std::uint64_t source_hash, std::size_t source_len) {
  char name[96];
  const std::uint64_t fp_hash = binary_cache_fnv1a(fingerprint);
  std::snprintf(
      name, sizeof(name), "cl_%016llx_%016llx_%llu.clbin", static_cast<unsigned long long>(fp_hash),
      static_cast<unsigned long long>(source_hash), static_cast<unsigned long long>(source_len));
  if (!dir.empty() && (dir.back() == '/' || dir.back() == '\\'))
    return dir + name;
  return dir + "/" + name;
}

inline bool load_cached_binary(const std::string& dir, const std::string& fingerprint,
                               std::uint64_t source_hash, std::size_t source_len,
                               std::vector<unsigned char>& out_bin) {
  if (dir.empty())
    return false;
  const std::string path = binary_cache_path(dir, fingerprint, source_hash, source_len);
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open())
    return false;
  char magic[8] = {};
  std::uint32_t fp_len = 0;
  std::uint64_t file_hash = 0;
  std::uint64_t file_src_len = 0;
  std::uint64_t bin_len = 0;
  ifs.read(magic, 8);
  ifs.read(reinterpret_cast<char*>(&fp_len), sizeof(fp_len));
  ifs.read(reinterpret_cast<char*>(&file_hash), sizeof(file_hash));
  ifs.read(reinterpret_cast<char*>(&file_src_len), sizeof(file_src_len));
  ifs.read(reinterpret_cast<char*>(&bin_len), sizeof(bin_len));
  if (!ifs || std::memcmp(magic, "SMCLBIN1", 8) != 0 || fp_len != fingerprint.size() ||
      file_hash != source_hash || file_src_len != static_cast<std::uint64_t>(source_len) ||
      bin_len == 0 || bin_len > (16ULL << 20)) {
    return false;
  }
  std::string fp_buf(fp_len, '\0');
  if (fp_len > 0)
    ifs.read(fp_buf.data(), static_cast<std::streamsize>(fp_len));
  if (!ifs || fp_buf != fingerprint)
    return false;
  out_bin.resize(static_cast<std::size_t>(bin_len));
  ifs.read(reinterpret_cast<char*>(out_bin.data()), static_cast<std::streamsize>(bin_len));
  if (!ifs) {
    return false;
  }
  ifs.close();
  // Best-effort mtime touch for LRU eviction order on disk cache hits.
  std::error_code ec;
  std::filesystem::last_write_time(std::filesystem::u8path(path),
                                   std::filesystem::file_time_type::clock::now(), ec);
  return true;
}

inline bool is_opencl_binary_name(std::string_view name) {
  constexpr std::string_view kPrefix = "cl_";
  constexpr std::string_view kSuffix = ".clbin";
  return name.size() > kPrefix.size() + kSuffix.size() &&
         name.substr(0, kPrefix.size()) == kPrefix &&
         name.substr(name.size() - kSuffix.size()) == kSuffix;
}

inline void save_cached_binary(const std::string& dir, const std::string& fingerprint,
                               std::uint64_t source_hash, std::size_t source_len,
                               const std::vector<unsigned char>& bin,
                               double cache_limit_bytes = 1e9, double stale_tmp_age_sec = 3600.0) {
  if (dir.empty() || bin.empty() || bin.size() > (16ULL << 20))
    return;
  std::error_code dir_ec;
  std::filesystem::create_directories(std::filesystem::u8path(dir), dir_ec);
  const std::string path = binary_cache_path(dir, fingerprint, source_hash, source_len);
  const auto tick =
      static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count());
  const std::string tmp = path + "." + std::to_string(tick) + ".tmp";
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open())
      return;
    const std::uint32_t fp_len = static_cast<std::uint32_t>(fingerprint.size());
    const std::uint64_t src_len64 = static_cast<std::uint64_t>(source_len);
    const std::uint64_t bin_len64 = static_cast<std::uint64_t>(bin.size());
    ofs.write("SMCLBIN1", 8);
    ofs.write(reinterpret_cast<const char*>(&fp_len), sizeof(fp_len));
    ofs.write(reinterpret_cast<const char*>(&source_hash), sizeof(source_hash));
    ofs.write(reinterpret_cast<const char*>(&src_len64), sizeof(src_len64));
    ofs.write(reinterpret_cast<const char*>(&bin_len64), sizeof(bin_len64));
    if (fp_len > 0)
      ofs.write(fingerprint.data(), static_cast<std::streamsize>(fp_len));
    ofs.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
    ofs.flush();
    if (!ofs) {
      ofs.close();
      std::remove(tmp.c_str());
      return;
    }
  }
  // std::rename() does not replace an existing file on Windows, so a damaged entry would stay.
  std::error_code rename_error;
  std::filesystem::rename(std::filesystem::u8path(tmp), std::filesystem::u8path(path),
                          rename_error);
  if (rename_error) {
    std::remove(tmp.c_str());
  }
  if (cache_limit_bytes > 0.0) {
    const auto keep_path = std::filesystem::u8path(path);
    std::error_code ec;
    const auto keep_canon = std::filesystem::weakly_canonical(keep_path, ec);
    smkov::cache::prune_directory_by_bytes(
        std::filesystem::u8path(dir), cache_limit_bytes, is_opencl_binary_name,
        [&](const std::filesystem::path& p) {
          std::error_code pec;
          const auto pc = std::filesystem::weakly_canonical(p, pec);
          return (!ec && !pec) ? (pc == keep_canon) : (p == keep_path);
        },
        stale_tmp_age_sec);
  }
}

inline cl::ScopedProgram build_program_cached(cl::cl_handle context, cl::cl_handle device_id,
                                              const std::string& fingerprint,
                                              const std::string& cache_dir, std::string_view source,
                                              std::uint64_t source_hash, bool& built_from_binary,
                                              std::string& err, const char* label = "OpenCL",
                                              std::size_t log_limit = 0) {
  built_from_binary = false;
  const cl::Api& a = cl::api();
  if (!cache_dir.empty() && a.CreateProgramWithBinary != nullptr && a.GetProgramInfo != nullptr) {
    std::vector<unsigned char> cached_bin;
    if (load_cached_binary(cache_dir, fingerprint, source_hash, source.size(), cached_bin)) {
      const std::size_t bin_len = cached_bin.size();
      const unsigned char* bin_ptr = cached_bin.data();
      cl::cl_int bin_st = cl::kSuccess;
      cl::cl_int st = cl::kSuccess;
      cl::ScopedProgram bin_prog(
          a.CreateProgramWithBinary(context, 1, &device_id, &bin_len, &bin_ptr, &bin_st, &st));
      if (bin_prog && st == cl::kSuccess && bin_st == cl::kSuccess &&
          a.BuildProgram(bin_prog.get(), 1, &device_id, "", nullptr, nullptr) == cl::kSuccess) {
        built_from_binary = true;
        return bin_prog;
      }
    }
  }

  cl::ScopedProgram prog =
      cl::build_program_from_source(context, device_id, source, err, label, log_limit);
  if (!prog) {
    return {};
  }

  if (!cache_dir.empty() && a.GetProgramInfo != nullptr) {
    std::size_t bin_size = 0;
    if (a.GetProgramInfo(prog.get(), cl::kProgramBinarySizes, sizeof(bin_size), &bin_size,
                         nullptr) == cl::kSuccess &&
        bin_size > 0 && bin_size <= (16ULL << 20)) {
      std::vector<unsigned char> bin(bin_size);
      unsigned char* bin_ptr = bin.data();
      if (a.GetProgramInfo(prog.get(), cl::kProgramBinaries, sizeof(bin_ptr), &bin_ptr, nullptr) ==
          cl::kSuccess) {
        save_cached_binary(cache_dir, fingerprint, source_hash, source.size(), bin);
      }
    }
  }
  return prog;
}

}  // namespace detail
}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_DETAIL_BINARY_CACHE_H
