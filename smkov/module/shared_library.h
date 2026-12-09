// Platform loader for compiled modules and optional runtimes.

#ifndef SMKOV_RUNTIME_SHARED_LIBRARY_H
#define SMKOV_RUNTIME_SHARED_LIBRARY_H

#include <cstring>
#include <filesystem>
#include <memory>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace smkov {
namespace runtime {

class SharedLibrary {
 public:
#ifdef _WIN32
  using PathChar = wchar_t;
#else
  using PathChar = char;
#endif

  explicit SharedLibrary(const PathChar* path) noexcept {
    open(path);
  }
  explicit SharedLibrary(const std::filesystem::path& path) noexcept
      : SharedLibrary(path.c_str()) {}
  ~SharedLibrary() {
    if (handle_ != nullptr) {
#ifdef _WIN32
      FreeLibrary(handle_);
#else
      dlclose(handle_);
#endif
    }
  }

  SharedLibrary(const SharedLibrary&) = delete;
  SharedLibrary& operator=(const SharedLibrary&) = delete;

  // A second path is only tried when the first path could not be loaded.
  void open(const PathChar* path) noexcept {
    if (handle_ != nullptr)
      return;
#ifdef _WIN32
    handle_ = LoadLibraryW(path);
#else
    handle_ = dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
  }

  explicit operator bool() const noexcept {
    return handle_ != nullptr;
  }

  template <class Function>
  Function symbol(const char* name) const noexcept {
    if (handle_ == nullptr)
      return nullptr;
#ifdef _WIN32
    const auto address = GetProcAddress(handle_, name);
#else
    void* const address = dlsym(handle_, name);
#endif
    Function fn = nullptr;
    static_assert(sizeof(fn) == sizeof(address), "unexpected dynamic symbol representation");
    std::memcpy(&fn, &address, sizeof(fn));
    return fn;
  }

  // Process-wide dispatch tables can outlive the order of static destruction.
  void keep_for_process() noexcept {
    handle_ = nullptr;
  }

 private:
#ifdef _WIN32
  HMODULE handle_ = nullptr;
#else
  void* handle_ = nullptr;
#endif
};

inline std::shared_ptr<SharedLibrary> open_shared_library(const std::filesystem::path& path) {
  return std::make_shared<SharedLibrary>(path);
}

}  // namespace runtime

namespace detail {
using runtime::SharedLibrary;
}  // namespace detail
}  // namespace smkov

#endif  // SMKOV_RUNTIME_SHARED_LIBRARY_H
