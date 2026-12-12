// smkov errors: the one exception type the engine throws.
//
// Every message is complete, so a binding passes it on unchanged (as an R
// error, a Python exception, ...). No language runtime is included.

#ifndef SMKOV_BASE_ERROR_H
#define SMKOV_BASE_ERROR_H

#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace smkov {

// An invalid spec, input or call. The message is complete; bindings pass it on.
struct error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// The standard attribute comes first: Clang rejects one after a GNU attribute.
[[noreturn]]
#if defined(__GNUC__)
__attribute__((format(printf, 1, 2)))
#endif
inline void fail(const char* fmt, ...) {
  char buf[1024];
  va_list ap;
  va_start(ap, fmt);
  va_list again;
  va_copy(again, ap);
  const int length = std::vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  std::string message(buf);
  // Compiler and driver logs can be longer than the buffer.
  if (length >= static_cast<int>(sizeof buf)) {
    message.resize(static_cast<std::size_t>(length) + 1u);
    std::vsnprintf(&message[0], message.size(), fmt, again);
    message.resize(static_cast<std::size_t>(length));
  }
  va_end(again);
  throw error(message);
}

}  // namespace smkov

namespace smkov {
namespace detail {

inline std::size_t checked_size_product(std::size_t a, std::size_t b, std::size_t limit,
                                        const char* message) {
  if (a != 0 && b > limit / a) {
    fail("%s", message);
  }
  return a * b;
}

}  // namespace detail
}  // namespace smkov

#endif  // SMKOV_BASE_ERROR_H
