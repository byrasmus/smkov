#ifndef SMKOV_C_API_SUPPORT_H
#define SMKOV_C_API_SUPPORT_H

#include <smkov/base/error.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>

#include "smkov/c_api.h"

namespace smkov_c {

struct Cancelled {
  const char* message;
};

inline void report(char* message, size_t size, const char* text) noexcept {
  if (!message || size == 0)
    return;
  const size_t n = std::min(size - 1, std::strlen(text));
  std::memcpy(message, text, n);
  message[n] = '\0';
}

template <class F>
int32_t invoke(char* message, size_t size, F action) noexcept {
  try {
    action();
    report(message, size, "");
    return SMKOV_V1_OK;
  } catch (const Cancelled& error) {
    report(message, size, error.message);
    return SMKOV_V1_CANCELLED;
  } catch (const std::exception& error) {
    report(message, size, error.what());
  } catch (...) {
    report(message, size, "Unknown native error.");
  }
  return SMKOV_V1_ERROR;
}

template <class Handle, class F>
int32_t invoke(Handle** out, char* message, size_t size, F create) noexcept {
  if (!out) {
    report(message, size, "A destination handle is required.");
    return SMKOV_V1_ERROR;
  }
  *out = nullptr;
  return invoke(message, size, [&] { *out = create().release(); });
}

inline void check_array(const void* data, size_t count, const char* name) {
  if (count != 0 && !data)
    smkov::fail("Missing %s array.", name);
  if (count > static_cast<size_t>(std::numeric_limits<int>::max()))
    smkov::fail("Too many %s.", name);
}

inline bool flag(int32_t value, const char* name) {
  if (value != 0 && value != 1)
    smkov::fail("`%s` must be 0 or 1.", name);
  return value == 1;
}

inline int device_index(const int32_t* index) {
  if (index && *index < 0)
    smkov::fail("`device_index` must be a non-negative OpenCL device index.");
  return index ? *index : -1;
}

}  // namespace smkov_c

#endif  // SMKOV_C_API_SUPPORT_H
