// Compiler capability macros and scalar SIMD-compatible operations.

#ifndef SMKOV_DETAIL_SIMD_BASE_H
#define SMKOV_DETAIL_SIMD_BASE_H

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__GNUC__) || defined(__clang__)
#define SM_HAVE_SIMD 1
#define SM_INLINE inline __attribute__((always_inline))
#define SM_COLD inline __attribute__((noinline, cold))
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif
#else
#define SM_HAVE_SIMD 0
#define SM_INLINE inline
#define SM_COLD inline
#endif

namespace smkov {
namespace simd {

// ---- scalar forms (real = double) ------------------------------------------

SM_INLINE double select(bool m, double a, double b) {
  return m ? a : b;
}
// indicator(m): 1 where the condition holds, 0 elsewhere
SM_INLINE double indicator(bool m) {
  return m ? 1.0 : 0.0;
}
SM_INLINE bool any(bool m) {
  return m;
}
SM_INLINE bool all(bool m) {
  return m;
}

}  // namespace simd
}  // namespace smkov

#endif  // SMKOV_DETAIL_SIMD_BASE_H
