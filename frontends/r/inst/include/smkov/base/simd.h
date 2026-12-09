// smkov SIMD value type.
//
// `smkov::simd::pack<W>` holds W doubles and behaves like a `double`
// in arithmetic, so a function written once as
//
//   template <class real> real hazard(real t, real d, ...) { ... }
//
// can be evaluated for one duration (real = double) or for W durations at a
// time (real = pack<W>). Comparisons of packs give a `mask<W>`; use
// `select(mask, a, b)` where scalar code would write `mask ? a : b`.
//
// The implementation uses the portable GNU vector extensions (GCC, Clang),
// not CPU-specific intrinsics: the compiler lowers a pack to whatever
// instruction set the *calling* function is compiled for. Every operation is
// force-inlined so that this happens in the caller.

#ifndef SMKOV_SIMD_H
#define SMKOV_SIMD_H

#include <smkov/base/simd_dual.h>

namespace smkov {
namespace simd {

// ---- helpers shared by the scalar and pack implementations of the maths -----

namespace detail {

template <class T>
struct traits;

template <>
struct traits<double> {
  typedef uint64_t bits;
  typedef bool mask;
};

SM_INLINE uint64_t to_bits(double d) {
  uint64_t u;
  std::memcpy(&u, &d, sizeof(u));
  return u;
}
SM_INLINE double from_bits(uint64_t u, const double*) {
  double d;
  std::memcpy(&d, &u, sizeof(d));
  return d;
}
// lane mask from the lowest bit of an integer
SM_INLINE bool low_bit(uint64_t u, const double*) {
  return (u & 1) != 0;
}

#if SM_HAVE_SIMD
template <int W>
struct traits<pack<W>> {
  typedef ipack<W> bits;
  typedef simd::mask<W> mask;
};
template <int W>
SM_INLINE ipack<W> to_bits(const pack<W>& x) {
  return ipack<W>((typename vt<W>::u)x.v, 0);
}
template <int W>
SM_INLINE pack<W> from_bits(const ipack<W>& u, const pack<W>*) {
  return pack<W>((typename vt<W>::f)u.u, 0);
}
template <int W>
SM_INLINE simd::mask<W> low_bit(const ipack<W>& u, const pack<W>*) {
  return simd::mask<W>(static_cast<uint64_t>(0) - (u.u & static_cast<uint64_t>(1)), 0);
}
#endif

template <class T>
SM_INLINE T bits_to(const typename traits<T>::bits& u) {
  return from_bits(u, static_cast<const T*>(nullptr));
}
template <class T>
SM_INLINE typename traits<T>::mask bit_mask(const typename traits<T>::bits& u) {
  return low_bit(u, static_cast<const T*>(nullptr));
}

}  // namespace detail
}  // namespace simd
}  // namespace smkov

#endif
