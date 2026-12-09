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

#ifndef SMKOV_BASE_SIMD_H
#define SMKOV_BASE_SIMD_H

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

#if SM_HAVE_SIMD

namespace smkov {
namespace simd {

template <int W>
struct vt;
#define SM_DEFINE_VT(W)                                     \
  template <>                                               \
  struct vt<W> {                                            \
    typedef double f __attribute__((vector_size(8 * W)));   \
    typedef uint64_t u __attribute__((vector_size(8 * W))); \
    typedef int64_t s __attribute__((vector_size(8 * W)));  \
  };
SM_DEFINE_VT(2)
SM_DEFINE_VT(4)
SM_DEFINE_VT(8)
#undef SM_DEFINE_VT

// The three value types below wrap a GNU vector. They have user-written copy
// constructors on purpose: such types are always passed and returned through
// memory, so their calling convention does not depend on the instruction set
// a function is compiled for. In practice every function here is inlined.
//
// They also state their alignment. GCC caps alignof() of a vector at the widest
// register of the translation unit, 16 bytes for baseline x86-64, and
// std::vector allocates by alignof(). The functions compiled for AVX2 and
// AVX-512 use aligned 32- and 64-byte moves on the same objects.

// Lane-wise truth value: all bits set (true) or clear (false) per lane.
template <int W>
struct alignas(8 * W) mask {
  typedef typename vt<W>::u uvec;
  uvec m;
  SM_INLINE mask() = default;
  SM_INLINE mask(const mask& o) : m(o.m) {}
  SM_INLINE mask& operator=(const mask& o) {
    m = o.m;
    return *this;
  }
  SM_INLINE mask(const uvec& x, int) : m(x) {}
  SM_INLINE mask(bool b) {
    const uint64_t v = b ? ~static_cast<uint64_t>(0) : 0;
    for (int i = 0; i < W; ++i)
      m[i] = v;
  }
};

template <int W>
SM_INLINE mask<W> operator&(const mask<W>& a, const mask<W>& b) {
  return mask<W>(a.m & b.m, 0);
}
template <int W>
SM_INLINE mask<W> operator|(const mask<W>& a, const mask<W>& b) {
  return mask<W>(a.m | b.m, 0);
}
template <int W>
SM_INLINE mask<W> operator^(const mask<W>& a, const mask<W>& b) {
  return mask<W>(a.m ^ b.m, 0);
}
template <int W>
SM_INLINE mask<W> operator&&(const mask<W>& a, const mask<W>& b) {
  return mask<W>(a.m & b.m, 0);
}
template <int W>
SM_INLINE mask<W> operator||(const mask<W>& a, const mask<W>& b) {
  return mask<W>(a.m | b.m, 0);
}
template <int W>
SM_INLINE mask<W> operator!(const mask<W>& a) {
  return mask<W>(~a.m, 0);
}

template <int W>
SM_INLINE bool any(const mask<W>& a) {
#if defined(__AVX__)
  if constexpr (W == 4)
    return __builtin_ia32_movmskpd256((typename vt<4>::f)a.m) != 0;
  if constexpr (W == 8) {
    typename vt<4>::u lo, hi;
    std::memcpy(&lo, &a.m, 32);
    std::memcpy(&hi, reinterpret_cast<const char*>(&a.m) + 32, 32);
    return __builtin_ia32_movmskpd256((typename vt<4>::f)(lo | hi)) != 0;
  }
#endif
#if defined(__SSE2__)
  if constexpr (W == 2)
    return __builtin_ia32_movmskpd((typename vt<2>::f)a.m) != 0;
  if constexpr (W == 4) {
    // Also used inside target("avx2,fma") clones when the translation unit is
    // compiled with baseline x86-64 flags (so __AVX__ is not predefined).
    typename vt<2>::u lo, hi;
    std::memcpy(&lo, &a.m, 16);
    std::memcpy(&hi, reinterpret_cast<const char*>(&a.m) + 16, 16);
    return __builtin_ia32_movmskpd((typename vt<2>::f)(lo | hi)) != 0;
  }
  if constexpr (W == 8) {
    typename vt<2>::u m0, m1, m2, m3;
    std::memcpy(&m0, &a.m, 16);
    std::memcpy(&m1, reinterpret_cast<const char*>(&a.m) + 16, 16);
    std::memcpy(&m2, reinterpret_cast<const char*>(&a.m) + 32, 16);
    std::memcpy(&m3, reinterpret_cast<const char*>(&a.m) + 48, 16);
    return __builtin_ia32_movmskpd((typename vt<2>::f)((m0 | m1) | (m2 | m3))) != 0;
  }
#elif defined(__aarch64__) || defined(_M_ARM64)
  if constexpr (W == 2) {
    uint64x2_t v;
    std::memcpy(&v, &a.m, 16);
    return vmaxvq_u32(vreinterpretq_u32_u64(v)) != 0;
  }
  if constexpr (W == 4) {
    uint64x2_t lo;
    uint64x2_t hi;
    std::memcpy(&lo, &a.m, 16);
    std::memcpy(&hi, reinterpret_cast<const char*>(&a.m) + 16, 16);
    return vmaxvq_u32(vreinterpretq_u32_u64(vorrq_u64(lo, hi))) != 0;
  }
  if constexpr (W == 8) {
    uint64x2_t m0;
    uint64x2_t m1;
    uint64x2_t m2;
    uint64x2_t m3;
    std::memcpy(&m0, &a.m, 16);
    std::memcpy(&m1, reinterpret_cast<const char*>(&a.m) + 16, 16);
    std::memcpy(&m2, reinterpret_cast<const char*>(&a.m) + 32, 16);
    std::memcpy(&m3, reinterpret_cast<const char*>(&a.m) + 48, 16);
    const uint64x2_t r = vorrq_u64(vorrq_u64(m0, m1), vorrq_u64(m2, m3));
    return vmaxvq_u32(vreinterpretq_u32_u64(r)) != 0;
  }
#endif
  uint64_t r = 0;
  for (int i = 0; i < W; ++i)
    r |= a.m[i];
  return r != 0;
}
template <int W>
SM_INLINE bool all(const mask<W>& a) {
#if defined(__AVX__)
  if constexpr (W == 4)
    return __builtin_ia32_movmskpd256((typename vt<4>::f)a.m) == 15;
  if constexpr (W == 8) {
    typename vt<4>::u lo, hi;
    std::memcpy(&lo, &a.m, 32);
    std::memcpy(&hi, reinterpret_cast<const char*>(&a.m) + 32, 32);
    return __builtin_ia32_movmskpd256((typename vt<4>::f)(lo & hi)) == 15;
  }
#endif
#if defined(__SSE2__)
  if constexpr (W == 2)
    return __builtin_ia32_movmskpd((typename vt<2>::f)a.m) == 3;
  if constexpr (W == 4) {
    typename vt<2>::u lo, hi;
    std::memcpy(&lo, &a.m, 16);
    std::memcpy(&hi, reinterpret_cast<const char*>(&a.m) + 16, 16);
    return __builtin_ia32_movmskpd((typename vt<2>::f)(lo & hi)) == 3;
  }
  if constexpr (W == 8) {
    typename vt<2>::u m0, m1, m2, m3;
    std::memcpy(&m0, &a.m, 16);
    std::memcpy(&m1, reinterpret_cast<const char*>(&a.m) + 16, 16);
    std::memcpy(&m2, reinterpret_cast<const char*>(&a.m) + 32, 16);
    std::memcpy(&m3, reinterpret_cast<const char*>(&a.m) + 48, 16);
    return __builtin_ia32_movmskpd((typename vt<2>::f)((m0 & m1) & (m2 & m3))) == 3;
  }
#elif defined(__aarch64__) || defined(_M_ARM64)
  if constexpr (W == 2) {
    uint64x2_t v;
    std::memcpy(&v, &a.m, 16);
    return vminvq_u32(vreinterpretq_u32_u64(v)) != 0;
  }
  if constexpr (W == 4) {
    uint64x2_t lo;
    uint64x2_t hi;
    std::memcpy(&lo, &a.m, 16);
    std::memcpy(&hi, reinterpret_cast<const char*>(&a.m) + 16, 16);
    return vminvq_u32(vreinterpretq_u32_u64(vandq_u64(lo, hi))) != 0;
  }
  if constexpr (W == 8) {
    uint64x2_t m0;
    uint64x2_t m1;
    uint64x2_t m2;
    uint64x2_t m3;
    std::memcpy(&m0, &a.m, 16);
    std::memcpy(&m1, reinterpret_cast<const char*>(&a.m) + 16, 16);
    std::memcpy(&m2, reinterpret_cast<const char*>(&a.m) + 32, 16);
    std::memcpy(&m3, reinterpret_cast<const char*>(&a.m) + 48, 16);
    const uint64x2_t r = vandq_u64(vandq_u64(m0, m1), vandq_u64(m2, m3));
    return vminvq_u32(vreinterpretq_u32_u64(r)) != 0;
  }
#endif
  uint64_t r = ~static_cast<uint64_t>(0);
  for (int i = 0; i < W; ++i)
    r &= a.m[i];
  return r != 0;
}

// W unsigned 64-bit integers (the bit patterns of a pack).
template <int W>
struct alignas(8 * W) ipack {
  typedef typename vt<W>::u uvec;
  uvec u;
  SM_INLINE ipack() = default;
  SM_INLINE ipack(const ipack& o) : u(o.u) {}
  SM_INLINE ipack& operator=(const ipack& o) {
    u = o.u;
    return *this;
  }
  SM_INLINE ipack(const uvec& x, int) : u(x) {}
};
#define SM_IPACK_BINOP(op)                                               \
  template <int W>                                                       \
  SM_INLINE ipack<W> operator op(const ipack<W>& a, const ipack<W>& b) { \
    return ipack<W>(a.u op b.u, 0);                                      \
  }                                                                      \
  template <int W>                                                       \
  SM_INLINE ipack<W> operator op(const ipack<W>& a, uint64_t b) {        \
    return ipack<W>(a.u op b, 0);                                        \
  }
SM_IPACK_BINOP(+)
SM_IPACK_BINOP(-)
SM_IPACK_BINOP(&)
SM_IPACK_BINOP(|)
SM_IPACK_BINOP(^)
#undef SM_IPACK_BINOP
template <int W>
SM_INLINE ipack<W> operator<<(const ipack<W>& a, int n) {
  return ipack<W>(a.u << n, 0);
}
template <int W>
SM_INLINE ipack<W> operator>>(const ipack<W>& a, int n) {
  return ipack<W>(a.u >> n, 0);
}

template <int W>
struct alignas(8 * W) pack {
  typedef typename vt<W>::f vec;
  typedef typename vt<W>::u uvec;
  static constexpr int width = W;
  vec v;

  SM_INLINE pack() = default;
  SM_INLINE pack(const pack& o) : v(o.v) {}
  SM_INLINE pack& operator=(const pack& o) {
    v = o.v;
    return *this;
  }
  SM_INLINE pack(double x) {
    for (int i = 0; i < W; ++i)
      v[i] = x;
  }
  SM_INLINE pack(const vec& x, int) : v(x) {}

  static SM_INLINE pack load(const double* p) {
    pack r;
    std::memcpy(&r.v, p, sizeof(vec));
    return r;
  }
  SM_INLINE void store(double* p) const {
    std::memcpy(p, &v, sizeof(vec));
  }
  SM_INLINE double operator[](int i) const {
    return v[i];
  }

  SM_INLINE pack& operator+=(const pack& o) {
    v = v + o.v;
    return *this;
  }
  SM_INLINE pack& operator-=(const pack& o) {
    v = v - o.v;
    return *this;
  }
  SM_INLINE pack& operator*=(const pack& o) {
    v = v * o.v;
    return *this;
  }
  SM_INLINE pack& operator/=(const pack& o) {
    v = v / o.v;
    return *this;
  }
  SM_INLINE pack& operator+=(double o) {
    v = v + o;
    return *this;
  }
  SM_INLINE pack& operator-=(double o) {
    v = v - o;
    return *this;
  }
  SM_INLINE pack& operator*=(double o) {
    v = v * o;
    return *this;
  }
  SM_INLINE pack& operator/=(double o) {
    v = v / o;
    return *this;
  }
};

#define SM_PACK_BINOP(op)                                             \
  template <int W>                                                    \
  SM_INLINE pack<W> operator op(const pack<W>& a, const pack<W>& b) { \
    return pack<W>(a.v op b.v, 0);                                    \
  }                                                                   \
  template <int W>                                                    \
  SM_INLINE pack<W> operator op(const pack<W>& a, double b) {         \
    return pack<W>(a.v op b, 0);                                      \
  }                                                                   \
  template <int W>                                                    \
  SM_INLINE pack<W> operator op(double a, const pack<W>& b) {         \
    return pack<W>(a op b.v, 0);                                      \
  }
SM_PACK_BINOP(+)
SM_PACK_BINOP(-)
SM_PACK_BINOP(*)
SM_PACK_BINOP(/)
#undef SM_PACK_BINOP

template <int W>
SM_INLINE pack<W> operator-(const pack<W>& a) {
  return pack<W>(-a.v, 0);
}
template <int W>
SM_INLINE pack<W> operator+(const pack<W>& a) {
  return a;
}

#define SM_PACK_CMP(op)                                               \
  template <int W>                                                    \
  SM_INLINE mask<W> operator op(const pack<W>& a, const pack<W>& b) { \
    return mask<W>((typename vt<W>::u)(a.v op b.v), 0);               \
  }                                                                   \
  template <int W>                                                    \
  SM_INLINE mask<W> operator op(const pack<W>& a, double b) {         \
    return a op pack<W>(b);                                           \
  }                                                                   \
  template <int W>                                                    \
  SM_INLINE mask<W> operator op(double a, const pack<W>& b) {         \
    return pack<W>(a) op b;                                           \
  }
SM_PACK_CMP(<)
SM_PACK_CMP(<=)
SM_PACK_CMP(>)
SM_PACK_CMP(>=)
SM_PACK_CMP(==)
SM_PACK_CMP(!=)
#undef SM_PACK_CMP

// select(m, a, b): a where m is true, b elsewhere (the SIMD form of m ? a : b).
template <int W>
SM_INLINE pack<W> select(const mask<W>& m, const pack<W>& a, const pack<W>& b) {
  typedef typename vt<W>::s svec;
  return pack<W>((svec)m.m ? a.v : b.v, 0);
}
template <int W>
SM_INLINE pack<W> select(const mask<W>& m, const pack<W>& a, double b) {
  return select(m, a, pack<W>(b));
}
template <int W>
SM_INLINE pack<W> select(const mask<W>& m, double a, const pack<W>& b) {
  return select(m, pack<W>(a), b);
}
template <int W>
SM_INLINE pack<W> select(const mask<W>& m, double a, double b) {
  return select(m, pack<W>(a), pack<W>(b));
}

// indicator(m): 1 where the condition holds, 0 elsewhere.
template <int W>
SM_INLINE pack<W> indicator(const mask<W>& m) {
  return select(m, pack<W>(1.0), pack<W>(0.0));
}

// A condition times a value, as in (d >= 0.25) * amount: the value where the
// condition holds and exactly 0 elsewhere (also where the value is not finite).
template <int W>
SM_INLINE pack<W> operator*(const mask<W>& m, const pack<W>& a) {
  return select(m, a, pack<W>(0.0));
}
template <int W>
SM_INLINE pack<W> operator*(const pack<W>& a, const mask<W>& m) {
  return select(m, a, pack<W>(0.0));
}
template <int W>
SM_INLINE pack<W> operator*(const mask<W>& m, double a) {
  return select(m, pack<W>(a), pack<W>(0.0));
}
template <int W>
SM_INLINE pack<W> operator*(double a, const mask<W>& m) {
  return select(m, pack<W>(a), pack<W>(0.0));
}

}  // namespace simd
}  // namespace smkov

#endif  // SM_HAVE_SIMD

#if SM_HAVE_SIMD

namespace smkov {
namespace simd {

// ---- dual-register packs (2x unrolled hardware-width SIMD) ------------------
// Two independent pack<W> values processed together without widening GNU
// vector_size beyond the hardware register width (avoiding 512-bit stack spills
// on 256-bit AVX2 and doubling ILP on serial polynomial and elementary chains).

template <int W>
struct dual_mask {
  mask<W> lo;
  mask<W> hi;
  SM_INLINE dual_mask() = default;
  SM_INLINE dual_mask(const dual_mask& o) : lo(o.lo), hi(o.hi) {}
  SM_INLINE dual_mask& operator=(const dual_mask& o) {
    lo = o.lo;
    hi = o.hi;
    return *this;
  }
  SM_INLINE dual_mask(const mask<W>& a, const mask<W>& b) : lo(a), hi(b) {}
  SM_INLINE dual_mask(bool b) : lo(b), hi(b) {}
};

template <int W>
SM_INLINE dual_mask<W> operator&(const dual_mask<W>& a, const dual_mask<W>& b) {
  return dual_mask<W>(a.lo & b.lo, a.hi & b.hi);
}
template <int W>
SM_INLINE dual_mask<W> operator|(const dual_mask<W>& a, const dual_mask<W>& b) {
  return dual_mask<W>(a.lo | b.lo, a.hi | b.hi);
}
template <int W>
SM_INLINE dual_mask<W> operator^(const dual_mask<W>& a, const dual_mask<W>& b) {
  return dual_mask<W>(a.lo ^ b.lo, a.hi ^ b.hi);
}
template <int W>
SM_INLINE dual_mask<W> operator&&(const dual_mask<W>& a, const dual_mask<W>& b) {
  return dual_mask<W>(a.lo & b.lo, a.hi & b.hi);
}
template <int W>
SM_INLINE dual_mask<W> operator||(const dual_mask<W>& a, const dual_mask<W>& b) {
  return dual_mask<W>(a.lo | b.lo, a.hi | b.hi);
}
template <int W>
SM_INLINE dual_mask<W> operator!(const dual_mask<W>& a) {
  return dual_mask<W>(!a.lo, !a.hi);
}
template <int W>
SM_INLINE bool any(const dual_mask<W>& a) {
  return any(a.lo) || any(a.hi);
}
template <int W>
SM_INLINE bool all(const dual_mask<W>& a) {
  return all(a.lo) && all(a.hi);
}

template <int W>
struct dual_pack {
  static constexpr int width = 2 * W;
  pack<W> lo;
  pack<W> hi;

  SM_INLINE dual_pack() = default;
  SM_INLINE dual_pack(const dual_pack& o) : lo(o.lo), hi(o.hi) {}
  SM_INLINE dual_pack& operator=(const dual_pack& o) {
    lo = o.lo;
    hi = o.hi;
    return *this;
  }
  SM_INLINE dual_pack(double x) : lo(x), hi(x) {}
  SM_INLINE dual_pack(const pack<W>& a, const pack<W>& b) : lo(a), hi(b) {}

  static SM_INLINE dual_pack load(const double* p) {
    return dual_pack(pack<W>::load(p), pack<W>::load(p + W));
  }
  SM_INLINE void store(double* p) const {
    lo.store(p);
    hi.store(p + W);
  }
  SM_INLINE double operator[](int i) const {
    return i < W ? lo[i] : hi[i - W];
  }

  SM_INLINE dual_pack& operator+=(const dual_pack& o) {
    lo += o.lo;
    hi += o.hi;
    return *this;
  }
  SM_INLINE dual_pack& operator-=(const dual_pack& o) {
    lo -= o.lo;
    hi -= o.hi;
    return *this;
  }
  SM_INLINE dual_pack& operator*=(const dual_pack& o) {
    lo *= o.lo;
    hi *= o.hi;
    return *this;
  }
  SM_INLINE dual_pack& operator/=(const dual_pack& o) {
    lo /= o.lo;
    hi /= o.hi;
    return *this;
  }
  SM_INLINE dual_pack& operator+=(double o) {
    lo += o;
    hi += o;
    return *this;
  }
  SM_INLINE dual_pack& operator-=(double o) {
    lo -= o;
    hi -= o;
    return *this;
  }
  SM_INLINE dual_pack& operator*=(double o) {
    lo *= o;
    hi *= o;
    return *this;
  }
  SM_INLINE dual_pack& operator/=(double o) {
    lo /= o;
    hi /= o;
    return *this;
  }
};

#define SM_DUAL_BINOP(op)                                                            \
  template <int W>                                                                   \
  SM_INLINE dual_pack<W> operator op(const dual_pack<W>& a, const dual_pack<W>& b) { \
    return dual_pack<W>(a.lo op b.lo, a.hi op b.hi);                                 \
  }                                                                                  \
  template <int W>                                                                   \
  SM_INLINE dual_pack<W> operator op(const dual_pack<W>& a, double b) {              \
    return dual_pack<W>(a.lo op b, a.hi op b);                                       \
  }                                                                                  \
  template <int W>                                                                   \
  SM_INLINE dual_pack<W> operator op(double a, const dual_pack<W>& b) {              \
    return dual_pack<W>(a op b.lo, a op b.hi);                                       \
  }
SM_DUAL_BINOP(+)
SM_DUAL_BINOP(-)
SM_DUAL_BINOP(*)
SM_DUAL_BINOP(/)
#undef SM_DUAL_BINOP

template <int W>
SM_INLINE dual_pack<W> operator-(const dual_pack<W>& a) {
  return dual_pack<W>(-a.lo, -a.hi);
}
template <int W>
SM_INLINE dual_pack<W> operator+(const dual_pack<W>& a) {
  return a;
}

#define SM_DUAL_CMP(op)                                                              \
  template <int W>                                                                   \
  SM_INLINE dual_mask<W> operator op(const dual_pack<W>& a, const dual_pack<W>& b) { \
    return dual_mask<W>(a.lo op b.lo, a.hi op b.hi);                                 \
  }                                                                                  \
  template <int W>                                                                   \
  SM_INLINE dual_mask<W> operator op(const dual_pack<W>& a, double b) {              \
    return dual_mask<W>(a.lo op b, a.hi op b);                                       \
  }                                                                                  \
  template <int W>                                                                   \
  SM_INLINE dual_mask<W> operator op(double a, const dual_pack<W>& b) {              \
    return dual_mask<W>(a op b.lo, a op b.hi);                                       \
  }
SM_DUAL_CMP(<)
SM_DUAL_CMP(<=)
SM_DUAL_CMP(>)
SM_DUAL_CMP(>=)
SM_DUAL_CMP(==)
SM_DUAL_CMP(!=)
#undef SM_DUAL_CMP

template <int W>
SM_INLINE dual_pack<W> select(const dual_mask<W>& m, const dual_pack<W>& a, const dual_pack<W>& b) {
  return dual_pack<W>(select(m.lo, a.lo, b.lo), select(m.hi, a.hi, b.hi));
}
template <int W>
SM_INLINE dual_pack<W> select(const dual_mask<W>& m, const dual_pack<W>& a, double b) {
  return dual_pack<W>(select(m.lo, a.lo, b), select(m.hi, a.hi, b));
}
template <int W>
SM_INLINE dual_pack<W> select(const dual_mask<W>& m, double a, const dual_pack<W>& b) {
  return dual_pack<W>(select(m.lo, a, b.lo), select(m.hi, a, b.hi));
}
template <int W>
SM_INLINE dual_pack<W> select(const dual_mask<W>& m, double a, double b) {
  return dual_pack<W>(select(m.lo, a, b), select(m.hi, a, b));
}
template <int W>
SM_INLINE dual_pack<W> indicator(const dual_mask<W>& m) {
  return dual_pack<W>(indicator(m.lo), indicator(m.hi));
}
template <int W>
SM_INLINE dual_pack<W> operator*(const dual_mask<W>& m, const dual_pack<W>& a) {
  return dual_pack<W>(m.lo * a.lo, m.hi * a.hi);
}
template <int W>
SM_INLINE dual_pack<W> operator*(const dual_pack<W>& a, const dual_mask<W>& m) {
  return dual_pack<W>(a.lo * m.lo, a.hi * m.hi);
}
template <int W>
SM_INLINE dual_pack<W> operator*(const dual_mask<W>& m, double a) {
  return dual_pack<W>(m.lo * a, m.hi * a);
}
template <int W>
SM_INLINE dual_pack<W> operator*(double a, const dual_mask<W>& m) {
  return dual_pack<W>(a * m.lo, a * m.hi);
}

}  // namespace simd
}  // namespace smkov

#endif  // SM_HAVE_SIMD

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

#endif  // SMKOV_BASE_SIMD_H
