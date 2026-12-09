// Dual-register SIMD value and mask packs.

#ifndef SMKOV_DETAIL_SIMD_DUAL_H
#define SMKOV_DETAIL_SIMD_DUAL_H

#include <smkov/base/simd_pack.h>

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

#endif  // SMKOV_DETAIL_SIMD_DUAL_H
