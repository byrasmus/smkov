#ifndef SMKOV_GLM_DETAIL_GLM_VECTOR_H
#define SMKOV_GLM_DETAIL_GLM_VECTOR_H

#include <smkov/base/simd.h>

namespace smkov::glm::detail {

// Keep multiplication order for callers that previously accumulated src * scale.
template <int W, bool ScaleFirst = true>
SM_INLINE void axpy_row(double* __restrict__ dst, const double* __restrict__ src, double scale,
                        int size) {
  int col = 0;
#if SM_HAVE_SIMD
  if constexpr (W >= 2) {
    using Pack = smkov::simd::pack<W>;
    const Pack packed_scale(scale);
    for (; col + W <= size; col += W) {
      const Pack values = Pack::load(src + col);
      const Pack scaled = ScaleFirst ? packed_scale * values : values * packed_scale;
      (Pack::load(dst + col) + scaled).store(dst + col);
    }
  }
#endif
  for (; col < size; ++col) {
    dst[col] += ScaleFirst ? scale * src[col] : src[col] * scale;
  }
}

}  // namespace smkov::glm::detail

#endif  // SMKOV_GLM_DETAIL_GLM_VECTOR_H
