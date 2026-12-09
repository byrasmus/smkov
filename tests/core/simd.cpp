// Standalone verification of where SIMD packs are stored. A pack wider than the
// instruction set of the translation unit still needs the alignment of its
// vector, because the solvers read and write it in functions compiled for AVX2
// and AVX-512. Those use aligned moves, which fault on any other address.

#include <smkov/base/simd.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

static int failures = 0;

#if SM_HAVE_SIMD

namespace simd = smkov::simd;

template <class T>
static void check_storage(std::size_t alignment, const char* label) {
  if (alignof(T) != alignment) {
    std::fprintf(stderr, "FAIL %s: alignof=%zu want=%zu\n", label, alignof(T), alignment);
    ++failures;
  }
  // Keep the vectors alive, so that the allocator returns many different addresses.
  std::vector<std::vector<T>> blocks;
  int misaligned = 0;
  for (std::size_t n = 1; n <= 64; ++n) {
    blocks.emplace_back(n);
    const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(blocks.back().data());
    misaligned += address % alignment != 0;
  }
  if (misaligned != 0) {
    std::fprintf(stderr, "FAIL %s: %d of 64 heap blocks are misaligned\n", label, misaligned);
    ++failures;
  }
}

template <int W>
static void check_width() {
  const std::size_t alignment = W * sizeof(double);
  char label[32];
  std::snprintf(label, sizeof(label), "pack<%d>", W);
  check_storage<simd::pack<W>>(alignment, label);
  std::snprintf(label, sizeof(label), "mask<%d>", W);
  check_storage<simd::mask<W>>(alignment, label);
  std::snprintf(label, sizeof(label), "ipack<%d>", W);
  check_storage<simd::ipack<W>>(alignment, label);
  std::snprintf(label, sizeof(label), "dual_pack<%d>", W);
  check_storage<simd::dual_pack<W>>(alignment, label);
}

#endif  // SM_HAVE_SIMD

int main() {
#if SM_HAVE_SIMD
  check_width<2>();
  check_width<4>();
  check_width<8>();
#endif
  if (failures != 0) {
    std::fprintf(stderr, "%d SIMD storage checks failed\n", failures);
    return 1;
  }
  std::printf("SIMD storage checks passed\n");
  return 0;
}
