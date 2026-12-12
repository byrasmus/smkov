// Standalone verification of where SIMD packs are stored. A pack wider than the
// instruction set of the translation unit still needs the alignment of its
// vector, because the solvers read and write it in functions compiled for AVX2
// and AVX-512. Those use aligned moves, which fault on any other address.

#include <smkov/base/fastmath.h>
#include <smkov/base/simd.h>
#include <smkov/cpu/plugin.h>
#include <smkov/cpu/solver.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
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

// Every lane of a comparison and a selection against the same operation on one
// number, with NaN, infinities and both zeros in every lane.
template <int W>
static void check_masks() {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double values[] = {0.0, -0.0, 1.0, -1.0, inf, -inf, nan, 2.5};
  constexpr int kValues = 8;
  int wrong = 0;
  for (int shift = 0; shift < kValues * kValues; ++shift) {
    double a[W];
    double b[W];
    for (int i = 0; i < W; ++i) {
      a[i] = values[(shift + i) % kValues];
      b[i] = values[(shift / kValues + 3 * i) % kValues];
    }
    const auto pa = simd::pack<W>::load(a);
    const auto pb = simd::pack<W>::load(b);
    const auto below = pa < pb;
    double selected[W];
    double ones[W];
    double product[W];
    simd::select(below, pa, pb).store(selected);
    simd::indicator(pa != pb).store(ones);
    (below * pa).store(product);
    bool any_below = false;
    bool all_below = true;
    for (int i = 0; i < W; ++i) {
      const bool is_below = a[i] < b[i];
      any_below = any_below || is_below;
      all_below = all_below && is_below;
      const double want = is_below ? a[i] : b[i];
      wrong += !(std::isnan(want)
                     ? std::isnan(selected[i])
                     : selected[i] == want && std::signbit(selected[i]) == std::signbit(want));
      wrong += ones[i] != (a[i] != b[i] ? 1.0 : 0.0);
      // Zero where the condition fails, also when the value is not finite.
      wrong += product[i] != (is_below ? a[i] : 0.0);
    }
    wrong += simd::any(below) != any_below;
    wrong += simd::all(below) != all_below;
  }
  if (wrong != 0) {
    std::fprintf(stderr, "FAIL masks of pack<%d>: %d wrong\n", W, wrong);
    ++failures;
  }
}

// Rows and points of every length around the lane width. The last group is padded,
// and nothing may be written after the row.
template <int W>
static void check_row_lengths() {
  const auto f = [](auto t, auto d) { return (d + 1.0) * (t - 0.25 * d); };
  int wrong = 0;
  for (int n = 1; n <= 4 * W + 3; ++n) {
    std::vector<double> t(static_cast<std::size_t>(n));
    std::vector<double> d(t.size());
    for (int k = 0; k < n; ++k) {
      t[static_cast<std::size_t>(k)] = 3.0 + k;
      d[static_cast<std::size_t>(k)] = 0.5 * k;
    }
    std::vector<double> row(t.size() + 1, -7.0);
    std::vector<double> points(t.size() + 1, -7.0);
    smkov::detail::row_simd<W>(f, 3.0, d.data(), n, row.data());
    smkov::detail::points_simd<W>(f, t.data(), d.data(), n, points.data());
    for (std::size_t k = 0; k < t.size(); ++k) {
      wrong += row[k] != (d[k] + 1.0) * (3.0 - 0.25 * d[k]);
      wrong += points[k] != (d[k] + 1.0) * (t[k] - 0.25 * d[k]);
    }
    wrong += row.back() != -7.0;
    wrong += points.back() != -7.0;
  }
  if (wrong != 0) {
    std::fprintf(stderr, "FAIL rows of pack<%d>: %d wrong\n", W, wrong);
    ++failures;
  }
}

#endif  // SM_HAVE_SIMD

// This scan is the last check before a result is returned. One value that is not
// finite must be found at every position, also in the rest after groups of four.
static void check_finite_scan() {
  const double bad[] = {std::numeric_limits<double>::quiet_NaN(),
                        std::numeric_limits<double>::infinity(),
                        -std::numeric_limits<double>::infinity()};
  int wrong = !smkov::all_finite(nullptr, 0);
  for (std::size_t n = 1; n <= 11; ++n) {
    std::vector<double> values(n, std::numeric_limits<double>::max());
    values[0] = std::numeric_limits<double>::denorm_min();
    wrong += !smkov::all_finite(values.data(), n);
    for (std::size_t at = 0; at < n; ++at) {
      for (const double value : bad) {
        std::vector<double> damaged = values;
        damaged[at] = value;
        wrong += smkov::all_finite(damaged.data(), n);
      }
    }
  }
  if (wrong != 0) {
    std::fprintf(stderr, "FAIL all_finite: %d wrong\n", wrong);
    ++failures;
  }
}

// Close to a multiple of pi / 2 the answer is what is left after subtracting the
// multiple, so every digit of the three-part pi / 2 counts. The expected values
// were computed with 60 digits.
static void check_trig_near_zeros() {
  struct Case {
    double x;
    double cos;
  };
  const Case cases[] = {{1.5707963267948966, 6.123233995736766e-17},
                        {4.71238898038469, -1.8369701987210297e-16},
                        {190.0663555421825, -1.4726710621597656e-15}};
  for (const Case& c : cases) {
    const double scalar = smkov::math::cos(c.x);
    double lane = c.cos;
#if SM_HAVE_SIMD
    double lanes[4];
    smkov::math::cos(simd::pack<4>(c.x)).store(lanes);
    lane = lanes[3];
#endif
    if (!(std::fabs(scalar - c.cos) <= 1e-15 * std::fabs(c.cos)) ||
        !(std::fabs(lane - c.cos) <= 1e-15 * std::fabs(c.cos))) {
      std::fprintf(stderr, "FAIL cos(%.17g): %.17g and %.17g, want %.17g\n", c.x, scalar, lane,
                   c.cos);
      ++failures;
    }
  }
}

int main() {
  check_trig_near_zeros();
  check_finite_scan();
#if SM_HAVE_SIMD
  check_width<2>();
  check_width<4>();
  check_width<8>();
  check_masks<2>();
  check_masks<4>();
  check_masks<8>();
  check_row_lengths<2>();
  check_row_lengths<4>();
  check_row_lengths<8>();
#endif
  if (failures != 0) {
    std::fprintf(stderr, "%d SIMD checks failed\n", failures);
    return 1;
  }
  std::printf("SIMD checks passed\n");
  return 0;
}
