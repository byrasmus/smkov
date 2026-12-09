// Range reduction and minimax constants of the elementary functions. The
// scalar, SIMD and x86-64 JIT implementations read them from here.

#ifndef SMKOV_DETAIL_FASTMATH_CONSTANTS_H
#define SMKOV_DETAIL_FASTMATH_CONSTANTS_H

#include <cstdint>

namespace smkov {
namespace math {
namespace detail {

constexpr std::uint64_t kAbsMask = 0x7fffffffffffffffULL;
constexpr std::uint64_t kSignMask = 0x8000000000000000ULL;
constexpr std::uint64_t kMantissaMask = 0x000fffffffffffffULL;

constexpr double kShift = 6755399441055744.0;  // 1.5 * 2^52
constexpr double kTwo51 = 2251799813685248.0;  // above this every double is an integer
constexpr double kMinNormal = 2.2250738585072014e-308;
constexpr double kMaxFinite = 1.7976931348623157e308;

// exp: the results outside this range are 0 and Inf
constexpr double kExpUnderflow = -745.1332191019412;
constexpr double kExpOverflow = 709.782712893384;
constexpr double kInvLn2 = 1.4426950408889634074;
// ln2 in two parts (Cody-Waite). The first has 21 trailing zero bits.
constexpr double kLn2Hi = 6.93147180369123816490e-01;
constexpr double kLn2Lo = 1.90821492927058770002e-10;

// log: split of the mantissa at sqrt(2) / 2 and the fdlibm coefficients
constexpr std::uint64_t kSqrtHalfBits = 0x3fe6a09e667f3bcdULL;
constexpr std::uint64_t kLogOffsetBits = 0x3ff0000000000000ULL - kSqrtHalfBits;
constexpr std::uint64_t kTwo52Bits = 0x4330000000000000ULL;
constexpr double kTwo52PlusBias = 4503599627370496.0 + 1023.0;
constexpr double kLg1 = 6.666666666666735130e-01;
constexpr double kLg2 = 3.999999999940941908e-01;
constexpr double kLg3 = 2.857142874366239149e-01;
constexpr double kLg4 = 2.222219843214978396e-01;
constexpr double kLg5 = 1.818357216161805012e-01;
constexpr double kLg6 = 1.531383769920937332e-01;
constexpr double kLg7 = 1.479819860511658591e-01;
constexpr double kLog1pMax = 1e300;  // above this 2^-k leaves the exponent range

// sin and cos: pi / 2 in three parts and the fdlibm coefficients
constexpr double kTrigFastMax = 823549.6;  // 2^19 * pi / 2
constexpr double kTwoOverPi = 6.36619772367581382433e-01;
constexpr double kPi2Hi = 1.57079632673412561417e+00;
constexpr double kPi2Mid = 6.07710050650619224932e-11;
constexpr double kPi2Lo = 2.02226624871116645580e-21;
constexpr double kSin1 = -1.66666666666666324348e-01;
constexpr double kSin2 = 8.33333333332248946124e-03;
constexpr double kSin3 = -1.98412698298579493134e-04;
constexpr double kSin4 = 2.75573137070700676789e-06;
constexpr double kSin5 = -2.50507602534068634195e-08;
constexpr double kSin6 = 1.58969099521155010221e-10;
constexpr double kCos1 = 4.16666666666666019037e-02;
constexpr double kCos2 = -1.38888888888741095749e-03;
constexpr double kCos3 = 2.48015872894767294178e-05;
constexpr double kCos4 = -2.75573143513906633035e-07;
constexpr double kCos5 = 2.08757232129817482790e-09;
constexpr double kCos6 = -1.13596475577881948265e-11;

}  // namespace detail
}  // namespace math
}  // namespace smkov

#endif  // SMKOV_DETAIL_FASTMATH_CONSTANTS_H
