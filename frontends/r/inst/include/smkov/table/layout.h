// The packed buffer of smkov::interp_table, read by the CPU evaluator and by
// the OpenCL kernels: a header, one block of entries per group, and then the
// knots and values of each group.

#ifndef SMKOV_DETAIL_TABLE_LAYOUT_H
#define SMKOV_DETAIL_TABLE_LAYOUT_H

#include <cstddef>

namespace smkov {
namespace interp_table {

constexpr double kTableMagic = 1397576770.0;  // "SMTB"
constexpr double kTableVersion = 1.0;

enum Method : int {
  kLinear = 0,
  kConstant = 1,
};

enum Continuity : int {
  kRight = 0,  // [k_i, k_{i+1}) (cadlag, R approx f = 0)
  kLeft = 1,   // (k_i, k_{i+1}] (caglad, R approx f = 1)
};

enum Extrapolate : int {
  kClamp = 0,
  kZero = 1,
  kExtrapLinear = 2,
  kError = 3,
};

// Positions in the header.
enum HeaderEntry : int {
  kMagicAt = 0,
  kVersionAt,
  kGroupCountAt,
  kHasTAt,
  kHasDAt,
  kHasTOffsetAt,
  kGroupColumnAt,    // covariate with the group, or -1
  kTOffsetColumnAt,  // covariate added to t, or -1
  kTMethodAt,
  kDMethodAt,
  kTContinuityAt,
  kDContinuityAt,
  kTExtrapolateAt,
  kDExtrapolateAt,
  kHasMissingAt,
  kMissingValueAt,  // the value of an unknown group
  kLengthAt,        // of the whole buffer
  kReservedAt,
  kHeaderLen
};

// Positions in the entries of a group. Knots and values are given by their
// offset in the buffer.
enum GroupEntry : int {
  kTCountAt = 0,
  kDCountAt,
  kTKnotsAt,
  kDKnotsAt,
  kValuesAt,  // d fastest
  kTRegularAt,
  kTStepAt,
  kTInverseStepAt,
  kDRegularAt,
  kDInverseStepAt,
  kGroupMetaLen
};

// Whether `par` starts with the header of a packed table of this version.
inline bool is_packed_table(const double* par) noexcept {
  return par != nullptr && par[kMagicAt] == kTableMagic && par[kVersionAt] == kTableVersion;
}

inline bool is_packed_table(const double* par, std::size_t par_len) noexcept {
  return par_len >= static_cast<std::size_t>(kHeaderLen) && is_packed_table(par);
}

}  // namespace interp_table
}  // namespace smkov

#endif  // SMKOV_DETAIL_TABLE_LAYOUT_H
