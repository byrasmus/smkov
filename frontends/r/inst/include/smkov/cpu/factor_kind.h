#ifndef SMKOV_SOLVER_DETAIL_FACTOR_KIND_H
#define SMKOV_SOLVER_DETAIL_FACTOR_KIND_H

#include <cstddef>

#include <smkov/cpu/plugin.h>

namespace smkov::detail {

template <class Factor>
inline bool is_table_factor(const Factor& factor) {
  return factor.fn == nullptr && factor.dyn < 0;
}

template <class Expr>
inline bool is_table_expression(const Expr& expression) {
  for (const auto& term : expression.terms) {
    for (const auto& factor : term) {
      if (!is_table_factor(factor))
        return false;
    }
  }
  return true;
}

// Axis legend: b is the individual, n is the time step, k is the duration cell.
template <class Expr>
SM_INLINE double eval_table_expr(const Expr& expression, int b, int n, int k = 0) {
  double sum = 0.0;
  for (const auto& term : expression.terms) {
    double product = 1.0;
    for (const auto& factor : term) {
      product *=
          factor
              .p[static_cast<std::size_t>(b) * factor.sb + static_cast<std::size_t>(n) * factor.sn +
                 static_cast<std::size_t>(k) * factor.sk];
    }
    sum += product;
  }
  return sum;
}

}  // namespace smkov::detail

#endif  // SMKOV_SOLVER_DETAIL_FACTOR_KIND_H
