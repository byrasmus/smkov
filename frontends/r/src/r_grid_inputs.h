#ifndef SMKOV_R_GRID_INPUTS_H
#define SMKOV_R_GRID_INPUTS_H

#include <Rcpp.h>
#include <smkov/model/plan.h>
#include <smkov/table/tabulate.h>

#include <cstddef>

namespace smkov_r {

inline smkov::plan::Limit limit_from_r(SEXP value) {
  if (Rf_isNull(value)) {
    return {};
  }
  smkov::plan::Limit limit;
  limit.set = true;
  limit.value = Rcpp::as<double>(value);
  return limit;
}

class TableCoordinate {
 public:
  explicit TableCoordinate(const Rcpp::List& input)
      : values_(input["v"]),
        view_{values_.begin(), static_cast<std::size_t>(values_.size()),
              Rcpp::as<double>(input["sb"]), Rcpp::as<double>(input["sn"]),
              Rcpp::as<double>(input["sk"])} {}

  const smkov::table::TableCoord& view() const {
    return view_;
  }

 private:
  // Keep the coerced vector alive while the engine borrows its buffer.
  Rcpp::NumericVector values_;
  smkov::table::TableCoord view_;
};

}  // namespace smkov_r

#endif  // SMKOV_R_GRID_INPUTS_H
