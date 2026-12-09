// Convert binding observations into a shared engine report classification.

#include <Rcpp.h>
#include <smkov/solve/types.h>

// [[Rcpp::export(.sm_report_classify, rng = false)]]
Rcpp::List sm_report_classify(bool all_fused, Rcpp::LogicalVector limitations) {
  using smkov::report::Status;
  const auto count = static_cast<std::size_t>(limitations.size());
  const int* values = LOGICAL(limitations);
  const auto result = smkov::report::classify(all_fused, count, [values](std::size_t leaf) {
    const int value = values[leaf];
    if (value == NA_LOGICAL) {
      return Status::Unknown;
    }
    return value ? Status::Limited : Status::Ready;
  });
  const int optimal = result.status == Status::Unknown
                          ? NA_LOGICAL
                          : static_cast<int>(result.status == Status::Ready);
  const auto first =
      result.first_limitation == count ? 0 : static_cast<R_xlen_t>(result.first_limitation + 1);
  return Rcpp::List::create(Rcpp::_["optimal"] = Rcpp::LogicalVector::create(optimal),
                            Rcpp::_["first"] = first);
}
