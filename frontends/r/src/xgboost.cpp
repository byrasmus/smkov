// R binding of the native XGBoost model reader and forest evaluator.

#include <Rcpp.h>

#include <string>
#include <vector>

#include "../inst/include/smkov/xgboost_forest.h"
#include "../inst/include/smkov/xgboost_json.h"
#include "../inst/include/smkov_plugin.h"
#include "r_errors.h"

using namespace Rcpp;
namespace xgb = smkov::xgboost;

// [[Rcpp::export(.sm_xgboost_json_limit, rng = false)]]
int sm_xgboost_json_limit() {
  return xgb::kMaxModelJsonBytes;
}

// [[Rcpp::export(.sm_xgboost_read, rng = false)]]
List sm_xgboost_read(RawVector bytes, std::vector<std::string> features,
                     std::string label){SM_R_ERRORS({
  const auto saved = xgb::read_saved_json(
      {reinterpret_cast<const char*>(RAW(bytes)), static_cast<std::size_t>(bytes.size())},
      std::move(features), label.c_str());
  const auto built =
      xgb::build_forest(saved.packed, saved.features, saved.base_score, saved.log_link);
  CharacterVector names;
  for (const auto& name : built.data_names)
    names.push_back(String(name.c_str(), CE_UTF8));
  return List::create(_["params"] = wrap(built.params), _["data"] = names,
                      _["uses_t"] = built.uses_t, _["uses_d"] = built.uses_d,
                      _["needs_baseline"] = saved.needs_baseline, _["n_jumps"] = built.n_jumps,
                      _["code"] = built.code.empty() ? R_NilValue : wrap(built.code));
})}

// [[Rcpp::export(.sm_xgboost_pointers, rng = false)]]
List sm_xgboost_pointers() {
  RObject row(R_MakeExternalPtrFn(smkov::sm_dl_func(&xgb::forest_row), R_NilValue, R_NilValue));
  RObject points(
      R_MakeExternalPtrFn(smkov::sm_dl_func(&xgb::forest_points), R_NilValue, R_NilValue));
  return List::create(_["ptr"] = row, _["points"] = points);
}

// [[Rcpp::export(.sm_xgboost_paths, rng = false)]]
NumericVector sm_xgboost_paths(NumericVector x, NumericVector par, int nb, int nx, int threads) {
  std::size_t cells = 0;
  SM_R_ERRORS(cells =
                  xgb::paths_output_size(par.begin(), static_cast<std::size_t>(par.size()), nb);)
  NumericVector paths = no_init(static_cast<R_xlen_t>(cells));
  SM_R_ERRORS(xgb::prepare_paths(par.begin(), x.begin(), static_cast<std::size_t>(x.size()), nb, nx,
                                 threads, paths.begin());)
  return paths;
}
