// Bind a fitted XGBoost forest to projection covariates and solver axes.
#ifndef SMKOV_RUNTIME_XGBOOST_MODEL_H
#define SMKOV_RUNTIME_XGBOOST_MODEL_H

#include <smkov/solve/solve.h>
#include <smkov/xgboost/codegen.h>

namespace smkov::model {

inline Function bind_xgboost(std::shared_ptr<const xgboost::BuiltForest> forest,
                             const std::vector<const double*>& columns, int individuals,
                             double scale = 1.0, int threads = 1) {
  if (forest == nullptr || columns.size() != forest->data_names.size() || individuals <= 0 ||
      !std::isfinite(scale) || scale < 0)
    fail("Bind a fitted XGBoost forest with its covariates and a finite non-negative baseline.");
  for (std::size_t col = 0; col < columns.size(); ++col) {
    if (columns[col] == nullptr)
      fail("Missing XGBoost covariate '%s'.", forest->data_names[col].c_str());
  }
  struct BoundForest {
    std::shared_ptr<const xgboost::BuiltForest> forest;
    std::vector<double> paths;
  };
  auto owned = std::make_shared<BoundForest>();
  owned->forest = std::move(forest);
  const auto& model = *owned->forest;
  const double* params = model.params.data();
  const int covariates = static_cast<int>(columns.size());
  if (covariates > 0) {
    const auto path_count = xgboost::paths_output_size(params, model.params.size(), individuals);
    const auto covariate_count = static_cast<std::size_t>(individuals) * columns.size();
    if (covariate_count > xgboost::kMaxPathsCells)
      fail("XGBoost covariates exceed the memory limit. Use a smaller portfolio.");
    std::vector<double> data(covariate_count);
    if (runtime::pack_covariates(columns.data(), covariates, individuals, true, data.data()) !=
        runtime::CovariateError::Ok)
      fail("XGBoost covariates must be missing or within the finite float32 range.");
    owned->paths.resize(path_count);
    xgboost::prepare_paths(params, data.data(), data.size(), individuals, covariates, threads,
                           owned->paths.data());
  }
  unsigned axes = model.uses_t ? Function::time : 0u;
  if (model.uses_d)
    axes |= Function::duration;
  if (covariates > 0)
    axes |= Function::individual;
  auto function = Function::native(xgboost::forest_row, xgboost::forest_points, owned->paths.data(),
                                   owned->paths.size(), model.n_jumps, params, model.params.size(),
                                   axes, owned);
  function.native_binding->scale = scale;
  return function;
}

}  // namespace smkov::model

#endif  // SMKOV_RUNTIME_XGBOOST_MODEL_H
