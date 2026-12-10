#include <smkov/glm/dense.h>
#include <smkov/glm/opencl.h>
#include <smkov/glm/predict.h>
#include <smkov/glm/rate.h>

#include <memory>

#include "c_api_support.h"

namespace glm = smkov::glm;
namespace gpu = smkov::gpu;

struct smkov_v1_glm {
  glm::FamilySpec family;
  glm::FitResult fit;
  gpu::GlmGpuReport device;
  bool intercept = false;
  bool penalized = false;
  int threads = 1;
};

namespace {

const double* rows(smkov_v1_values values, size_t count, const char* name, bool optional) {
  if (optional && values.count == 0)
    return nullptr;
  smkov_c::check_array(values.values, values.count, name);
  if (values.count != count)
    smkov::fail("Expected %zu values for %s, got %zu.", count, name, values.count);
  return values.values;
}

glm::DesignMatrix read_design(const smkov_v1_glm_design* input) {
  if (!input || input->rows == 0)
    smkov::fail("Supply a GLM design with a positive row count.");
  smkov_c::check_array(input->columns, input->column_count, "design columns");
  std::vector<const double*> columns;
  columns.reserve(input->column_count);
  for (size_t i = 0; i < input->column_count; ++i)
    columns.push_back(rows(input->columns[i], input->rows, "design column", false));
  return glm::dense_design(input->rows, columns, smkov_c::flag(input->intercept, "intercept"));
}

glm::FamilySpec read_family(const smkov_v1_glm_family* family) {
  if (!family)
    return glm::parse_family_spec("gaussian", "identity");
  if (!family->family || !family->link)
    smkov::fail("Supply both the GLM family and link.");
  const bool variance = family->variance_power != nullptr;
  const bool theta = family->theta != nullptr;
  auto spec = glm::parse_family_spec(family->family, family->link,
                                     family->quasi_variance ? family->quasi_variance : "constant",
                                     variance, variance ? *family->variance_power : 0.0, theta,
                                     theta ? *family->theta : 1.0, !theta);
  if (variance && spec.family != glm::FamilyKind::kTweedie)
    smkov::fail("`variance_power` requires a Tweedie GLM.");
  if (theta && spec.family != glm::FamilyKind::kNegBinomial)
    smkov::fail("`theta` requires a negative binomial GLM.");
  if (family->quasi_variance && spec.family != glm::FamilyKind::kQuasi)
    smkov::fail("`quasi_variance` requires a quasi GLM.");
  return spec;
}

glm::FitOptions read_options(const smkov_v1_glm_options& input, int coefficients) {
  glm::FitOptions options;
  if (input.threads < 0)
    smkov::fail("`threads` must be non-negative.");
  options.threads = input.threads == 0 ? smkov::threading::max_threads() : input.threads;
  if (input.max_iterations != 0)
    options.maxit = input.max_iterations;
  if (input.tolerance != 0.0)
    options.epsilon = input.tolerance;
  options.alpha = input.alpha;
  options.lambda = input.penalty;
  options.scale_penalty_by_n = !smkov_c::flag(input.unscaled_penalty, "unscaled_penalty");
  const auto* factor = rows(input.penalty_factor, coefficients, "penalty factor", true);
  if (factor)
    options.penalty_factor.assign(factor, factor + coefficients);
  if (input.cancel) {
    options.check_interrupt = [&input] {
      if (input.cancel(input.cancel_user))
        throw smkov_c::Cancelled{"GLM fit cancelled."};
    };
  }
  return options;
}

void read_control(const smkov_v1_glm_control& input, const glm::DesignMatrix& matrix,
                  glm::FitOptions& options) {
  if (input.compress)
    options.compress = glm::parse_compress_mode(input.compress);
  switch (input.keep_fitted) {
    case SMKOV_V1_KEEP_FITTED_NO:
      break;
    case SMKOV_V1_KEEP_FITTED_YES:
      options.keep_fitted = true;
      break;
    case SMKOV_V1_KEEP_FITTED_AUTO:
      options.keep_fitted = matrix.n_rows <= glm::kKeepFittedAutoMaxRows;
      break;
    default:
      smkov::fail("`keep_fitted` must be SMKOV_V1_KEEP_FITTED_NO, YES or AUTO.");
  }
  if (input.rank_tolerance)
    options.rank_tol = *input.rank_tolerance;
  if (const auto* start = rows(input.start, matrix.n_cols, "start", true))
    options.start_beta.assign(start, start + matrix.n_cols);
  options.etastart = rows(input.etastart, matrix.n_rows, "etastart", true);
  options.mustart = rows(input.mustart, matrix.n_rows, "mustart", true);
}

gpu::GlmGpuOptions read_device(const smkov_v1_glm_options& input) {
  gpu::GlmGpuOptions device;
  const std::string_view mode = input.device ? input.device : "auto";
  if (mode == "cpu")
    device.mode = gpu::GlmDeviceMode::kCpu;
  else if (mode == "gpu")
    device.mode = gpu::GlmDeviceMode::kGpu;
  else if (mode != "auto")
    smkov::fail("GLM device must be 'auto', 'cpu' or 'gpu'.");
  device.device_index = smkov_c::device_index(input.device_index);
  device.allow_cpu_fallback = !smkov_c::flag(input.require_device, "require_device");
  return device;
}

}  // namespace

int32_t smkov_v1_fit_glm(const smkov_v1_glm_design* design, smkov_v1_values response,
                         const smkov_v1_glm_family* family, const smkov_v1_glm_options* options,
                         smkov_v1_glm** out, char* message, size_t message_size) {
  return smkov_v1_fit_glm_with_control(design, response, family, options, nullptr, out, message,
                                       message_size);
}

int32_t smkov_v1_fit_glm_with_control(const smkov_v1_glm_design* design, smkov_v1_values response,
                                      const smkov_v1_glm_family* family,
                                      const smkov_v1_glm_options* options,
                                      const smkov_v1_glm_control* control, smkov_v1_glm** out,
                                      char* message, size_t message_size) {
  return smkov_c::invoke(out, message, message_size, [&] {
    const smkov_v1_glm_options defaults{};
    const auto& input = options ? *options : defaults;
    const auto matrix = read_design(design);
    auto fit = std::make_unique<smkov_v1_glm>();
    fit->family = read_family(family);
    auto fit_options = read_options(input, matrix.n_cols);
    if (control)
      read_control(*control, matrix, fit_options);
    const auto device = read_device(input);
    const auto* y = rows(response, matrix.n_rows, "response", false);
    const auto* weights = rows(input.weights, matrix.n_rows, "weight", true);
    const auto* offset = rows(input.offset, matrix.n_rows, "offset", true);
    if (fit_options.check_interrupt)
      fit_options.check_interrupt();
    fit->fit = gpu::fit_glm_device(matrix, y, weights, offset, fit->family, fit_options, device,
                                   &fit->device);
    fit->family.theta = fit->fit.theta;
    fit->family.estimate_theta = false;
    fit->intercept = matrix.has_intercept;
    fit->penalized = fit_options.lambda > 0;
    fit->threads = fit_options.threads;
    return fit;
  });
}

smkov_v1_glm_info smkov_v1_get_glm_info(const smkov_v1_glm* fit) {
  if (!fit)
    return {};
  const auto& result = fit->fit;
  return {{result.coefficients.data(), result.coefficients.size()},
          result.n_obs_positive,
          result.rank,
          result.iter,
          result.converged,
          result.boundary,
          result.deviance,
          result.null_deviance,
          result.aic,
          result.dispersion,
          result.df_residual,
          result.df_null,
          fit->family.family == glm::FamilyKind::kNegBinomial
              ? result.theta
              : std::numeric_limits<double>::quiet_NaN(),
          fit->device.used_gpu,
          fit->device.fell_back_to_cpu,
          fit->device.device_name.c_str(),
          fit->device.reason.c_str()};
}

smkov_v1_glm_diagnostics smkov_v1_get_glm_diagnostics(const smkov_v1_glm* fit) {
  if (!fit)
    return {};
  const auto& result = fit->fit;
  return {result.n_effective_rows,
          result.was_compressed,
          {result.linear_predictors.data(), result.linear_predictors.size()},
          {result.fitted_values.data(), result.fitted_values.size()},
          {result.working_weights.data(), result.working_weights.size()},
          {result.working_residuals.data(), result.working_residuals.size()}};
}

void smkov_v1_free_glm(smkov_v1_glm* fit) {
  std::unique_ptr<smkov_v1_glm> owner(fit);
}

int32_t smkov_v1_predict_glm(const smkov_v1_glm* fit, const smkov_v1_glm_design* design,
                             smkov_v1_values offset, int32_t response_scale, double* prediction,
                             double* standard_error, size_t output_count, char* message,
                             size_t message_size) {
  return smkov_c::invoke(message, message_size, [&] {
    if (!fit)
      smkov::fail("Supply a fitted GLM.");
    const auto matrix = read_design(design);
    const auto& result = fit->fit;
    if (matrix.has_intercept != fit->intercept ||
        static_cast<size_t>(matrix.n_cols) != result.coefficients.size())
      smkov::fail("The prediction design must match the fitted columns and intercept.");
    smkov_c::check_array(prediction, output_count, "predictions");
    if (output_count != matrix.n_rows)
      smkov::fail("Supply one output slot per prediction row.");
    if (standard_error && fit->penalized)
      smkov::fail("A penalized GLM has no standard errors.");
    glm::predict_glm(matrix, result.coefficients.data(),
                     rows(offset, matrix.n_rows, "offset", true), fit->family,
                     smkov_c::flag(response_scale, "response_scale"), result.r_mat.data(),
                     result.pivot.data(), result.rank, result.dispersion, fit->threads, prediction,
                     standard_error);
  });
}

int32_t smkov_v1_export_glm_rate(const smkov_v1_glm* fit, const char* const* column_names,
                                 size_t column_count, char* output, size_t capacity,
                                 size_t* byte_count, char* message, size_t message_size) {
  return smkov_c::invoke(message, message_size, [&] {
    if (!byte_count)
      smkov::fail("Supply a destination for the rate file byte count.");
    *byte_count = 0;
    if (!fit || !fit->fit.converged)
      smkov::fail("Supply a converged GLM fit to export.");
    if (column_count != fit->fit.coefficients.size() - fit->intercept)
      smkov::fail("Supply one name for every GLM predictor column.");
    smkov_c::check_array(column_names, column_count, "predictor names");
    std::vector<std::string> names;
    names.reserve(column_count);
    for (size_t i = 0; i < column_count; ++i) {
      if (!column_names[i])
        smkov::fail("Missing predictor name.");
      names.emplace_back(column_names[i]);
    }
    const auto bytes =
        glm::encode_linear_rate(fit->family, fit->fit.coefficients, names, fit->intercept);
    *byte_count = bytes.size();
    if (!output && capacity == 0)
      return;
    if (!output || capacity < bytes.size())
      smkov::fail("The rate file needs %zu output bytes.", bytes.size());
    std::memcpy(output, bytes.data(), bytes.size());
  });
}
