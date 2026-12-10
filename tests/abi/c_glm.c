#include <math.h>
#include <stdio.h>
#include <string.h>

#include "smkov/c_api.h"

static int close_to(double value, double expected) {
  return fabs(value - expected) < 1e-10;
}

/* Paired exposures at each score give the exact rate 2 * 2^score. */
static const double scores[] = {0, 0, 1, 1, 2, 2};
static const double deaths[] = {2, 4, 4, 8, 8, 16};
static const smkov_v1_values response = {deaths, 6};
static const smkov_v1_values scores_column = {scores, 6};
static const smkov_v1_glm_design design = {6, &scores_column, 1, 1};
static const smkov_v1_glm_family poisson = {"poisson", "log", NULL, NULL, NULL};

static int check_prediction(const smkov_v1_glm* fit, char* message, size_t message_size) {
  double prediction[6];
  double standard_error[6];
  const smkov_v1_values offset = {NULL, 0};
  const smkov_v1_glm_info info = smkov_v1_get_glm_info(fit);
  int ok = info.converged && info.rank == 2 && info.coefficients.count == 2 &&
           info.observations == 6 && close_to(info.coefficients.values[0], log(2.0)) &&
           close_to(info.coefficients.values[1], log(2.0)) &&
           smkov_v1_predict_glm(fit, &design, offset, 1, prediction, standard_error, 6, message,
                                message_size) == SMKOV_V1_OK;
  for (size_t i = 0; ok && i < 6; ++i)
    ok = close_to(prediction[i], exp2(scores[i] + 1.0)) && standard_error[i] > 0;
  return ok;
}

static int check_rate_file(const smkov_v1_glm* fit, char* message, size_t message_size) {
  const char* names[] = {"age_score"};
  const double duration = 0;
  double prediction = 0;
  const double score = 1.5;
  size_t size = 0;
  char bytes[512];
  smkov_v1_ir* ir = NULL;
  smkov_v1_compiled_fn* function = NULL;
  int32_t root = -1;
  int ok = smkov_v1_export_glm_rate(fit, names, 1, NULL, 0, &size, message, message_size) ==
               SMKOV_V1_OK &&
           size > 1 && size <= sizeof(bytes) &&
           smkov_v1_export_glm_rate(fit, names, 1, bytes, 1, &size, message, message_size) ==
               SMKOV_V1_ERROR &&
           smkov_v1_export_glm_rate(fit, names, 1, bytes, sizeof(bytes), &size, message,
                                    message_size) == SMKOV_V1_OK &&
           smkov_v1_ir_decode_rate(bytes, size, &ir, &root, message, message_size) == SMKOV_V1_OK &&
           smkov_v1_ir_compile(ir, root, names, 1, NULL, 0, 1, &function, message, message_size) ==
               SMKOV_V1_OK &&
           smkov_v1_compiled_fn_eval_row(function, 0, &duration, 1, &score, NULL, NULL, 0,
                                         &prediction, message, message_size) == SMKOV_V1_OK &&
           close_to(prediction, exp2(score + 1.0));
  smkov_v1_compiled_fn_free(function);
  smkov_v1_ir_free(ir);
  return ok;
}

static int check_penalty(char* message, size_t message_size) {
  const double x[] = {-1, 1};
  const double y[] = {0, 4};
  const double weights[] = {2, 2};
  const double factors[] = {0, 2};
  const smkov_v1_values column = {x, 2};
  const smkov_v1_values response = {y, 2};
  const smkov_v1_values prior_weights = {weights, 2};
  const smkov_v1_values penalty_factors = {factors, 2};
  const smkov_v1_glm_design design = {2, &column, 1, 1};
  smkov_v1_glm_options options = {0};
  options.threads = 1;
  options.device = "cpu";
  options.penalty = 0.5;
  options.weights = prior_weights;
  options.penalty_factor = penalty_factors;
  int ok = 1;
  for (int unscaled = 0; ok && unscaled < 2; ++unscaled) {
    smkov_v1_glm* fit = NULL;
    options.unscaled_penalty = unscaled;
    ok = smkov_v1_fit_glm(&design, response, NULL, &options, &fit, message, message_size) ==
         SMKOV_V1_OK;
    const smkov_v1_glm_info info = smkov_v1_get_glm_info(fit);
    /* (X'WX + lambda * factor)^-1 X'Wy for the centered slope. */
    const double slope = 8.0 / (4.0 + (unscaled ? 1.0 : 4.0));
    ok = ok && info.converged && info.coefficients.count == 2 &&
         close_to(info.coefficients.values[0], 2.0) && close_to(info.coefficients.values[1], slope);
    smkov_v1_free_glm(fit);
  }
  return ok;
}

static int check_devices(smkov_v1_glm_options options, char* message, size_t message_size) {
  const int32_t missing = INT32_MAX;
  options.device = "gpu";
  options.device_index = &missing;
  smkov_v1_glm* fit = NULL;
  int ok = smkov_v1_fit_glm(&design, response, &poisson, &options, &fit, message, message_size) ==
           SMKOV_V1_OK;
  const smkov_v1_glm_info fallback = smkov_v1_get_glm_info(fit);
  ok = ok && fallback.fell_back_to_cpu && !fallback.used_gpu && *fallback.device_reason &&
       check_prediction(fit, message, message_size);
  smkov_v1_free_glm(fit);
  fit = NULL;
  options.require_device = 1;
  ok = ok &&
       smkov_v1_fit_glm(&design, response, &poisson, &options, &fit, message, message_size) ==
           SMKOV_V1_ERROR &&
       fit == NULL && strstr(message, "GPU") != NULL;
  const smkov_v1_glm_family negbin = {"negbin", "log", NULL, NULL, NULL};
  ok = ok &&
       smkov_v1_fit_glm(&design, response, &negbin, &options, &fit, message, message_size) ==
           SMKOV_V1_ERROR &&
       fit == NULL && strstr(message, "cannot estimate theta") != NULL;
  smkov_v1_device_list* devices = NULL;
  ok = ok && smkov_v1_list_devices(&devices, message, message_size) == SMKOV_V1_OK;
  int tested_gpu = 0;
  for (size_t i = 1; ok && i < smkov_v1_device_count(devices); ++i) {
    smkov_v1_device device;
    ok = smkov_v1_get_device(devices, i, &device) != 0;
    if (!ok || !device.supports_float64)
      continue;
    options.device_index = &device.index;
    tested_gpu = 1;
    ok = smkov_v1_fit_glm(&design, response, &poisson, &options, &fit, message, message_size) ==
         SMKOV_V1_OK;
    const smkov_v1_glm_info info = smkov_v1_get_glm_info(fit);
    ok = ok && info.used_gpu && !info.fell_back_to_cpu &&
         check_prediction(fit, message, message_size);
    if (ok)
      printf("C GLM fit ran on %s.\n", info.device_name);
    break;
  }
  if (ok && !tested_gpu)
    puts("C GLM GPU fit skipped: no OpenCL GPU with float64 support.");
  smkov_v1_free_glm(fit);
  smkov_v1_free_device_list(devices);
  return ok;
}

static int32_t cancel(void* user) {
  (void)user;
  return 1;
}

static int check_inputs(smkov_v1_glm_options options, char* message, size_t message_size) {
  smkov_v1_glm* fit = NULL;
  const smkov_v1_values bad_responses[] = {{NULL, 6}, {deaths, 5}, {deaths, SIZE_MAX}};
  int ok = 1;
  for (size_t i = 0; ok && i < sizeof(bad_responses) / sizeof(*bad_responses); ++i) {
    ok = smkov_v1_fit_glm(&design, bad_responses[i], &poisson, &options, &fit, message,
                          message_size) == SMKOV_V1_ERROR &&
         fit == NULL && strstr(message, "response") != NULL;
  }
  double invalid[] = {0, 0, 1, NAN, 2, 2};
  const smkov_v1_values invalid_column = {invalid, 6};
  const smkov_v1_glm_design invalid_design = {6, &invalid_column, 1, 1};
  for (int i = 0; ok && i < 2; ++i) {
    ok = smkov_v1_fit_glm(&invalid_design, response, &poisson, &options, &fit, message,
                          message_size) == SMKOV_V1_ERROR &&
         fit == NULL && strstr(message, "finite") != NULL;
    invalid[3] = INFINITY;
  }
  options.cancel = cancel;
  ok = ok &&
       smkov_v1_fit_glm(&design, response, &poisson, &options, &fit, message, message_size) ==
           SMKOV_V1_CANCELLED &&
       fit == NULL && strstr(message, "cancelled") != NULL;
  smkov_v1_free_glm(fit);
  return ok;
}

static int check_controls(smkov_v1_glm_options options, char* message, size_t message_size) {
  enum { rows = 288 };
  double eta[rows];
  double x[rows];
  double y[rows];
  double offsets[rows];
  for (size_t i = 0; i < rows; ++i) {
    x[i] = scores[i % 6];
    y[i] = deaths[i % 6];
    eta[i] = log(y[i]);
    offsets[i] = options.offset.values[i % 6];
  }
  const smkov_v1_values column = {x, rows};
  const smkov_v1_values repeated_response = {y, rows};
  const smkov_v1_values offset = {offsets, rows};
  const smkov_v1_glm_design repeated_design = {rows, &column, 1, 1};
  options.offset = offset;
  const double coefficients[] = {log(2.0), log(2.0)};
  const smkov_v1_values initial_eta = {eta, rows};
  const smkov_v1_values start = {coefficients, 2};
  smkov_v1_glm_control control = {0};
  control.compress = "on";
  control.keep_fitted = SMKOV_V1_KEEP_FITTED_AUTO;
  control.etastart = initial_eta;
  int ok = 1;
  for (int use_start = 0; ok && use_start < 2; ++use_start) {
    if (use_start)
      control.start = start;
    smkov_v1_glm* fit = NULL;
    ok = smkov_v1_fit_glm_with_control(&repeated_design, repeated_response, &poisson, &options,
                                       &control, &fit, message, message_size) == SMKOV_V1_OK;
    const smkov_v1_glm_diagnostics diagnostics = smkov_v1_get_glm_diagnostics(fit);
    ok = ok && diagnostics.was_compressed == use_start &&
         diagnostics.effective_rows == (use_start ? 3u : rows) &&
         diagnostics.linear_predictors.count == rows && diagnostics.fitted_values.count == rows &&
         diagnostics.working_weights.count == rows && diagnostics.working_residuals.count == rows;
    for (size_t i = 0; ok && i < rows; ++i) {
      ok = close_to(diagnostics.linear_predictors.values[i], eta[i]) &&
           close_to(diagnostics.fitted_values.values[i], y[i]) &&
           close_to(diagnostics.working_weights.values[i], y[i]) &&
           close_to(diagnostics.working_residuals.values[i], 0);
    }
    smkov_v1_free_glm(fit);
  }
  smkov_v1_glm* fit = NULL;
  eta[1] = INFINITY;
  ok = ok &&
       smkov_v1_fit_glm_with_control(&repeated_design, repeated_response, &poisson, &options,
                                     &control, &fit, message, message_size) == SMKOV_V1_ERROR &&
       fit == NULL && strstr(message, "`etastart` must be finite") != NULL;
  smkov_v1_free_glm(fit);
  return ok;
}

int main(void) {
  const double log_two = log(2.0);
  const double offsets[] = {0, log_two, 0, log_two, 0, log_two};
  const smkov_v1_values offset = {offsets, 6};
  smkov_v1_glm_options options = {0};
  options.offset = offset;
  options.threads = 1;
  options.device = "cpu";
  char message[256] = "";
  smkov_v1_glm* fit = NULL;
  int ok = smkov_v1_fit_glm(&design, response, &poisson, &options, &fit, message,
                            sizeof(message)) == SMKOV_V1_OK &&
           check_prediction(fit, message, sizeof(message)) &&
           check_rate_file(fit, message, sizeof(message)) &&
           smkov_v1_get_glm_diagnostics(fit).fitted_values.count == 0;
  smkov_v1_free_glm(fit);
  ok = ok && check_inputs(options, message, sizeof(message)) &&
       check_controls(options, message, sizeof(message)) &&
       check_penalty(message, sizeof(message)) && check_devices(options, message, sizeof(message));
  if (!ok)
    fprintf(stderr, "C GLM contract failed (%s).\n", message);
  return !ok;
}
