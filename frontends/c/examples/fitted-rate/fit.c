#include <locale.h>

#include "smkov/c_api.h"
#include "training.h"

int main(int argc, char** argv) {
  setlocale(LC_NUMERIC, "C");
  const int use_gpu = argc == 5 && strcmp(argv[4], "--gpu") == 0;
  if (argc != 4 && !use_gpu) {
    fprintf(stderr, "Use %s mortality.csv mortality.smrate reference.csv [--gpu].\n", argv[0]);
    return 1;
  }
  exchange_training training;
  if (!read_training(argv[1], &training)) {
    fputs("Cannot read the mortality training data.\n", stderr);
    return 1;
  }
  const smkov_v1_values score = {training.score, training.rows};
  const smkov_v1_values deaths = {training.deaths, training.rows};
  const smkov_v1_values offset = {training.offset, training.rows};
  const smkov_v1_glm_design observations = {training.rows, &score, 1, 1};
  const smkov_v1_glm_family family = {"poisson", "log", NULL, NULL, NULL};
  smkov_v1_glm_options options = {0};
  options.offset = offset;
  options.device = use_gpu ? "gpu" : "cpu";
  options.require_device = use_gpu;
  options.threads = 1;
  smkov_v1_glm_control control = {0};
  control.keep_fitted = SMKOV_V1_KEEP_FITTED_AUTO;
  smkov_v1_glm* fit = NULL;
  char message[256] = "";
  const smkov_v1_values held_out = {training.held_out.score, EXCHANGE_PEOPLE};
  const smkov_v1_glm_design new_design = {EXCHANGE_PEOPLE, &held_out, 1, 1};
  const smkov_v1_values no_offset = {NULL, 0};
  const char* names[] = {"age_score"};
  double rates[EXCHANGE_PEOPLE];
  size_t count = 0;
  int ok = smkov_v1_fit_glm_with_control(&observations, deaths, &family, &options, &control, &fit,
                                         message, sizeof(message)) == SMKOV_V1_OK &&
           (!use_gpu || smkov_v1_get_glm_info(fit).used_gpu) &&
           smkov_v1_get_glm_diagnostics(fit).fitted_values.count == training.rows &&
           smkov_v1_predict_glm(fit, &new_design, no_offset, 1, rates, NULL, EXCHANGE_PEOPLE,
                                message, sizeof(message)) == SMKOV_V1_OK &&
           smkov_v1_export_glm_rate(fit, names, 1, NULL, 0, &count, message, sizeof(message)) ==
               SMKOV_V1_OK;
  char* bytes = ok ? (char*)malloc(count) : NULL;
  ok = ok && bytes &&
       smkov_v1_export_glm_rate(fit, names, 1, bytes, count, &count, message, sizeof(message)) ==
           SMKOV_V1_OK &&
       write_training_output(argv[2], argv[3], bytes, count, &training.held_out, rates);
  if (!ok)
    fprintf(stderr, "%s\n", *message ? message : "Cannot write the fitted rate and reference.");
  free(bytes);
  smkov_v1_free_glm(fit);
  return !ok;
}
