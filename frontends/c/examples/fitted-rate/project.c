#include <locale.h>

#include "fixture.h"
#include "smkov/c_api.h"

static int project(const char* bytes, size_t count, const exchange_reference* reference,
                   int use_gpu) {
  char message[256] = "Projection differs from the training predictions and exact survival.";
  smkov_v1_ir* fitted = NULL;
  smkov_v1_xgboost* xgb = NULL;
  smkov_v1_bound_fn* intensity = NULL;
  smkov_v1_model* projection = NULL;
  smkov_v1_result* result = NULL;
  int32_t output_node = 0;
  const char* names[] = {"age_score"};
  const double* columns[] = {reference->score};
  const char* states[] = {"alive", "dead"};
  const double unit = 1;
  const smkov_v1_initial start = {"alive", {&unit, 1}, {NULL, 0}};
  smkov_v1_request request = {0};
  request.horizon = EXCHANGE_HORIZON;
  request.steps_per_unit = EXCHANGE_STEPS_PER_YEAR;
  request.threads = request.record_every = 1;
  request.individuals = EXCHANGE_PEOPLE;
  request.initial = &start;
  request.initial_count = 1;

  int ok = 0;
  if (is_json_model(bytes, count)) {
    ok = smkov_v1_xgboost_read(bytes, count, NULL, 0, &xgb, message, sizeof(message)) ==
             SMKOV_V1_OK &&
         smkov_v1_bind_xgboost(xgb, columns, 1, EXCHANGE_PEOPLE, 1.0, 1, &intensity, message,
                               sizeof(message)) == SMKOV_V1_OK;
  } else {
    ok = smkov_v1_ir_decode_rate(bytes, count, &fitted, &output_node, message, sizeof(message)) ==
             SMKOV_V1_OK &&
         smkov_v1_bind_ir(fitted, output_node, names, columns, 1, EXCHANGE_PEOPLE, NULL, NULL, NULL,
                          0, 1, &intensity, message, sizeof(message)) == SMKOV_V1_OK;
  }
  if (ok) {
    const smkov_v1_transition mortality = {"alive", "dead", smkov_v1_bound_function(intensity)};
    const smkov_v1_execution_options options = {.device = use_gpu ? "gpu" : "cpu",
                                                .require_device = 1};
    ok = smkov_v1_prepare(states, 2, &mortality, 1, &projection, message, sizeof(message)) ==
             SMKOV_V1_OK &&
         smkov_v1_solve_with_options(projection, &request, &options, &result, message,
                                     sizeof(message)) == SMKOV_V1_OK;
    if (ok && use_gpu) {
      smkov_v1_execution_report report;
      ok = smkov_v1_get_execution(result, 0, &report) && strcmp(report.mode, "cpu") != 0;
      if (!ok)
        snprintf(message, sizeof(message), "The requested OpenCL projection did not run.");
    }
  }
  if (ok) {
    const smkov_v1_result_info info = smkov_v1_info(result);
    smkov_v1_array probability;
    ok = info.times.count == EXCHANGE_RECORDS && smkov_v1_get_array(result, 0, 0, &probability) &&
         probability.rank == 3 && probability.dimensions[0] == EXCHANGE_RECORDS &&
         probability.dimensions[1] == EXCHANGE_PEOPLE && probability.dimensions[2] == 2 &&
         report_survival(reference, info.times.values, probability.data.values);
    if (!ok)
      fputs("Projection differs from the training predictions and exact survival.\n", stderr);
  } else {
    fprintf(stderr, "%s\n", message);
  }
  smkov_v1_free_result(result);
  smkov_v1_free_model(projection);
  smkov_v1_bound_fn_free(intensity);
  smkov_v1_xgboost_free(xgb);
  smkov_v1_ir_free(fitted);
  return ok;
}

int main(int argc, char** argv) {
  setlocale(LC_NUMERIC, "C");
  const int use_gpu = argc == 4 && strcmp(argv[3], "--gpu") == 0;
  if (argc != 3 && !use_gpu) {
    fprintf(stderr, "Use %s model.{smrate|json} reference.csv [--gpu].\n", argv[0]);
    return 1;
  }
  size_t count = 0;
  char* bytes = read_model_bytes(argv[1], &count);
  exchange_reference reference;
  const int readable = bytes && read_reference(argv[2], &reference);
  if (!readable)
    fputs("Read a small model file and its three-row reference.csv.\n", stderr);
  const int ok = readable && project(bytes, count, &reference, use_gpu);
  free(bytes);
  return ok ? 0 : 1;
}
