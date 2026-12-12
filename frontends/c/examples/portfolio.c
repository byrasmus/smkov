#include <math.h>
#include <stdio.h>
#include <string.h>

#include "smkov/c_api.h"

typedef struct {
  double age;
  double salary;
} person;

static int32_t onset(void* user, double time, double duration, int32_t i, double* value) {
  const person* portfolio = user;
  (void)duration;
  *value = 0.0004 * exp(0.06 * (portfolio[i].age + time - 20));
  return 0;
}

static int32_t healthy_death(void* user, double time, double duration, int32_t i, double* value) {
  const person* portfolio = user;
  (void)duration;
  *value = 0.00005 * exp(0.09 * (portfolio[i].age + time - 20));
  return 0;
}

static int32_t recovery(void* user, double time, double duration, int32_t i, double* value) {
  (void)user;
  (void)time;
  (void)i;
  *value = 0.8 * exp(-0.7 * duration) + 0.05;
  return 0;
}

static int32_t disabled_death(void* user, double time, double duration, int32_t i, double* value) {
  const person* portfolio = user;
  *value = 0.0002 * exp(0.08 * (portfolio[i].age + time - 20)) * (1 + 0.5 * exp(-duration));
  return 0;
}

static int32_t premium(void* user, double time, double duration, int32_t i, double* value) {
  const person* portfolio = user;
  (void)time;
  (void)duration;
  *value = -0.05 * portfolio[i].salary;
  return 0;
}

static int32_t benefit(void* user, double time, double duration, int32_t i, double* value) {
  const person* portfolio = user;
  (void)time;
  *value = 0.6 * portfolio[i].salary * (duration >= 0.25);
  return 0;
}

static int32_t claim(void* user, double time, double duration, int32_t i, double* value) {
  const person* portfolio = user;
  (void)time;
  (void)duration;
  *value = 2 * portfolio[i].salary;
  return 0;
}

static int32_t discount(void* user, double time, double duration, int32_t i, double* value) {
  (void)user;
  (void)duration;
  (void)i;
  *value = exp(-log1p(0.02) * time);
  return 0;
}

static int print_summary(const smkov_v1_result* result, size_t individuals) {
  const smkov_v1_result_info info = smkov_v1_info(result);
  const size_t records = info.times.count;
  const size_t years = records - 1;
  smkov_v1_array occupancy;
  smkov_v1_array yearly[3];
  smkov_v1_array pv;
  if (!smkov_v1_get_array(result, 0, 0, &occupancy) || !smkov_v1_get_array(result, 2, 0, &pv))
    return 0;
  for (size_t component = 0; component < sizeof(yearly) / sizeof(yearly[0]); ++component) {
    if (!smkov_v1_get_array(result, 1, component, &yearly[component]))
      return 0;
  }

  printf("individual");
  for (size_t state = 0; state < info.states; ++state) {
    printf(",%s", smkov_v1_state(result, state));
  }
  puts(",yearly_cashflow,present_value");
  for (size_t i = 0; i < individuals; ++i) {
    printf("%d", (int)i + 1);
    for (size_t state = 0; state < info.states; ++state) {
      const size_t index = (i + state * individuals) * records + records - 1;
      printf(",%.17g", occupancy.data.values[index]);
    }
    double cashflow = 0;
    for (size_t component = 0; component < sizeof(yearly) / sizeof(yearly[0]); ++component) {
      cashflow += yearly[component].data.values[i * years + years - 1];
    }
    printf(",%.17g,%.17g\n", cashflow, pv.data.values[i]);
  }
  return 1;
}

int main(int argc, char** argv) {
  const int aggregate = argc == 2 && strcmp(argv[1], "--aggregate") == 0;
  const int prepared = argc == 2 && strcmp(argv[1], "--prepared") == 0;
  person portfolio[] = {{30, 4e5}, {45, 5e5}, {60, 6e5}};
  const char* states[] = {"healthy", "disabled", "dead"};
  const smkov_v1_transition transitions[] = {
      {"healthy", "disabled", {0, SMKOV_V1_TIME | SMKOV_V1_INDIVIDUAL, onset, portfolio}},
      {"healthy", "dead", {0, SMKOV_V1_TIME | SMKOV_V1_INDIVIDUAL, healthy_death, portfolio}},
      {"disabled", "healthy", {0, SMKOV_V1_DURATION, recovery, NULL}},
      {"disabled",
       "dead",
       {0, SMKOV_V1_TIME | SMKOV_V1_DURATION | SMKOV_V1_INDIVIDUAL, disabled_death, portfolio}}};

  const smkov_v1_payment premium_payment = {
      "healthy", NULL, {0, SMKOV_V1_INDIVIDUAL, premium, portfolio}, {NULL, 0}, NULL, NULL};
  const smkov_v1_payment benefit_payment = {
      "disabled", NULL, {0, SMKOV_V1_DURATION | SMKOV_V1_INDIVIDUAL, benefit, portfolio},
      {NULL, 0},  NULL, NULL};
  const smkov_v1_payment death_payment = {
      "healthy", "dead", {0, SMKOV_V1_INDIVIDUAL, claim, portfolio}, {NULL, 0}, NULL, NULL};
  const smkov_v1_component flows[] = {{"premium", SMKOV_V1_STATE_RATE, &premium_payment, 1},
                                      {"benefit", SMKOV_V1_STATE_RATE, &benefit_payment, 1},
                                      {"death", SMKOV_V1_TRANSITION_LUMP, &death_payment, 1}};

  const double full_mass = 1;
  const smkov_v1_initial initial = {"healthy", {&full_mass, 1}, {NULL, 0}};
  const smkov_v1_function pv_weight = {0, SMKOV_V1_TIME, discount, NULL};
  const smkov_v1_output outputs[] = {
      {"occupancy", SMKOV_V1_PROBABILITY, SMKOV_V1_OCCUPANCY, NULL, 0, 0, NULL},
      {"yearly", SMKOV_V1_CASHFLOW, SMKOV_V1_RAW, NULL, 0, 0, NULL},
      {"pv", SMKOV_V1_CASHFLOW, SMKOV_V1_TOTAL, NULL, 0, 1, &pv_weight}};
  smkov_v1_request request = {0};
  request.horizon = 30;
  request.steps_per_unit = 12;
  request.record_every = 12;
  request.individuals = sizeof(portfolio) / sizeof(portfolio[0]);
  request.threads = 1;
  request.initial = &initial;
  request.initial_count = 1;
  request.cashflows = flows;
  request.cashflow_count = sizeof(flows) / sizeof(flows[0]);
  request.outputs = outputs;
  request.output_count = sizeof(outputs) / sizeof(outputs[0]);

  smkov_v1_model* model = NULL;
  smkov_v1_result* result = NULL;
  char message[256] = "";
  int32_t status = smkov_v1_prepare(states, sizeof(states) / sizeof(states[0]), transitions,
                                    sizeof(transitions) / sizeof(transitions[0]), &model, message,
                                    sizeof(message));
  if (status == SMKOV_V1_OK) {
    if (aggregate) {
      const double weights[] = {2, 1, 3};
      const smkov_v1_values per_person = {weights, sizeof(weights) / sizeof(weights[0])};
      const smkov_v1_values common_horizon = {NULL, 0};
      status = smkov_v1_solve_aggregate(model, &request, common_horizon, per_person, &result,
                                        message, sizeof(message));
    } else if (prepared) {
      smkov_v1_projection_plan* plan = NULL;
      status = smkov_v1_prepare_projection(model, &request, &plan, message, sizeof(message));
      if (status == SMKOV_V1_OK) {
        smkov_v1_execution_options options = {0};
        options.device = "cpu";
        status = smkov_v1_solve_prepared(plan, model, &request, &options, &result, message,
                                         sizeof(message));
        if (status == SMKOV_V1_OK && !smkov_v1_used_projection_plan(result)) {
          fputs("The projection did not reuse its prepared routing.\n", stderr);
          status = SMKOV_V1_ERROR;
        }
      }
      smkov_v1_free_projection_plan(plan);
    } else {
      status = smkov_v1_solve(model, &request, &result, message, sizeof(message));
    }
  }
  int ok = 0;
  if (status == SMKOV_V1_OK) {
    ok = print_summary(result, aggregate ? 1u : (size_t)request.individuals);
    if (!ok)
      fputs("Could not read portfolio outputs.\n", stderr);
  } else {
    fprintf(stderr, "%s\n", message);
  }
  smkov_v1_free_result(result);
  smkov_v1_free_model(model);
  return !ok;
}
