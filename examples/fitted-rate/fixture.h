// Input and analytic survival reference shared by the C and C++ examples.
#ifndef SMKOV_EXAMPLES_FITTED_RATE_FIXTURE_H
#define SMKOV_EXAMPLES_FITTED_RATE_FIXTURE_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  EXCHANGE_PEOPLE = 3,
  EXCHANGE_HORIZON = 2,
  EXCHANGE_STEPS_PER_YEAR = 4,
  EXCHANGE_RECORDS = 1 + EXCHANGE_HORIZON * EXCHANGE_STEPS_PER_YEAR
};

typedef struct {
  double score[EXCHANGE_PEOPLE];
  double rate[EXCHANGE_PEOPLE];
} exchange_reference;

static inline char* read_model_bytes(const char* path, size_t* count) {
  // Limit this example's small artifacts before allocating or decoding the file.
  const size_t limit = 256 * 1024;
  FILE* file = fopen(path, "rb");
  if (!file)
    return NULL;
  char* bytes = (char*)malloc(limit + 1);
  if (bytes) {
    *count = fread(bytes, 1, limit + 1, file);
    if (ferror(file) || *count == 0 || *count > limit) {
      free(bytes);
      bytes = NULL;
    }
  }
  fclose(file);
  return bytes;
}

static inline int is_json_model(const char* bytes, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    const unsigned char c = (unsigned char)bytes[i];
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
      continue;
    return c == '{';
  }
  return 0;
}

static inline int read_reference(const char* path, exchange_reference* reference) {
  FILE* file = fopen(path, "r");
  if (!file)
    return 0;
  char header[32];
  int ok = fgets(header, sizeof(header), file) && strcmp(header, "age_score,rate\n") == 0;
  for (int person = 0; ok && person < EXCHANGE_PEOPLE; ++person) {
    ok = fscanf(file, "%lf,%lf", reference->score + person, reference->rate + person) == 2 &&
         isfinite(reference->score[person]) && isfinite(reference->rate[person]) &&
         reference->rate[person] > 0;
  }
  char extra;
  ok = ok && fscanf(file, " %c", &extra) == EOF && !ferror(file);
  fclose(file);
  return ok;
}

static inline int report_survival(const exchange_reference* reference, const double* times,
                                  const double* probability) {
  const int state_stride = EXCHANGE_RECORDS * EXCHANGE_PEOPLE;
  for (int step = 0; step < EXCHANGE_RECORDS; ++step) {
    if (times[step] != (double)step / EXCHANGE_STEPS_PER_YEAR)
      return 0;
    for (int person = 0; person < EXCHANGE_PEOPLE; ++person) {
      const int index = step + person * EXCHANGE_RECORDS;
      const double log_alive = -times[step] * reference->rate[person];
      if (!(fabs(probability[index] - exp(log_alive)) <= 1e-12 &&
            fabs(probability[state_stride + index] + expm1(log_alive)) <= 1e-12))
        return 0;
    }
  }
  puts("age_score,alive_at_2,dead_at_2");
  for (int person = 0; person < EXCHANGE_PEOPLE; ++person) {
    const int last = (person + 1) * EXCHANGE_RECORDS - 1;
    printf("%.17g,%.17g,%.17g\n", reference->score[person], probability[last],
           probability[state_stride + last]);
  }
  return 1;
}

#endif  // SMKOV_EXAMPLES_FITTED_RATE_FIXTURE_H
