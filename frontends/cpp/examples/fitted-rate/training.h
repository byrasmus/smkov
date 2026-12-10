#ifndef SMKOV_EXAMPLES_FITTED_RATE_TRAINING_H
#define SMKOV_EXAMPLES_FITTED_RATE_TRAINING_H

#include "fixture.h"

enum { EXCHANGE_MAX_TRAINING_ROWS = 128 };

typedef struct {
  double score[EXCHANGE_MAX_TRAINING_ROWS];
  double deaths[EXCHANGE_MAX_TRAINING_ROWS];
  double offset[EXCHANGE_MAX_TRAINING_ROWS];
  size_t rows;
  exchange_reference held_out;
} exchange_training;

static inline int read_training(const char* path, exchange_training* data) {
  FILE* file = fopen(path, "r");
  if (!file)
    return 0;
  char line[128];
  int ok = fgets(line, sizeof(line), file) && strcmp(line, "age,exposure,deaths,split\n") == 0;
  data->rows = 0;
  size_t held_out = 0;
  while (ok && fgets(line, sizeof(line), file)) {
    double age, exposure, deaths;
    char split[16];
    ok = sscanf(line, "%lf,%lf,%lf,%15s", &age, &exposure, &deaths, split) == 4 && isfinite(age) &&
         isfinite(exposure) && exposure > 0 && isfinite(deaths) && deaths >= 0;
    if (!ok)
      break;
    const double score = (age - 55) / 15;
    if (strcmp(split, "train") == 0 && data->rows < EXCHANGE_MAX_TRAINING_ROWS) {
      const size_t row = data->rows++;
      data->score[row] = score;
      data->offset[row] = log(exposure);
      data->deaths[row] = deaths;
    } else if (strcmp(split, "validation") == 0 && held_out < EXCHANGE_PEOPLE) {
      data->held_out.score[held_out] = score;
      data->held_out.rate[held_out++] = deaths / exposure;
    } else {
      ok = 0;
    }
  }
  ok = ok && !ferror(file) && data->rows > 2 && held_out == EXCHANGE_PEOPLE;
  fclose(file);
  return ok;
}

static inline int write_training_output(const char* model_path, const char* reference_path,
                                        const char* bytes, size_t count,
                                        const exchange_reference* observed, const double* rates) {
  for (int i = 0; i < EXCHANGE_PEOPLE; ++i) {
    if (!(rates[i] > 0 && fabs(rates[i] - observed->rate[i]) <= 0.15 * observed->rate[i])) {
      fputs("Fitted rates differ from the held-out observations.\n", stderr);
      return 0;
    }
  }
  FILE* model = fopen(model_path, "wb");
  if (!model)
    return 0;
  const int written = fwrite(bytes, 1, count, model) == count;
  if (fclose(model) != 0 || !written)
    return 0;
  FILE* reference = fopen(reference_path, "w");
  if (!reference)
    return 0;
  int ok = fputs("age_score,rate\n", reference) >= 0;
  for (int i = 0; ok && i < EXCHANGE_PEOPLE; ++i)
    ok = fprintf(reference, "%.17g,%.17g\n", observed->score[i], rates[i]) >= 0;
  return fclose(reference) == 0 && ok;
}

#endif  // SMKOV_EXAMPLES_FITTED_RATE_TRAINING_H
