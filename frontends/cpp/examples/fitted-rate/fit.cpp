#include <smkov/glm/dense.h>
#include <smkov/glm/opencl.h>
#include <smkov/glm/predict.h>
#include <smkov/glm/rate.h>

#include <clocale>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "training.h"

int main(int argc, char** argv) {
  std::setlocale(LC_NUMERIC, "C");
  const bool use_gpu = argc == 5 && std::strcmp(argv[4], "--gpu") == 0;
  if (argc != 4 && !use_gpu) {
    std::fprintf(stderr, "Use %s mortality.csv mortality.smrate reference.csv [--gpu].\n", argv[0]);
    return 1;
  }
  namespace glm = smkov::glm;
  namespace gpu = smkov::gpu;
  try {
    exchange_training training;
    if (!read_training(argv[1], &training))
      throw std::runtime_error("Cannot read the mortality training data.");
    const auto observations = glm::dense_design(training.rows, {training.score});
    const auto family = glm::parse_family_spec("poisson", "log");
    glm::FitOptions options;
    options.keep_fitted = training.rows <= glm::kKeepFittedAutoMaxRows;
    gpu::GlmGpuOptions device;
    device.mode = use_gpu ? gpu::GlmDeviceMode::kGpu : gpu::GlmDeviceMode::kCpu;
    device.allow_cpu_fallback = false;
    gpu::GlmGpuReport report;
    const auto fit = gpu::fit_glm_device(observations, training.deaths, nullptr, training.offset,
                                         family, options, device, &report);
    if (!fit.converged)
      throw std::runtime_error("The GLM did not converge.");
    if (use_gpu && !report.used_gpu)
      throw std::runtime_error("The requested OpenCL fit did not run.");
    if (fit.fitted_values.size() != training.rows)
      throw std::runtime_error("The fit did not retain the requested working quantities.");
    const auto held_out = glm::dense_design(EXCHANGE_PEOPLE, {training.held_out.score});
    double prediction[EXCHANGE_PEOPLE];
    glm::predict_glm(held_out, fit.coefficients.data(), nullptr, family, true, nullptr, nullptr, 0,
                     fit.dispersion, options.threads, prediction, nullptr);
    const auto bytes = glm::encode_linear_rate(family, fit.coefficients, {"age_score"}, true);
    if (!write_training_output(argv[2], argv[3], bytes.data(), bytes.size(), &training.held_out,
                               prediction))
      throw std::runtime_error("Cannot write the fitted rate and reference.");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
