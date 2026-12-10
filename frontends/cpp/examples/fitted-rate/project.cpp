#include <smkov/ir/rate_file.h>
#include <smkov/solve/gpu.h>
#include <smkov/solve/xgboost.h>
#include <smkov/xgboost/json.h>

#include <clocale>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "fixture.h"

int main(int argc, char** argv) {
  namespace model = smkov::model;
  namespace gpu = smkov::gpu;
  std::setlocale(LC_NUMERIC, "C");
  const bool use_gpu = argc == 4 && std::strcmp(argv[3], "--gpu") == 0;
  if (argc != 3 && !use_gpu) {
    std::fprintf(stderr, "Use %s model.{smrate|json} reference.csv [--gpu].\n", argv[0]);
    return 1;
  }
  try {
    exchange_reference reference;
    std::size_t count = 0;
    const std::unique_ptr<char, decltype(&std::free)> bytes(read_model_bytes(argv[1], &count),
                                                            std::free);
    if (!bytes || !read_reference(argv[2], &reference))
      throw std::runtime_error("Read a small model file and its three-row reference.csv.");
    model::Function intensity;
    if (is_json_model(bytes.get(), count)) {
      const auto saved = smkov::xgboost::read_saved_json({bytes.get(), count}, {});
      const auto forest =
          std::make_shared<const smkov::xgboost::BuiltForest>(smkov::xgboost::build_forest(
              saved.packed, saved.features, saved.base_score, saved.log_link, false));
      intensity = model::bind_xgboost(forest, {reference.score}, EXCHANGE_PEOPLE, 1.0, 1);
    } else {
      auto fitted = smkov::ir::decode_rate({bytes.get(), count});
      intensity = model::Function::from_ir(std::move(fitted.g), fitted.out.at(0), {"age_score"},
                                           {reference.score}, EXCHANGE_PEOPLE);
    }
    const model::Transition mortality{"alive", "dead"};
    const model::Model projection({"alive", "dead"}, {mortality}, {{mortality, intensity}});
    model::SolveRequest request;
    request.initial = {{"alive"}};
    request.grid.horizon = EXCHANGE_HORIZON;
    request.grid.steps_per_unit = EXCHANGE_STEPS_PER_YEAR;
    request.grid.record_every = 1;
    request.individuals = EXCHANGE_PEOPLE;
    model::Execution execution(1);
    gpu::SolveReport report;
    if (use_gpu) {
      gpu::SolveOptions options;
      options.preference = gpu::DevicePreference::Gpu;
      options.allow_cpu_fallback = false;
      gpu::use_device(execution, options, report);
    }
    const auto result = model::solve(projection, request, {}, execution);
    if (use_gpu && report.executed_mode == gpu::LaunchMode::Cpu)
      throw std::runtime_error("The requested OpenCL projection did not run.");
    const auto& occupancy = result.at("occupancy").arrays.at(0);
    if (result.times.size() != EXCHANGE_RECORDS ||
        occupancy.dimensions != std::vector<int>{EXCHANGE_RECORDS, EXCHANGE_PEOPLE, 2} ||
        !report_survival(&reference, result.times.data(), occupancy.values.data()))
      throw std::runtime_error(
          "Projection differs from the training predictions and exact survival.");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
