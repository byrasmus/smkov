// Solves of smkov/solve.h on an OpenCL GPU against the same solves on the CPU.
#include <smkov/solve/gpu.h>

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace gpu = smkov::gpu;
namespace ir = smkov::ir;
namespace model = smkov::model;

constexpr int kPeople = 37;

void check(bool ok, const std::string& message) {
  if (!ok)
    throw std::runtime_error(message);
}

// exp(level + slope * (age + t) - d), with `level` and `slope` parameters.
model::Function rate(const std::vector<double>& age, double level, double slope) {
  ir::Graph graph;
  const double none = ir::missing_value();
  const int t = graph.add("leaf", {}, none, "t");
  const int d = graph.add("leaf", {}, none, "d");
  const int x = graph.add("leaf", {}, none, "age");
  const int first = graph.add("leaf", {}, none, "level");
  const int second = graph.add("leaf", {}, none, "slope");
  const int linear = graph.add("+", {first, graph.add("*", {second, graph.add("+", {x, t})})});
  const int out = graph.add("exp", {graph.add("-", {linear, d})});
  // Without a split into axes the function stays a function of time, duration and person.
  return model::Function::from_ir(graph, out, {"age"}, {age.data()}, kPeople, {"level", "slope"},
                                  {{level}, {slope}}, true, false);
}

model::Result solve(const std::vector<double>& age, double level,
                    const model::Execution& execution) {
  const model::Transition onset{"healthy", "disabled"};
  const model::Transition recovery{"disabled", "healthy"};
  const model::Transition death{"disabled", "dead"};
  const model::Model disability({"healthy", "disabled", "dead"}, {onset, recovery, death},
                                {{onset, rate(age, level, 0.06)},
                                 {recovery, rate(age, -0.2, -0.01)},
                                 {death, rate(age, -8.0, 0.08)}});
  model::Cashflows flows;
  flows.components = {
      {"benefit", model::STATE_RATE, {{std::string("disabled"), rate(age, 1.0, 0.01), {}, ""}}}};
  model::SolveRequest request;
  request.initial = {{"healthy"}};
  request.grid.horizon = 5;
  request.grid.steps_per_unit = 12;
  request.grid.record_every = 12;
  request.individuals = kPeople;
  request.outputs = {model::ProbabilityOutput{"occupancy"}, model::present_value("pv", 0.02)};
  return model::solve(disability, request, flows, execution);
}

void expect_equal(const model::Result& actual, const model::Result& expected) {
  check(actual.outputs.size() == expected.outputs.size(), "number of outputs");
  for (std::size_t output = 0; output < expected.outputs.size(); ++output) {
    const auto& arrays = expected.outputs[output].arrays;
    check(actual.outputs[output].arrays.size() == arrays.size(), "number of arrays");
    for (std::size_t array = 0; array < arrays.size(); ++array) {
      const auto& a = actual.outputs[output].arrays[array].values;
      const auto& b = arrays[array].values;
      check(a.size() == b.size(), "size of " + arrays[array].name);
      for (std::size_t i = 0; i < b.size(); ++i) {
        check(std::fabs(a[i] - b[i]) <= 1e-12 * std::fmax(1.0, std::fabs(b[i])),
              "a value of " + expected.outputs[output].name);
      }
    }
  }
}

}  // namespace

int main() {
  try {
    std::vector<double> age;
    for (int person = 0; person < kPeople; ++person) {
      age.push_back(30.0 + person);
    }
    const model::Result expected = solve(age, -7.0, {});

    gpu::SolveReport report;
    model::Execution automatic;
    gpu::use_device(automatic, {}, report);
    expect_equal(solve(age, -7.0, automatic), expected);
    check(report.executed_mode == gpu::LaunchMode::Cpu, "a small solve runs on the CPU");

    if (!gpu::global_runner().has_fp64_gpu()) {
      std::puts("Checked the automatic choice. No float64 GPU, so nothing ran on one.");
      return 0;
    }
    gpu::SolveOptions options;
    options.preference = gpu::DevicePreference::Gpu;
    options.allow_cpu_fallback = false;
    model::Execution device;
    gpu::use_device(device, options, report);
    // The functions of later solves may have the addresses of earlier ones.
    for (const double level : {-7.0, -6.5, -7.0}) {
      expect_equal(solve(age, level, device), solve(age, level, {}));
      check(report.executed_mode != gpu::LaunchMode::Cpu && !report.fell_back_to_cpu,
            "the solve ran on the GPU");
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
  std::puts("Checked solves on the GPU against the CPU.");
  return 0;
}
