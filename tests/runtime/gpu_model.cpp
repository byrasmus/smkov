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

// A 3-axis shared field sin(0.2 * (age + t) * d + 0.1 * d^2) transformed by `scale` and `bias`.
model::Function shared_field_fn(const std::vector<double>& age, double bias, double scale) {
  ir::Graph graph;
  const double none = ir::missing_value();
  const int t = graph.add("leaf", {}, none, "t");
  const int d = graph.add("leaf", {}, none, "d");
  const int x = graph.add("leaf", {}, none, "age");
  const int b_leaf = graph.add("leaf", {}, none, "bias");
  const int s_leaf = graph.add("leaf", {}, none, "scale");
  const int c02 = graph.add("const", {}, 0.2);
  const int c01 = graph.add("const", {}, 0.1);
  const int arg =
      graph.add("+", {graph.add("*", {c02, graph.add("*", {graph.add("+", {x, t}), d})}),
                      graph.add("*", {c01, graph.add("*", {d, d})})});
  const int field = graph.add("sin", {arg});
  const int out = graph.add("+", {b_leaf, graph.add("*", {s_leaf, field})});
  return model::Function::from_ir(graph, out, {"age"}, {age.data()}, kPeople, {"bias", "scale"},
                                  {{bias}, {scale}}, true, false);
}

model::Result solve_shared_state(const std::vector<double>& age, const model::Execution& execution,
                                 bool acyclic) {
  const model::Transition onset{"healthy", "disabled"};
  const model::Transition recovery{"disabled", "healthy"};
  const model::Transition death{"disabled", "dead"};
  std::vector<model::Transition> transitions =
      acyclic ? std::vector<model::Transition>{onset, death}
              : std::vector<model::Transition>{onset, recovery, death};
  std::map<model::Transition, model::Function> rates = {{onset, rate(age, -4.5, 0.05)},
                                                        {death, shared_field_fn(age, 0.04, 0.02)}};
  if (!acyclic) {
    rates.emplace(recovery, shared_field_fn(age, 0.18, 0.08));
  }
  const model::Model disability({"healthy", "disabled", "dead"}, transitions, rates);
  model::Cashflows flows;
  flows.components = {{"benefit",
                       model::STATE_RATE,
                       {{std::string("disabled"), shared_field_fn(age, 120.0, 40.0), {}, ""}}},
                      {"death_lump",
                       model::TRANSITION_LUMP,
                       {{death, shared_field_fn(age, 500.0, 100.0), {}, ""}}}};
  model::SolveRequest request;
  request.initial = {{"healthy"}};
  request.grid.horizon = 4;
  request.grid.steps_per_unit = 12;
  request.grid.record_every = 12;
  request.individuals = kPeople;
  request.outputs = {model::ProbabilityOutput{"occupancy"}, model::present_value("pv", 0.02)};
  return model::solve(disability, request, flows, execution);
}

// %% and %/% by an infinite and a huge number on the device. The rate varies with all
// three axes, so the kernel computes it, as the launch below checks in its source.
void check_gpu_division(const model::Execution& device, const gpu::SolveReport& report) {
  std::vector<double> age;
  for (int person = 0; person < kPeople; ++person)
    age.push_back(0.5 + 0.25 * person);
  // A parameter has to be finite, so the function divides by its inverse.
  for (const double inverse : {0.0, -0.0, 1e-300, 0.5}) {
    ir::Graph graph;
    const double none = ir::missing_value();
    const int t = graph.add("leaf", {}, none, "t");
    const int d = graph.add("leaf", {}, none, "d");
    const int x = graph.add("leaf", {}, none, "age");
    const int by =
        graph.add("/", {graph.add("const", {}, 1.0), graph.add("leaf", {}, none, "inverse")});
    const int sum = graph.add("+", {graph.add("*", {x, t}), graph.add("*", {d, x})});
    // The remainder by -Inf is -Inf for a positive number, so keep the rate finite.
    const int rest = graph.add(
        "pmin", {graph.add("abs", {graph.add("%%", {sum, by})}), graph.add("const", {}, 9.0)});
    const int whole = graph.add(
        "pmin", {graph.add("abs", {graph.add("%/%", {sum, by})}), graph.add("const", {}, 9.0)});
    const int out = graph.add("+", {graph.add("*", {graph.add("const", {}, 0.1), rest}),
                                    graph.add("*", {graph.add("const", {}, 0.02), whole})});
    const model::Function leave = model::Function::from_ir(
        graph, out, {"age"}, {age.data()}, kPeople, {"inverse"}, {{inverse}}, true, false);
    const model::Transition onset{"healthy", "disabled"};
    const model::Transition death{"disabled", "dead"};
    const model::Model disability({"healthy", "disabled", "dead"}, {onset, death},
                                  {{onset, rate(age, -1.0, 0.05)}, {death, leave}});
    model::SolveRequest request;
    request.initial = {{"healthy"}};
    request.grid.horizon = 3;
    request.grid.steps_per_unit = 8;
    request.grid.record_every = 8;
    request.individuals = kPeople;
    request.outputs = {model::ProbabilityOutput{"occupancy"}};

    bool on_device = false;
    model::Execution inspect;
    inspect.device = [&](smkov::Solver& solver, const std::vector<model::RowFunction>& rows,
                         const model::RunOnCpu& run_cpu) {
      gpu::IrRegistry functions;
      model::detail::register_rows(rows, functions);
      const std::string source = gpu::generate_opencl_kernel(solver, gpu::LaunchMode::Gpu1D,
                                                             gpu::Precision::Float64, &functions)
                                     .source;
      const std::size_t defined = source.find("sm_mod(");
      on_device =
          defined != std::string::npos && source.find("sm_mod(", defined + 1) != std::string::npos;
      run_cpu(1);
    };
    const model::Result expected = model::solve(disability, request, {}, inspect);
    check(on_device, "the kernel computes %% itself");
    for (const double value : expected.outputs[0].arrays[0].values)
      check(std::isfinite(value), "the CPU gives finite probabilities");
    expect_equal(model::solve(disability, request, {}, device), expected);
    check(report.executed_mode != gpu::LaunchMode::Cpu && !report.fell_back_to_cpu,
          "the division ran on the GPU");
  }
}

void check_gpu_row_group_codegen(const std::vector<double>& age) {
  // Build a Solver directly with shared-field exits and payment in state 1 and verify that
  // generate_opencl_kernel emits a multi-output `sm_ir_grp_0` helper for 1D, 2D and Cohort.
  const model::Transition onset{"healthy", "disabled"};
  const model::Transition death{"disabled", "dead"};
  const model::Model disability(
      {"healthy", "disabled", "dead"}, {onset, death},
      {{onset, rate(age, -4.5, 0.05)}, {death, shared_field_fn(age, 0.04, 0.02)}});
  model::Cashflows flows;
  flows.components = {{"benefit",
                       model::STATE_RATE,
                       {{std::string("disabled"), shared_field_fn(age, 120.0, 40.0), {}, ""}}}};
  model::SolveRequest request;
  request.initial = {{"healthy"}};
  request.grid.horizon = 3;
  request.grid.steps_per_unit = 8;
  request.grid.record_every = 8;
  request.individuals = kPeople;
  request.outputs = {model::ProbabilityOutput{"occupancy"}, model::present_value("pv", 0.02)};
  model::Execution inspect;
  bool checked = false;
  inspect.device = [&](smkov::Solver& solver, const std::vector<model::RowFunction>& rows,
                       const model::RunOnCpu& run_cpu) {
    gpu::IrRegistry functions;
    model::detail::register_rows(rows, functions);
    for (const gpu::LaunchMode mode :
         {gpu::LaunchMode::Gpu1D, gpu::LaunchMode::Gpu2DCoop, gpu::LaunchMode::GpuCohort}) {
      const gpu::GeneratedKernel gk =
          gpu::generate_opencl_kernel(solver, mode, gpu::Precision::Float64, &functions);
      check(gk.source.find("static void sm_ir_grp_0(") != std::string::npos,
            "GPU kernel did not emit a merged multi-output IR row group");
      const std::size_t first = gk.source.find("sm_ir_grp_0(");
      check(gk.source.find("sm_ir_grp_0(", first + 1) != std::string::npos,
            "GPU kernel did not call the merged multi-output IR row group");
    }
    checked = true;
    run_cpu(1);
  };
  (void)model::solve(disability, request, flows, inspect);
  check(checked, "GPU row-group codegen check did not execute");
}

}  // namespace

int main() {
  try {
    std::vector<double> age;
    for (int person = 0; person < kPeople; ++person) {
      age.push_back(30.0 + person);
    }
    check_gpu_row_group_codegen(age);
    const model::Result expected = solve(age, -7.0, {});

    gpu::SolveReport report;
    model::Execution automatic;
    gpu::use_device(automatic, {}, report);
    expect_equal(solve(age, -7.0, automatic), expected);
    check(report.executed_mode == gpu::LaunchMode::Cpu, "a small solve runs on the CPU");

    if (!gpu::global_runner().has_fp64_gpu()) {
      std::puts("Checked the automatic choice. No float64 GPU, so nothing ran on one.");
      return 77;  // CTest reports a skipped test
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
    check_gpu_division(device, report);
    // Shared 3-axis row groups on GPU: cyclic (1D + 2D) and acyclic (Cohort + 1D + 2D).
    const model::Result cpu_cyclic = solve_shared_state(age, {}, false);
    const model::Result cpu_acyclic = solve_shared_state(age, {}, true);
    for (const bool use_2d : {false, true}) {
      gpu::SolveOptions grp_opt;
      grp_opt.preference = gpu::DevicePreference::Gpu;
      grp_opt.force_1d = !use_2d;
      grp_opt.force_2d = use_2d;
      grp_opt.allow_cpu_fallback = false;
      model::Execution grp_exec;
      gpu::use_device(grp_exec, grp_opt, report);
      expect_equal(solve_shared_state(age, grp_exec, false), cpu_cyclic);
      check(
          report.executed_mode == (use_2d ? gpu::LaunchMode::Gpu2DCoop : gpu::LaunchMode::Gpu1D) &&
              !report.fell_back_to_cpu,
          "cyclic shared-row solve ran on GPU");
    }
    {
      gpu::SolveOptions cohort_opt;
      cohort_opt.preference = gpu::DevicePreference::Gpu;
      cohort_opt.force_cohort = true;
      cohort_opt.allow_cpu_fallback = false;
      model::Execution cohort_exec;
      gpu::use_device(cohort_exec, cohort_opt, report);
      expect_equal(solve_shared_state(age, cohort_exec, true), cpu_acyclic);
      check(report.executed_mode == gpu::LaunchMode::GpuCohort && !report.fell_back_to_cpu,
            "acyclic shared-row solve ran on GPU cohort kernel");
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
  std::puts("Checked solves on the GPU against the CPU.");
  return 0;
}
