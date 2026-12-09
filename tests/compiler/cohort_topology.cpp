// CPU and OpenCL cohort eligibility on the same model, without an OpenCL device.

#include <smkov/cpu/solver.h>
#include <smkov/gpu/kernel_source.h>

#include <cstdio>
#include <vector>

int main() {
  constexpr int kSteps = 64;
  const std::vector<double> rates(kSteps, 0.5);
  smkov::FactorSpec progression;
  progression.v = rates.data();
  progression.len = rates.size();
  progression.sk = 1;
  smkov::ExprSpec grid;
  grid.terms = {{progression}};
  progression.sk = 0;
  smkov::ExprSpec constant;
  constant.terms = {{progression}};

  smkov::ModelSpec spec;
  spec.B = 1;
  spec.S = 3;
  spec.N = kSteps;
  spec.Wt = kSteps;
  spec.Kr = kSteps;
  spec.h = 0.125;
  spec.whole = true;
  const double initial[] = {0, 0, 0};
  spec.point_init = initial;
  spec.point_init_len = 3;
  spec.init_ss = 1;
  spec.states.resize(3);
  spec.states[0].incoming = true;
  spec.states[0].exits.push_back({1, grid, {}});
  spec.states[1].incoming = true;

  smkov::Solver acyclic(spec);
  const auto cpu = smkov::cohort_cpu::detect(acyclic);
  const auto gpu = smkov::gpu::detail::detect_cohort_topology(acyclic);
  if (!cpu.eligible || !gpu.eligible || cpu.is_downstream != std::vector<char>{0, 1, 0} ||
      gpu.is_downstream != std::vector<bool>{false, true, false}) {
    std::fputs("a cohort with one absorbing successor must be eligible on both backends\n", stderr);
    return 1;
  }

  spec.states[1].exits.push_back({2, constant, {}});
  spec.states[2].incoming = true;
  smkov::Solver non_absorbing(spec);
  if (smkov::cohort_cpu::detect(non_absorbing).eligible ||
      smkov::gpu::detail::detect_cohort_topology(non_absorbing).eligible) {
    std::fputs("a cohort with a non-absorbing successor must be ineligible on both backends\n",
               stderr);
    return 1;
  }
  spec.states[2].exits.push_back({0, constant, {}});
  smkov::Solver cyclic(spec);
  const auto cycle_cpu = smkov::cohort_cpu::detect(cyclic);
  const auto cycle_gpu = smkov::gpu::detail::detect_cohort_topology(cyclic);
  if (cycle_cpu.eligible || cycle_gpu.eligible ||
      cycle_cpu.is_downstream != std::vector<char>{1, 1, 1} ||
      cycle_gpu.is_downstream != std::vector<bool>{true, true, true}) {
    std::fputs("a cohort reachable again through a cycle must be ineligible on both backends\n",
               stderr);
    return 1;
  }
  return 0;
}
